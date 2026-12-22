"""
Web-Konfigurationsinterface fuer LocalProxy v3.0
Modernes Single-Page-Dashboard: 4 Modell-Kategorien, Hindsight, Proxy.
"""

from __future__ import annotations

import asyncio
import json
import logging
import logging.handlers
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import FastAPI, HTTPException, Request, Response
import base64
import httpx
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse

CONFIG_PATH = Path(os.getenv("LOCALPROXY_CONFIG", "data/config.json"))
PROFILES_DIR = CONFIG_PATH.parent / "profiles"
LOG_FILE = os.getenv("LOG_FILE", str(Path(__file__).parent / "data" / "proxy.log"))

# Defaults der Chat-Agenten-Tools (Sektion 'tools' in config.json). Steht hier
# oben, weil DEFAULT_CONFIG es referenziert; _tool_cfg() mischt saved+default.
_DEFAULT_CHAT_TOOLS_CFG: Dict[str, Any] = {
    "web_search": {"enabled": True},
    "opencode_run": {
        "enabled": True,
        "binary": os.path.expanduser("~/.opencode/bin/opencode"),
        "default_working_dir": "",
        "timeout_seconds": 900,
    },
    "open_code_continue": {"enabled": True},
    "shell_exec": {"enabled": True, "timeout_seconds": 180},
    "net_ping": {"enabled": True},
    "net_ports": {"enabled": True},
}


# Rotierende Logdatei (5 MB x 3 Backups) — teilt sich die Datei mit proxy.py
_WEBUI_LOG_HANDLER = logging.handlers.RotatingFileHandler(
    LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8",
)
_WEBUI_LOG_HANDLER.setFormatter(logging.Formatter("%(message)s"))

# Debug-Logging-Master-Schalter (Spiegel von proxy.DEBUG_LOGGING). Wird bei
# jedem Config-Reload (_reload_proxy_config) mit dem Proxy-Wert synchronisiert.
# Der WebUI-eigene _log schreibt UNABHAENGIG davon immer — es sind
# Standard-Betriebsmeldungen (Config-Reload, Neustart), die im Log-Window des
# WebUI auch bei ausgeschaltetem Debug-Logging sichtbar bleiben sollen.
_DEBUG_LOGGING: bool = True


def _log(msg: str) -> None:
    # Standard-Log: schreibt immer (unabhaengig von DEBUG_LOGGING), damit das
    # Log-Window des WebUI auch bei ausgeschaltetem Debug-Logging gefuellt bleibt.
    import datetime as _dt
    timestamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] [webui] {msg}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("ascii", errors="replace").decode("ascii"), flush=True)
    try:
        _WEBUI_LOG_HANDLER.handle(logging.LogRecord(
            name="webui", level=logging.INFO, pathname="", lineno=0,
            msg=line, args=None, exc_info=None,
        ))
    except Exception:
        pass


def _safe_str(val: object) -> str:
    """Konvertiert zu str mit ASCII-safe Fallback. Faengt ALLE Exceptions."""
    try:
        s = str(val)
        s.encode("ascii")
        return s
    except Exception:
        try:
            return str(val).encode("ascii", errors="replace").decode("ascii")
        except Exception:
            return "(unreadable)"


# ═══════════════════════════════════════════════════════════════════════════
# WebUI Auth
# ═══════════════════════════════════════════════════════════════════════════

# Login erfolgt ausschliesslich per Benutzername + persoenlichem Bearer-Token
# (Admin: "admin" + Admin-Token). Ein separates WebUI-Passwort gibt es nicht mehr.
WEBUI_USERNAME: str = os.getenv("SPARK_AUTH_USERNAME", "admin")

_active_tokens: Set[str] = set()
# Session-Token -> Benutzer-ID. Erlaubt es, eine WebUI-Sitzung einem
# bestimmten Benutzer (und damit dessen Einstellungen) zuzuordnen.
_session_users: Dict[str, int] = {}
COOKIE_NAME = "webui_token"


def _generate_token(user_id: Optional[int] = None) -> str:
    token = uuid.uuid4().hex + secrets.token_hex(16)
    _active_tokens.add(token)
    if user_id is not None:
        _session_users[token] = user_id
    return token


def _validate_token(token: str) -> bool:
    return token in _active_tokens


def _remove_token(token: str) -> None:
    _active_tokens.discard(token)
    _session_users.pop(token, None)


def _users_module():
    """Liefert das users-Modul, wenn die Benutzer-Unterstuetzung verfuegbar ist."""
    try:
        import users as _users_mod
        return _users_mod
    except Exception:
        return None


def _session_user(token: str):
    """User-Objekt fuer eine Session, oder None (anonym/Unbekannt)."""
    uid = _session_users.get(token)
    if uid is None:
        return None
    um = _users_module()
    if um is None:
        # users-Modul nicht importierbar (z.B. users.py fehlt im Image):
        # Bootstrap-Admin (id=0) als Fallback, damit Admin-Sessions greifen.
        if uid == 0:
            pm = _live_proxy()
            boot = getattr(pm, "_admin_bootstrap_user", None) if pm else None
            return boot() if callable(boot) else None
        return None
    try:
        return um.get_store().get(uid)
    except Exception:
        return None


def _is_admin_session(token: str) -> bool:
    u = _session_user(token)
    return bool(u and u.is_admin)


def _live_proxy():
    """Liefert das lebende Proxy-Modul oder None."""
    try:
        return _resolve_live_proxy_module()
    except Exception:
        return None


def _authenticate(username: str, token: str):
    """Loest Username + Bearer-Token zu einem echten Store-Benutzer.

    Der Token wird wie im Proxy-Auth aufgeloest (PROXY_API_KEY = Admin-
    Bootstrap, sonst Store-Hash). Zusaezlich muss der Username passen.
    Gibt das Store-User-Objekt zurueck (mit realer ID fuer die Session),
    oder None bei ungueltigen Zugangsdaten."""
    if not username or not token:
        return None
    pm = _live_proxy()
    # Autoritativer Admin-Token: ADMIN_TOKEN (ENV) hat Vorrang, sonst der live
    # aktive PROXY_API-Key. Login mit "admin" + diesem Token ist damit immer
    # gueltig — auch wenn config.json / User-Store / Auto-Generierung gedriftet
    # sind. Die Store-Zeile wird auf den Token geheilt.
    admin_token = os.getenv("ADMIN_TOKEN", "")
    if not admin_token:
        admin_token = getattr(pm, "PROXY_API_KEY", "") if pm is not None else ""
    if admin_token and username == WEBUI_USERNAME and secrets.compare_digest(
            token, admin_token):
        um = _users_module()
        if um is not None:
            try:
                admin = um.get_store().ensure_admin(username, token=token)
                if admin.token_hash != um.hash_token(token):
                    um.get_store().set_token(admin.id, token)
                return um.get_store().get_by_username(username) or admin
            except Exception:
                pass
    user = None
    resolver = getattr(pm, "_resolve_user", None) if pm is not None else None
    if resolver is not None:
        try:
            user = resolver(token)
        except Exception:
            user = None
    if user is None:
        um = _users_module()
        if um is not None:
            try:
                user = um.get_store().get_by_token(token)
            except Exception:
                user = None
    if user is None or user.username != username:
        return None
    # Fuer Session eine echte Store-ID verwenden (Bootstrap-User hat id=0).
    um = _users_module()
    if um is not None:
        try:
            real = um.get_store().get_by_username(username)
            if real is None and user.is_admin:
                # Admin-Bootstrap nachholen, falls der Store noch leer ist.
                real = um.get_store().ensure_admin(username, token=token)
            if real is not None:
                return real
        except Exception:
            pass
    return user


LOGIN_HTML = """<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>LocalProxy Login</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    font-family: -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Oxygen,Ubuntu,sans-serif;
    background: #0d1117; color: #e6edf3;
    display: flex; align-items: center; justify-content: center;
    min-height: 100vh;
  }
  .login-card {
    background: #161b22; border: 1px solid #30363d; border-radius: 12px;
    padding: 40px; width: 380px; max-width: 90vw;
    box-shadow: 0 8px 32px rgba(0,0,0,.4);
  }
  .login-card h1 { font-size: 1.6rem; margin-bottom: 4px; }
  .login-card p { color: #8b949e; font-size: 0.85rem; margin-bottom: 24px; }
  .form-group { margin-bottom: 16px; }
  .form-group label { display: block; font-size: 0.8rem; margin-bottom: 6px; color: #8b949e; }
  .form-group input {
    width: 100%; padding: 10px 12px; background: #0d1117; border: 1px solid #30363d;
    border-radius: 6px; color: #e6edf3; font-size: 0.9rem; outline: none;
    transition: border-color .15s;
  }
  .form-group input:focus { border-color: #58a6ff; }
  .btn {
    width: 100%; padding: 10px; background: #238636; color: #fff; border: none;
    border-radius: 6px; font-size: 0.9rem; font-weight: 500; cursor: pointer;
    transition: background .15s;
  }
  .btn:hover { background: #2ea043; }
  .error { color: #f85149; font-size: 0.8rem; margin-top: 12px; text-align: center; display: none; }
  .badge { font-size: 0.6rem; background: #1f6feb33; color: #58a6ff; padding: 2px 8px; border-radius: 10px; vertical-align: middle; }
</style>
</head>
<body>
<div class="login-card">
  <h1>LocalProxy <span class="badge">v3.0</span></h1>
  <p>Bitte anmelden um auf das Dashboard zuzugreifen</p>
  <form id="loginForm">
    <div class="form-group">
      <label for="username">Benutzername</label>
      <input type="text" id="username" name="username" placeholder="admin" autocomplete="username" autofocus>
    </div>
    <div class="form-group">
      <label for="password">Bearer-Token</label>
      <input type="password" id="password" name="password" placeholder="persoenlicher Token" autocomplete="current-password">
    </div>
    <div class="error" id="loginError">Ungueltiger Benutzername oder Token</div>
    <button type="submit" class="btn">Anmelden</button>
  </form>
</div>
<script>
document.getElementById('loginForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const username = document.getElementById('username').value;
  const password = document.getElementById('password').value;
  const errorEl = document.getElementById('loginError');
  try {
    const r = await fetch('/webui/api/login', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({username, password})
    });
    if (!r.ok) { errorEl.style.display = 'block'; return; }
    const data = await r.json();
    document.cookie = 'webui_token=' + data.token + '; path=/webui; max-age=86400; SameSite=Lax';
    window.location.href = '/webui/';
  } catch(e) {
    errorEl.textContent = 'Netzwerkfehler: ' + e.message;
    errorEl.style.display = 'block';
  }
});
</script>
</body>
</html>"""


DEFAULT_CONFIG: Dict[str, Any] = {
    "model_categories": {
        "local": {
            "api_url": "http://localhost:8000/v1/chat/completions",
            "api_key": "",
            "model_name": "Qwen/Qwen3-Next-80B",
            "max_tokens": 65536,
            "context_length": 0,
            "use_max_completion_tokens": False,
            "is_vision": False,
            "timeout_seconds": 300,
            "read_timeout_seconds": 120,
            "retry_on_timeout": 2,
            "retry_delay_seconds": 5,
        },
        "coworker": {
            "api_url": "",
            "api_key": "",
            "model_name": "",
            "max_tokens": 65536,
            "context_length": 0,
            "use_max_completion_tokens": False,
            "is_vision": False,
            "timeout_seconds": 300,
            "read_timeout_seconds": 120,
            "retry_on_timeout": 2,
            "retry_delay_seconds": 5,
        },
        "light": [
            {
                "label": "light primary",
                "api_url": "https://api.openai.com/v1/chat/completions",
                "api_key": "",
                "model_name": "gpt-4.1-mini",
                "max_tokens": 65536,
                "context_length": 0,
                "use_max_completion_tokens": False,
                "is_vision": False,
                "timeout_seconds": 180,
            },
            {"label": "light fallback 2", "api_url": "", "api_key": "", "model_name": "", "max_tokens": 65536, "context_length": 0, "use_max_completion_tokens": False, "is_vision": False, "timeout_seconds": 180},
            {"label": "light fallback 3", "api_url": "", "api_key": "", "model_name": "", "max_tokens": 65536, "context_length": 0, "use_max_completion_tokens": False, "is_vision": False, "timeout_seconds": 180},
        ],
        "strong": [
            {
                "label": "strong primary",
                "api_url": "https://api.anthropic.com/v1/chat/completions",
                "api_key": "",
                "model_name": "claude-sonnet-4-20250514",
                "max_tokens": 65536,
                "context_length": 0,
                "use_max_completion_tokens": False,
                "is_vision": False,
                "timeout_seconds": 300,
            },
            {"label": "strong fallback 2", "api_url": "", "api_key": "", "model_name": "", "max_tokens": 65536, "context_length": 0, "use_max_completion_tokens": False, "is_vision": False, "timeout_seconds": 300},
            {"label": "strong fallback 3", "api_url": "", "api_key": "", "model_name": "", "max_tokens": 65536, "context_length": 0, "use_max_completion_tokens": False, "is_vision": False, "timeout_seconds": 300},
        ],
        "vision": [
            {
                "label": "vision primary",
                "api_url": "https://api.openai.com/v1/chat/completions",
                "api_key": "",
                "model_name": "gpt-4o",
                "max_tokens": 65536,
                "context_length": 0,
                "use_max_completion_tokens": False,
                "is_vision": True,
                "timeout_seconds": 180,
            },
            {"label": "vision fallback 2", "api_url": "", "api_key": "", "model_name": "", "max_tokens": 65536, "context_length": 0, "use_max_completion_tokens": False, "is_vision": True, "timeout_seconds": 180},
            {"label": "vision fallback 3", "api_url": "", "api_key": "", "model_name": "", "max_tokens": 65536, "context_length": 0, "use_max_completion_tokens": False, "is_vision": True, "timeout_seconds": 180},
        ],
    },
    "default_category": "light",
    "tools": _DEFAULT_CHAT_TOOLS_CFG,
    "proxy": {
        "port": 9001,
        "auth_enabled": True,
        "api_key": "",
    },
    "hindsight": {
        "enabled": True,
        "qdrant_url": "http://localhost:6333",
        "qdrant_api_key": "",
        "use_qdrant": False,
        "collection": "hindsight_memory",
        "embedding_dim": 768,
        "max_memory_tokens": 4000,
        "min_similarity": 0.18,
        "retain_delay_seconds": 0,
        "dir": "./.hindsight_memory",
    },
    "tokens": {
        "tool_result_cap": 0,
        "debug_logging": True,
        "read_loop_threshold": 3,
        "read_loop_intervention": "",
        "read_loop_file_threshold": 8,
        "read_loop_file_window": 12,
        "read_loop_file_keep": 1,
        "read_loop_file_intervention": "",
        "search_loop_threshold": 3,
        "search_loop_intervention": "",
        "search_repeat_threshold": 3,
        "search_repeat_intervention": "",
        "response_loop_threshold": 3,
        "generic_tool_loop_threshold": 3,
        "generic_tool_loop_intervention": "",
        "reasoning_cap_chars": 0,
        "reasoning_cap_mode": "note",
        "reasoning_cap_max_restarts": 1,
        "loop_guard_enabled": True,
        "loop_guard_mode": "restart",
        "loop_guard_max_restarts": 1,
        "loop_guard_min_chars": 120,
        "loop_guard_sentence_min": 40,
        "loop_guard_repeats": 3,
        "loop_guard_window": 60,
        "loop_guard_paragraph_min": 200,
        "loop_guard_paragraph_repeats": 2,
        "loop_guard_ngram_chars": 96,
        "loop_guard_ngram_repeats": 3,
        "loop_guard_hint": "",
        "foreign_char_guard_enabled": True,
        "foreign_char_guard_min": 8,
        "foreign_char_guard_ratio": 0.6,
        "foreign_char_guard_window": 240,
        "foreign_char_guard_max_retries": 1,
        "foreign_char_guard_word_min": 2,
        "foreign_char_guard_standalone": True,
        "foreign_char_guard_note": "",
        "coworker": {
            "enabled": True,
            "max_delegations_per_request": 2,
            "task_cap_chars": 8000,
            "result_cap_chars": 0,
            "files_cap_chars": 60000,
            "health_interval_seconds": 60,
            "probe_timeout_seconds": 5,
            "enable_fork_join": True,
            "max_parallel": 3,
            "dispatch_cap_per_request": 12,
            "bg_ttl_seconds": 1800,
            "teach_delegation": True,
            "auto_dispatch": False,
            "files_first": True,
            "driver_mode": True,
            "big_build_nudge": True,
            "thinking_off": False,
            "system_prompt": "You are a co-worker coding model acting as a subagent for planning, code review, brainstorming and parallel implementation tasks. You receive a self-contained task and optional context. Answer with concrete, actionable output: for planning give a step-by-step plan; for review list issues with file/line references and concrete fixes; for coding give complete, idiomatic code. You have NO access to tools, the conversation history or the workspace — work only from what is given to you.",
        },
        "local_sampling": {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 3,
            "dry_penalty_last_n": -1,
            "dry_sequence_breaker": "\n,:,\",*,;,{,}",
            "enable_thinking": True,
            "preserve_thinking": True,
            "thinking_mode": "none",
            "thinking_off": False,
            "anti_loop_system_prompt": "",
        },
    },
}

_ENV_TO_CONFIG: Dict[str, Tuple[str, str]] = {
    "PROXY_PORT": ("proxy", "port"),
    "PROXY_AUTH_ENABLED": ("proxy", "auth_enabled"),
    "PROXY_API_KEY": ("proxy", "api_key"),
    "HINDSIGHT_ENABLED": ("hindsight", "enabled"),
    "QDRANT_URL": ("hindsight", "qdrant_url"),
    "QDRANT_API_KEY": ("hindsight", "qdrant_api_key"),
    "HINDSIGHT_USE_QDRANT": ("hindsight", "use_qdrant"),
    "HINDSIGHT_COLLECTION": ("hindsight", "collection"),
    "HINDSIGHT_EMBEDDING_DIM": ("hindsight", "embedding_dim"),
    "HINDSIGHT_MAX_MEMORY_TOKENS": ("hindsight", "max_memory_tokens"),
    "HINDSIGHT_MIN_SIMILARITY": ("hindsight", "min_similarity"),
    "HINDSIGHT_RETAIN_DELAY_SECONDS": ("hindsight", "retain_delay_seconds"),
    "HINDSIGHT_DIR": ("hindsight", "dir"),
    "TOOL_RESULT_CAP": ("tokens", "tool_result_cap"),
    "DEBUG_LOGGING": ("tokens", "debug_logging"),
    "READ_LOOP_THRESHOLD": ("tokens", "read_loop_threshold"),
    "READ_LOOP_INTERVENTION": ("tokens", "read_loop_intervention"),
    "SEARCH_LOOP_THRESHOLD": ("tokens", "search_loop_threshold"),
    "SEARCH_LOOP_INTERVENTION": ("tokens", "search_loop_intervention"),
    "SEARCH_REPEAT_THRESHOLD": ("tokens", "search_repeat_threshold"),
    "SEARCH_REPEAT_INTERVENTION": ("tokens", "search_repeat_intervention"),
    "RESPONSE_LOOP_THRESHOLD": ("tokens", "response_loop_threshold"),
    "GENERIC_TOOL_LOOP_THRESHOLD": ("tokens", "generic_tool_loop_threshold"),
    "GENERIC_TOOL_LOOP_INTERVENTION": ("tokens", "generic_tool_loop_intervention"),
}


def _env_to_config_val(env_val: str, default_val: Any) -> Any:
    if isinstance(default_val, bool):
        return env_val.lower() in {"1", "true", "yes", "y", "on"}
    if isinstance(default_val, int):
        try:
            return int(env_val)
        except (ValueError, TypeError):
            return default_val
    if isinstance(default_val, float):
        try:
            return float(env_val)
        except (ValueError, TypeError):
            return default_val
    return env_val


def _normalize_model_categories(cfg: Dict[str, Any]) -> None:
    """Stellt sicher, dass light/strong/vision immer Arrays sind (auch bei Legacy-Dict-Format).
    Fehlende Felder werden mit Defaults aus DEFAULT_CONFIG aufgefuellt."""
    cats = cfg.get("model_categories")
    if not isinstance(cats, dict):
        return
    default_cats = DEFAULT_CONFIG.get("model_categories", {})
    for key in ("light", "strong", "vision"):
        cat = cats.get(key)
        if isinstance(cat, dict):
            # Legacy single-dict → in Array wandeln
            cats[key] = [cat]
        elif not isinstance(cat, list) or len(cat) == 0:
            # Kein Array oder leeres Array → Default-Array aus DEFAULT_CONFIG
            default_arr = default_cats.get(key, [])
            cats[key] = json.loads(json.dumps(default_arr))
        else:
            # Array vorhanden: fehlende Felder pro Slot mit Defaults auffuellen
            default_arr = default_cats.get(key, [])
            for i, slot in enumerate(cat):
                if not isinstance(slot, dict):
                    cat[i] = json.loads(json.dumps(default_arr[0] if default_arr else {}))
                    continue
                defaults_for_slot = default_arr[i] if i < len(default_arr) else (default_arr[0] if default_arr else {})
                for field in ("label", "api_url", "api_key", "model_name", "max_tokens",
                               "context_length", "use_max_completion_tokens", "is_vision", "timeout_seconds"):
                    if field not in slot:
                        slot[field] = defaults_for_slot.get(field)
                # Typ-Garantien
                slot["max_tokens"] = int(slot.get("max_tokens", 65536))
                slot["context_length"] = int(slot.get("context_length") or 0)
                slot["timeout_seconds"] = float(slot.get("timeout_seconds", 180))
                slot["use_max_completion_tokens"] = bool(slot.get("use_max_completion_tokens", False))
                slot["is_vision"] = bool(slot.get("is_vision", False))
                # Per-Modell Temperatur-Override: Schalter + Zielwert (Default aus)
                slot["temperature_override_enabled"] = bool(slot.get("temperature_override_enabled", False))
                try:
                    slot["temperature_override"] = float(slot.get("temperature_override", 0.7))
                except (TypeError, ValueError):
                    slot["temperature_override"] = 0.7
    # local bleibt Single-Dict (kann aber auch schon Array sein → normalisieren)
    local_cat = cats.get("local")
    if isinstance(local_cat, list):
        cats["local"] = local_cat[0] if local_cat and isinstance(local_cat[0], dict) else cats.get("local")
    if isinstance(cats.get("local"), dict):
        loc = cats["local"]
        loc.setdefault("label", "local")
        loc.setdefault("api_url", "")
        loc.setdefault("api_key", "")
        loc.setdefault("model_name", "")
        loc.setdefault("max_tokens", 65536)
        loc.setdefault("context_length", 0)
        loc.setdefault("timeout_seconds", 300)
        loc.setdefault("read_timeout_seconds", 120)
        loc.setdefault("retry_on_timeout", 2)
        loc.setdefault("retry_delay_seconds", 5)
        loc.setdefault("use_max_completion_tokens", False)
        loc.setdefault("is_vision", False)
        loc.setdefault("temperature_override_enabled", False)
        loc.setdefault("temperature_override", 0.7)
        loc["temperature_override_enabled"] = bool(loc.get("temperature_override_enabled", False))
        try:
            loc["temperature_override"] = float(loc.get("temperature_override", 0.7))
        except (TypeError, ValueError):
            loc["temperature_override"] = 0.7
    # coworker bleibt ebenfalls Single-Dict (wie local)
    coworker_cat = cats.get("coworker")
    if isinstance(coworker_cat, list):
        cats["coworker"] = coworker_cat[0] if coworker_cat and isinstance(coworker_cat[0], dict) else cats.get("coworker")
    if isinstance(cats.get("coworker"), dict):
        cw = cats["coworker"]
        cw.setdefault("label", "coworker")
        cw.setdefault("api_url", "")
        cw.setdefault("api_key", "")
        cw.setdefault("model_name", "")
        cw.setdefault("max_tokens", 65536)
        cw.setdefault("context_length", 0)
        cw.setdefault("timeout_seconds", 300)
        cw.setdefault("read_timeout_seconds", 120)
        cw.setdefault("retry_on_timeout", 2)
        cw.setdefault("retry_delay_seconds", 5)
        cw.setdefault("use_max_completion_tokens", False)
        cw.setdefault("is_vision", False)
        cw.setdefault("temperature_override_enabled", False)
        cw.setdefault("temperature_override", 0.7)
        cw["temperature_override_enabled"] = bool(cw.get("temperature_override_enabled", False))
        try:
            cw["temperature_override"] = float(cw.get("temperature_override", 0.7))
        except (TypeError, ValueError):
            cw["temperature_override"] = 0.7


def _load_config() -> Dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            _deep_merge(cfg, saved)
        except (json.JSONDecodeError, OSError):
            pass
        _normalize_model_categories(cfg)
        return cfg

    for env_name, (section, key) in _ENV_TO_CONFIG.items():
        val = os.environ.get(env_name)
        if val is not None:
            default_val = DEFAULT_CONFIG.get(section, {}).get(key)
            cfg[section][key] = _env_to_config_val(val, default_val)

    _normalize_model_categories(cfg)
    _save_config(cfg)
    _log(f"config.json aus Env-Vars erzeugt: {CONFIG_PATH}")
    return cfg


def _save_config(cfg: Dict[str, Any]) -> None:
    """Atomares Schreiben (tmp + os.replace) — verhindert halbschriebene
    config.json, wenn proxy.py parallel liest (z.B. bei WebUI-Neustart)."""
    tmp_path = CONFIG_PATH.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, CONFIG_PATH)


# ── Log-Auswertung (Benutzer-Trennung / Namensauflösung) ───────────────────
# proxy.py taggt jede Log-Zeile mit '[user=NAME]', wenn ein Benutzer-Kontext
# aktiv ist. System-Zeilen (Startup, Config, WebUI) haben keinen Tag.
_LOG_USER_TAG_RE = re.compile(r"\[user=([^\]]+)\]")


def _log_user_of_line(line: str) -> str:
    """Extrahiert den Benutzer aus einer Log-Zeile ('[user=NAME]'-Tag)
    oder '' fuer System-Zeilen (Startup, Config, WebUI-Meldungen …)."""
    m = _LOG_USER_TAG_RE.search(line)
    return m.group(1) if m else ""


# ── Benutzer-spezifische Einstellungen (Overlay) ──────────────────────────
_ADMIN_ONLY_CATEGORY_KEYS = {"local"}


def _current_user_from_request(request: Request):
    """User-Objekt des aktuell angemeldeten Benutzers, oder None."""
    token = request.cookies.get(COOKIE_NAME, "")
    return _session_user(token)


def _effective_config_for_user(user) -> Dict[str, Any]:
    """Globale Baseline ⊕ Benutzer-Overlay. 'local' kommt stets aus der
    Baseline (admin-only).

    Ein Benutzer, der noch NIE gespeichert hat (Overlay == None), bekommt
    die Kategorien coworker/light/strong/vision LEER angezeigt — er erbt
    die globalen Modelle nicht. Hat er bereits gespeichert, bleibt sein
    Stand unverändert erhalten; leere Kategorien greifen zur Laufzeit
    automatisch auf 'local' zurück."""
    base = _load_config()
    if user is None or getattr(user, "is_admin", False):
        return base
    settings = getattr(user, "settings", None)
    merged = json.loads(json.dumps(base))
    if settings:
        _deep_merge(merged, settings)
    base_local = base.get("model_categories", {}).get("local")
    if base_local is not None:
        merged.setdefault("model_categories", {})["local"] = json.loads(
            json.dumps(base_local))
    user_cats = (settings or {}).get("model_categories")
    if isinstance(user_cats, dict):
        # Eigenes Modellset massgeblich: Kategorien, die der User nicht
        # fuehrt, sind leer (nicht aus der Baseline geerbt).
        for cat in merged.setdefault("model_categories", {}):
            if cat != "local" and cat not in user_cats:
                merged["model_categories"][cat] = []
    elif settings is None:
        # Neuer User, noch gar nichts gespeichert: Baseline nicht erben.
        for cat in merged.setdefault("model_categories", {}):
            if cat != "local":
                merged["model_categories"][cat] = []
    # Sonst: Overlay vorhanden, aber ohne model_categories (User, der vor
    # dieser Umstellung gespeichert hat) -> Baseline bleibt unveraendert.
    return merged


def _overlay_from_submission(baseline: Dict[str, Any],
                             submitted: Dict[str, Any]) -> Dict[str, Any]:
    """Leitet aus einer eingereichten Konfiguration das minimale Overlay
    gegen die Baseline ab. Admin-only-Kategorien (local) werden verworfen."""
    def diff(base: Any, sub: Any) -> Any:
        if isinstance(base, dict) and isinstance(sub, dict):
            out: Dict[str, Any] = {}
            for k, v in sub.items():
                if k in _ADMIN_ONLY_CATEGORY_KEYS:
                    continue
                if k not in base:
                    out[k] = v
                else:
                    d = diff(base[k], v)
                    if d is not _UNCHANGED:
                        out[k] = d
            return out
        if base != sub:
            return sub
        return _UNCHANGED

    sub = json.loads(json.dumps(submitted))
    # local-Kategorie aus dem Overlay entfernen (admin-only).
    mc = sub.get("model_categories")
    if isinstance(mc, dict):
        for k in list(mc.keys()):
            if k in _ADMIN_ONLY_CATEGORY_KEYS:
                mc.pop(k, None)
    result = diff(baseline, sub)
    if not isinstance(result, dict):
        return {}
    # model_categories unveraendlich uebernehmen: ein diff wuerde Kategorien,
    # die dem Benutzer leer angezeigt werden, als "identisch zur Baseline"
    # verwerfen und er haette sie beim naechsten Laden wieder.
    if isinstance(sub.get("model_categories"), dict):
        result["model_categories"] = sub["model_categories"]
    return result


_UNCHANGED = object()


def _deep_merge(base: Dict, override: Dict) -> None:
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def _mask_key(key: str) -> str:
    if os.getenv("PROXY_MASK_KEYS", "true").lower() in {"0", "false", "no", "off", "n"}:
        return key  # Debug-Mode: Keys im Klartext zeigen
    if not key or len(key) < 8:
        return key
    return key[:4] + "\u2022" * (len(key) - 8) + key[-4:]


# ═══════════════════════════════════════════════════════════════════════════
# HTML Dashboard
# ═══════════════════════════════════════════════════════════════════════════

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LocalProxy v3.0 — Konfiguration</title>
<style>
:root {
  --bg: #0d1117; --surface: #161b22; --surface2: #21262d; --border: #30363d;
  --text: #e6edf3; --text2: #8b949e; --accent: #58a6ff; --accent2: #238636;
  --danger: #f85149; --warn: #d2991d; --radius: 8px;
  --font: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
}
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: var(--font); background: var(--bg); color: var(--text); line-height: 1.5; }
header {
  background: var(--surface); border-bottom: 1px solid var(--border);
  padding: 16px 24px; display: flex; align-items: center; justify-content: space-between;
  position: sticky; top: 0; z-index: 100;
}
header h1 { font-size: 1.3rem; font-weight: 600; }
header .badge { font-size: 0.75rem; background: var(--accent2); color: #fff; padding: 3px 10px; border-radius: 12px; }
header .status { display: flex; gap: 16px; align-items: center; }
nav {
  background: var(--surface); border-bottom: 1px solid var(--border);
  display: flex; gap: 0; padding: 0 24px; overflow-x: auto;
}
nav button {
  background: none; border: none; color: var(--text2); cursor: pointer;
  padding: 12px 20px; font-size: 0.9rem; border-bottom: 2px solid transparent;
  transition: .15s; white-space: nowrap; font-family: var(--font);
}
nav button:hover { color: var(--text); }
nav button.active { color: var(--accent); border-bottom-color: var(--accent); }
main { max-width: 900px; margin: 24px auto; padding: 0 24px; }
section { display: none; }
section.active { display: block; }
.card {
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 20px; margin-bottom: 16px;
}
.card h3 { font-size: 1rem; margin-bottom: 16px; display: flex; align-items: center; gap: 8px; }
.form-group { margin-bottom: 14px; position: relative; }
.pw-wrapper { position: relative; }
.pw-wrapper input { width: 100%; padding-right: 36px; }
.pw-toggle { position: absolute; right: 6px; top: 50%; transform: translateY(-50%); background: none; border: none; color: var(--text2); cursor: pointer; font-size: 0.9rem; padding: 4px; line-height: 1; }
.pw-toggle:hover { color: var(--text); }
.form-group label { display: block; font-size: 0.82rem; color: var(--text2); margin-bottom: 4px; font-weight: 500; }
.form-group .hint { font-size: 0.72rem; color: var(--text2); opacity: 0.7; margin-top: 2px; }
input[type="text"], input[type="url"], input[type="number"], input[type="password"], select, textarea {
  width: 100%; padding: 8px 12px; background: var(--surface2); border: 1px solid var(--border);
  border-radius: 6px; color: var(--text); font-size: 0.9rem; font-family: var(--font);
  transition: border-color .15s;
}
input:focus, select:focus, textarea:focus { outline: none; border-color: var(--accent); }
.row { display: flex; gap: 12px; }
.row > * { flex: 1; }
.toggle-row { display: flex; align-items: center; justify-content: space-between; padding: 8px 0; }
.toggle-row span { font-size: 0.9rem; }
.toggle {
  position: relative; width: 44px; height: 24px; flex-shrink: 0;
}
.toggle input { opacity: 0; width: 0; height: 0; }
.toggle .slider {
  position: absolute; cursor: pointer; top: 0; left: 0; right: 0; bottom: 0;
  background: var(--surface2); border-radius: 24px; border: 1px solid var(--border);
  transition: .2s;
}
.toggle .slider:before {
  content: ""; position: absolute; height: 18px; width: 18px;
  left: 2px; bottom: 2px; background: var(--text2); border-radius: 50%;
  transition: .2s;
}
.toggle input:checked + .slider { background: var(--accent2); border-color: var(--accent2); }
.toggle input:checked + .slider:before { transform: translateX(20px); background: #fff; }
.actions { display: flex; gap: 12px; margin-top: 20px; }
.btn {
  padding: 10px 20px; border: none; border-radius: var(--radius); font-size: 0.9rem;
  cursor: pointer; font-family: var(--font); font-weight: 500;
  transition: background .15s;
}
.btn-primary { background: var(--accent2); color: #fff; }
.btn-primary:hover { background: #2ea043; }
.btn-danger { background: var(--danger); color: #fff; }
.btn-danger:hover { background: #e5534b; }
.btn-small { padding: 6px 12px; border: 1px solid var(--border); border-radius: var(--radius); font-size: 0.78rem; cursor: pointer; font-family: var(--font); background: var(--bg2); color: var(--text); transition: background .15s; }
.btn-small:hover { background: var(--bg3); }
.toast {
  position: fixed; bottom: 24px; right: 24px; padding: 12px 20px;
  border-radius: var(--radius); font-size: 0.85rem; color: #fff;
  opacity: 0; transform: translateY(20px); transition: .3s;
  z-index: 200;
}
.toast.show { opacity: 1; transform: translateY(0); }
.toast.success { background: var(--accent2); }
.toast.error { background: var(--danger); }
.model-tabs { display: flex; gap: 0; margin-bottom: 16px; border-bottom: 1px solid var(--border); }
.model-tabs button {
  background: none; border: none; color: var(--text2); cursor: pointer;
  padding: 8px 16px; font-size: 0.85rem; font-family: var(--font);
  border-bottom: 2px solid transparent;
}
.model-tabs button:hover { color: var(--text); }
.model-tabs button.active { color: var(--accent); border-bottom-color: var(--accent); }
.model-card { display: none; }
.model-card.active { display: block; }
.identifier-list { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.identifier-list code {
  background: var(--bg); border: 1px solid var(--border); border-radius: 6px;
  padding: 2px 8px; font-size: 12px; color: var(--accent);
}
.model-slot { padding: 4px 0; }
.status-line { font-size: 0.8rem; color: var(--text2); margin-top: 4px; }
.status-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; }
.status-dot.ok { background: #3fb950; }
.status-dot.err { background: var(--danger); }
/* Log-Viewer Farbcodierung */
.log-error { color: #f85149; }
.log-warn { color: #d2991d; }
.log-ok { color: #3fb950; }
.log-webui { color: #a371f7; }
.log-req { color: #79c0ff; }

/* ============ CHAT ============ */
.chat-layout { display: flex; gap: 16px; align-items: stretch; min-height: 520px; }
.chat-sidebar {
  width: 250px; flex-shrink: 0; background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); display: flex; flex-direction: column; overflow: hidden;
}
.chat-sidebar-header { padding: 10px; border-bottom: 1px solid var(--border); display: flex; gap: 8px; }
.chat-sidebar-header .btn { flex: 1; padding: 8px 10px; font-size: 0.8rem; }
.chat-session-list { flex: 1; overflow-y: auto; max-height: 600px; }
.chat-session {
  padding: 10px 12px; border-bottom: 1px solid var(--border); cursor: pointer; position: relative;
}
.chat-session:hover { background: var(--surface2); }
.chat-session.active { background: var(--surface2); border-left: 2px solid var(--accent); }
.chat-session .title {
  font-size: 0.82rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  margin-bottom: 2px; padding-right: 16px;
}
.chat-session .meta { font-size: 0.68rem; color: var(--text2); display: flex; gap: 6px; align-items: center; }
.chat-session .del {
  position: absolute; top: 8px; right: 8px; border: none; background: none; color: var(--text2);
  cursor: pointer; font-size: 0.85rem; line-height: 1; opacity: 0; padding: 2px 4px;
}
.chat-session:hover .del { opacity: 1; }
.chat-session .del:hover { color: var(--danger); }
.chat-empty { padding: 24px 16px; font-size: 0.78rem; color: var(--text2); text-align: center; }
.chat-main {
  flex: 1; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  display: flex; flex-direction: column; overflow: hidden; min-width: 0;
}
.chat-toolbar {
  padding: 10px 12px; border-bottom: 1px solid var(--border); display: flex; gap: 10px; align-items: center;
  flex-wrap: wrap;
}
.chat-toolbar select { width: auto; padding: 6px 10px; font-size: 0.82rem; }
.chat-toolbar .tool-toggles {
  display: flex; gap: 4px; flex-wrap: wrap;
}
.chat-toolbar .tool-chip {
  font-size: 0.72rem; color: var(--text2); background: rgba(255,255,255,0.04);
  border: 1px solid var(--border); border-radius: 999px; padding: 3px 9px;
  display: inline-flex; align-items: center; gap: 5px; cursor: default; user-select: none;
}
.chat-toolbar .tool-chip.active { color: var(--accent); border-color: var(--accent); opacity: 1; }
.chat-toolbar .tool-chip:not(.active) { opacity: 0.55; }
.chat-toolbar .tool-chip { cursor: pointer; user-select: none; }
.chat-toolbar .tool-chip:hover { opacity: 1; }
.chat-toolbar .vision-badge { font-size: 0.7rem; color: var(--warn); }
.chat-toolbar .spacer { flex: 1; }
.chat-title-input {
  background: none; border: 1px solid transparent; color: var(--text); font-size: 0.85rem;
  font-weight: 600; padding: 4px 6px; max-width: 260px;
}
.chat-title-input:hover, .chat-title-input:focus { border-color: var(--border); outline: none; }
.chat-log { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; min-height: 340px; max-height: 60vh; }
.chat-msg { display: flex; flex-direction: column; gap: 4px; max-width: 85%; }
.chat-msg.user { align-self: flex-end; align-items: flex-end; }
.chat-msg.assistant { align-self: flex-start; }
.chat-msg .role { font-size: 0.68rem; color: var(--text2); font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }
.chat-msg .body {
  background: var(--surface2); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 10px 14px; font-size: 0.88rem; white-space: pre-wrap; word-wrap: break-word; width: 100%;
}
.chat-msg.user .body { background: #1f6feb22; border-color: #1f6feb55; }
.chat-msg .body img { max-width: 320px; border-radius: 6px; margin-top: 6px; display: block; }
.chat-msg pre.codeblock {
  background: #0d1117; border: 1px solid var(--border); border-radius: 6px; padding: 10px;
  overflow-x: auto; font-size: 0.8rem; margin: 6px 0; font-family: ui-monospace, monospace;
}
.chat-msg .tool-progress {
  font-size: 0.74rem; color: var(--warn); background: rgba(255,255,255,0.03);
  border-left: 2px solid var(--accent); padding: 4px 8px; margin-bottom: 6px;
  white-space: pre-wrap; word-break: break-word; max-height: 120px; overflow-y: auto;
}
.chat-msg details.reasoning { margin-top: 6px; font-size: 0.75rem; color: var(--text2); }
.chat-msg details.reasoning summary { cursor: pointer; }
.chat-msg details.reasoning pre { white-space: pre-wrap; margin-top: 4px; max-height: 200px; overflow-y: auto; }
.chat-attachments { display: flex; flex-wrap: wrap; gap: 6px; padding: 0 12px 8px; }
.chat-attachment {
  background: var(--surface2); border: 1px solid var(--border); border-radius: 6px;
  font-size: 0.72rem; padding: 4px 8px; display: flex; gap: 6px; align-items: center; max-width: 300px;
}
.chat-attachment .thumb { width: 28px; height: 28px; object-fit: cover; border-radius: 4px; }
.chat-attachment button { border: none; background: none; color: var(--text2); cursor: pointer; }
.chat-attachment button:hover { color: var(--danger); }
.chat-input-row { border-top: 1px solid var(--border); padding: 10px 12px; display: flex; gap: 8px; align-items: flex-end; }
.chat-input-row textarea {
  flex: 1; resize: none; min-height: 44px; max-height: 180px; font-family: var(--font); font-size: 0.9rem;
}
.chat-input-row .icon-btn {
  width: 38px; height: 38px; border: 1px solid var(--border); background: var(--surface2); color: var(--text2);
  border-radius: 8px; cursor: pointer; font-size: 1.05rem; flex-shrink: 0;
}
.chat-input-row .icon-btn:hover:not(:disabled) { color: var(--text); border-color: var(--accent); }
.chat-input-row .icon-btn:disabled { opacity: 0.4; cursor: not-allowed; }
.chat-input-row .send-btn { background: var(--accent2); border: none; color: #fff; font-weight: 600; }
.chat-input-row .send-btn:hover:not(:disabled) { background: #2ea043; }
.chat-status { font-size: 0.7rem; color: var(--text2); padding: 0 12px 6px; min-height: 16px; }
.chat-status.err { color: var(--danger); }
.chat-welcome { margin: auto; text-align: center; color: var(--text2); font-size: 0.85rem; padding: 30px; }

</style>
</head>
<body>
<header>
  <h1>LocalProxy <span class="badge">v3.0</span></h1>
  <div class="status">
    <span id="statusIndicator"><span class="status-dot" id="statusDot"></span><span id="statusText"></span></span>
    <small style="color:var(--text2)">Port <span id="proxyPort">9001</span></small>
    <button class="btn btn-small" onclick="logout()" title="Abmelden">⎋ Abmelden</button>
  </div>
</header>
<nav>
  <button data-section="models" class="active">Modelle</button>
  <button data-section="hindsight">Hindsight</button>
  <button data-section="proxy">Proxy</button>
  <button data-section="tools">Tools</button>
  <button data-section="chat">Chat</button>
  <button data-section="logs">Logs</button>
  <button data-section="account">Konto</button>
  <button data-section="users" id="navUsers" style="display:none">Benutzer</button>
</nav>
<main>

  <!-- ====== SEKTION: MODELLE ====== -->
  <section id="section-models" class="active">
    <div class="card">
      <h3>Default-Kategorie</h3>
      <div class="form-group">
        <label>Standard-Kategorie (wenn kein --flag im Prompt)</label>
        <select id="defaultCategory">
          <option value="local">local — lokales Modell</option>
          <option value="coworker">coworker — Co-Worker (2. lokales Modell)</option>
          <option value="light">light — schnelles Cloud-Modell</option>
          <option value="strong">strong — leistungsstarkes Modell</option>
          <option value="vision">vision — multimodales Modell</option>
        </select>
      </div>
    </div>

    <div class="card">
      <h3>Modell-Identifier (body["model"])</h3>
      <div class="hint">
        Diese IDs im Client (z.B. VS Code Copilot) als Modellname eintragen.
        <code>light2</code> = 2. Slot der Kategorie <code>light</code>;
        ein Modellname wie <code>Qwen3.8-27b</code> wird in allen Kategorien gesucht.
      </div>
      <div id="identifierList" class="identifier-list">
        <span class="hint">Lade…</span>
      </div>
    </div>

    <div class="card">
      <h3>Modell-Kategorien</h3>
      <div class="model-tabs">
        <button data-model="local" class="active">local</button>
        <button data-model="coworker">coworker</button>
        <button data-model="light">light</button>
        <button data-model="strong">strong</button>
        <button data-model="vision">vision</button>
      </div>

      <div id="modelCard_local" class="model-card active">
        <div class="form-group">
          <label>API URL (OpenAI-kompatibel)</label>
          <input type="url" id="local_api_url" placeholder="http://localhost:8000/v1/chat/completions">
        </div>
        <div class="form-group">
          <label>API Key</label>
          <input type="password" id="local_api_key" placeholder="sk-...">
        </div>
        <div class="form-group">
          <label>Model Name</label>
          <input type="text" id="local_model_name" placeholder="Qwen/Qwen3-Next-80B">
        </div>
        <div class="row">
          <div class="form-group">
            <label>Max Tokens</label>
            <input type="number" id="local_max_tokens" min="1" max="256000">
          </div>
          <div class="form-group">
            <label>Context Length (tokens)</label>
            <input type="number" id="local_context_length" min="0" max="100000000">
            <div class="hint">Context-Fenster des Modells (0 = auto: API-Query, sonst Fallback). Bestimmt das Cap fuer Chat-Attachments.</div>
          </div>
          <div class="form-group">
            <label>Timeout (Sekunden)</label>
            <input type="number" id="local_timeout_seconds" min="10" max="3600">
          </div>
        </div>
        <div class="row">
          <div class="form-group">
            <label>Read-Timeout (Sekunden)</label>
            <input type="number" id="local_read_timeout_seconds" min="10" max="3600">
            <div class="hint">Max. Wartezeit auf Antwort-Daten. Bei Haengern: hier niedriger setzen.</div>
          </div>
          <div class="form-group">
            <label>Auto-Retries bei Timeout</label>
            <input type="number" id="local_retry_on_timeout" min="0" max="10">
            <div class="hint">Wie oft automatisch erneut versucht wird (0=aus).</div>
          </div>
          <div class="form-group">
            <label>Retry-Verzoegerung (s)</label>
            <input type="number" id="local_retry_delay_seconds" min="1" max="120">
          </div>
        </div>
        <div class="toggle-row">
          <span>max_completion_tokens (statt max_tokens)</span>
          <label class="toggle"><input type="checkbox" id="local_use_max_completion_tokens"><span class="slider"></span></label>
        </div>
        <div class="toggle-row">
          <span>Vision (image_url Support)</span>
          <label class="toggle"><input type="checkbox" id="local_is_vision"><span class="slider"></span></label>
        </div>
        <div class="row">
          <div class="form-group">
            <label>Temperatur-Override</label>
            <div class="toggle-row" style="margin:0;padding:0;border:0">
              <span>Aktiv (patcht temperature fuer dieses Modell)</span>
              <label class="toggle"><input type="checkbox" id="local_temperature_override_enabled"><span class="slider"></span></label>
            </div>
            <div class="hint">Aus = Client-Einstellung (z.B. Copilot) bleibt unveraendert. An = temperature wird auf den Wert rechts gepatcht.</div>
          </div>
          <div class="form-group">
            <label>Temperatur-Wert</label>
            <input type="number" id="local_temperature_override" min="0" max="2" step="0.05" placeholder="0.7">
            <div class="hint">Nur wirksam, wenn der Override aktiviert ist.</div>
          </div>
        </div>
        <div class="toggle-row">
          <span>Thinking OFF erzwingen (Reasoning deaktivieren — überschreibt Client-Request, Thinking Mode und Reasoning-Restart)</span>
          <label class="toggle"><input type="checkbox" id="local_thinking_off"><span class="slider"></span></label>
        </div>
        <button class="btn btn-primary" onclick="testCategory('local')" style="margin-top:8px">Test-Endpunkt</button>
        <div class="status-line" id="local_test_status"></div>
      </div>

      <div id="modelCard_coworker" class="model-card">
        <div class="form-group">
          <label>API URL (OpenAI-kompatibel)</label>
          <input type="url" id="coworker_api_url" placeholder="http://192.168.x.x:8000/v1/chat/completions">
          <div class="hint">Zweites lokales Modell auf separater Hardware. Wird als ask_coworker-Tool bei Kategorie 'local' injiziert (nur wenn Health-Check OK).</div>
        </div>
        <div class="form-group">
          <label>API Key</label>
          <input type="password" id="coworker_api_key" placeholder="sk-...">
        </div>
        <div class="form-group">
          <label>Model Name</label>
          <input type="text" id="coworker_model_name" placeholder="z.B. Qwen3-Coder">
        </div>
        <div class="row">
          <div class="form-group">
            <label>Max Tokens</label>
            <input type="number" id="coworker_max_tokens" min="1" max="256000">
          </div>
          <div class="form-group">
            <label>Context Length (tokens)</label>
            <input type="number" id="coworker_context_length" min="0" max="100000000">
          </div>
          <div class="form-group">
            <label>Timeout (Sekunden)</label>
            <input type="number" id="coworker_timeout_seconds" min="10" max="3600">
          </div>
        </div>
        <div class="row">
          <div class="form-group">
            <label>Read-Timeout (Sekunden)</label>
            <input type="number" id="coworker_read_timeout_seconds" min="10" max="3600">
          </div>
          <div class="form-group">
            <label>Auto-Retries bei Timeout</label>
            <input type="number" id="coworker_retry_on_timeout" min="0" max="10">
          </div>
          <div class="form-group">
            <label>Retry-Verzoegerung (s)</label>
            <input type="number" id="coworker_retry_delay_seconds" min="1" max="120">
          </div>
        </div>
        <div class="toggle-row">
          <span>max_completion_tokens (statt max_tokens)</span>
          <label class="toggle"><input type="checkbox" id="coworker_use_max_completion_tokens"><span class="slider"></span></label>
        </div>
        <div class="toggle-row">
          <span>Vision (image_url Support)</span>
          <label class="toggle"><input type="checkbox" id="coworker_is_vision"><span class="slider"></span></label>
        </div>
        <div class="row">
          <div class="form-group">
            <label>Temperatur-Override</label>
            <div class="toggle-row" style="margin:0;padding:0;border:0">
              <span>Aktiv (patcht temperature fuer dieses Modell)</span>
              <label class="toggle"><input type="checkbox" id="coworker_temperature_override_enabled"><span class="slider"></span></label>
            </div>
            <div class="hint">Aus = Client-Einstellung (z.B. Copilot) bleibt unveraendert. An = temperature wird auf den Wert rechts gepatcht.</div>
          </div>
          <div class="form-group">
            <label>Temperatur-Wert</label>
            <input type="number" id="coworker_temperature_override" min="0" max="2" step="0.05" placeholder="0.7">
            <div class="hint">Nur wirksam, wenn der Override aktiviert ist.</div>
          </div>
        </div>
        <button class="btn btn-primary" onclick="testCategory('coworker')" style="margin-top:8px">Test-Endpunkt</button>
        <div class="status-line" id="coworker_test_status"></div>

        <h4 style="margin:16px 0 8px;color:#58a6ff;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.5px">Delegation (ask_coworker)</h4>
        <div class="toggle-row">
          <span>Co-Worker-Delegation aktiviert</span>
          <label class="toggle"><input type="checkbox" id="coworker_enabled" checked><span class="slider"></span></label>
        </div>
        <div class="row">
          <div class="form-group">
            <label>Max. Delegationen pro Request</label>
            <input type="number" id="coworker_max_delegations" min="0" max="20">
            <div class="hint">Schutz gegen Delegation-Loops (0=sofort blocken).</div>
          </div>
          <div class="form-group">
            <label>Task-Cap (Zeichen)</label>
            <input type="number" id="coworker_task_cap" min="100" max="100000">
          </div>
          <div class="form-group">
            <label>Result-Cap (Zeichen)</label>
            <input type="number" id="coworker_result_cap" min="0" max="1000000">
            <div class="hint">Kürzt Co-Worker-Ergebnisse vor der Rückgabe an das Hauptmodell — 0 = aus (Code-Lieferungen nicht abschneiden).</div>
          </div>
          <div class="form-group">
            <label>Datei-Kontext-Cap (Zeichen)</label>
            <input type="number" id="coworker_files_cap" min="0" max="500000">
            <div class="hint">Automatisch angehängte Dateiinhalte (Attachments + Tool-Ergebnisse) aus dem Chat — 0 = deaktiviert.</div>
          </div>
        </div>
        <div class="row">
          <div class="form-group">
            <label>Health-Check-Intervall (s)</label>
            <input type="number" id="coworker_health_interval" min="5" max="3600">
          </div>
          <div class="form-group">
            <label>Probe-Timeout (s)</label>
            <input type="number" id="coworker_probe_timeout" min="1" max="60">
          </div>
        </div>
        <h4 style="margin:16px 0 8px;color:#58a6ff;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.5px">Fork-Join (dispatch/collect)</h4>
        <div class="toggle-row">
          <span>Fork-Join aktiviert (dispatch_coworker + collect_coworker)</span>
          <label class="toggle"><input type="checkbox" id="coworker_fork_join" checked><span class="slider"></span></label>
        </div>
        <div class="toggle-row">
          <span>Delegations-Anleitung injizieren (system-Message: wann/wie Coworker-Tools nutzen)</span>
          <label class="toggle"><input type="checkbox" id="coworker_teach_delegation" checked><span class="slider"></span></label>
        </div>
        <div class="toggle-row">
          <span>Treiber/Experte-Rollenmodell (Hauptmodell = schneller Treiber, Coworker = teurer Experte nur für dichten Code)</span>
          <label class="toggle"><input type="checkbox" id="coworker_driver_mode" checked><span class="slider"></span></label>
        </div>
        <div class="toggle-row">
          <span>Auto-Dispatch von Todos (verteilt ALLE not-started manage_todo_list-Einträge automatisch an den Coworker — ohne Tool-Zugriff, erzeugt Duplikate; nur mit Fork-Join wirksam)</span>
          <label class="toggle"><input type="checkbox" id="coworker_auto_dispatch"><span class="slider"></span></label>
        </div>
        <div class="toggle-row">
          <span>Dateikontext vor der Task-Injection (Praefix-Cache-Sharing über parallele Tasks)</span>
          <label class="toggle"><input type="checkbox" id="coworker_files_first" checked><span class="slider"></span></label>
        </div>
        <div class="toggle-row">
          <span>Big-Build-Nudge (bei "complete/build a …"-Aufträgen Delegations-Hinweis an die User-Message)</span>
          <label class="toggle"><input type="checkbox" id="coworker_big_build_nudge" checked><span class="slider"></span></label>
        </div>
        <div class="toggle-row">
          <span>Thinking OFF erzwingen (Experte antwortet ohne Reasoning — überschreibt reasoning_effort und enable_thinking auf allen Coworker-Pfaden)</span>
          <label class="toggle"><input type="checkbox" id="coworker_thinking_off"><span class="slider"></span></label>
        </div>
        <div class="row">
          <div class="form-group">
            <label>Max. parallele BG-Tasks (Semaphore)</label>
            <input type="number" id="coworker_max_parallel" min="1" max="32">
            <div class="hint">Gleichzeitige Co-Worker-Calls — ask_coworker und dispatch zählen gemeinsam. Bei SGLang max_running_requests=4: 3 setzen, einen Slot frei lassen.</div>
          </div>
          <div class="form-group">
            <label>Dispatch-Cap pro Request</label>
            <input type="number" id="coworker_dispatch_cap" min="1" max="50">
            <div class="hint">Schutz gegen Dispatch-Flooding (12 = Standard).</div>
          </div>
          <div class="form-group">
            <label>BG-TTL (s)</label>
            <input type="number" id="coworker_bg_ttl" min="60" max="86400">
            <div class="hint">Hintergrund-Tasks laufen maximal so lange, dann Ablauf (1800 = 30 min).</div>
          </div>
        </div>
        <div class="form-group">
          <label>Co-Worker System-Prompt (Rolle als Subagent)</label>
          <textarea id="coworker_system_prompt" rows="5" style="width:100%;font-family:monospace;font-size:0.8rem"></textarea>
        </div>
      </div>

      <div id="modelCard_light" class="model-card">
        <!-- ── Slot 1: Primary ── -->
        <div class="model-slot">
          <h4 style="margin:12px 0 8px;color:#58a6ff;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.5px">Primary</h4>
          <div class="form-group">
            <label>Label</label>
            <input type="text" id="light_label_1" placeholder="z.B. OpenAI GPT-4.1-mini">
          </div>
          <div class="form-group">
            <label>API URL (OpenAI-kompatibel)</label>
            <input type="url" id="light_api_url" placeholder="https://api.openai.com/v1/chat/completions">
          </div>
          <div class="form-group">
            <label>API Key</label>
            <input type="password" id="light_api_key" placeholder="sk-...">
          </div>
          <div class="form-group">
            <label>Model Name</label>
            <input type="text" id="light_model_name" placeholder="gpt-4.1-mini">
          </div>
          <div class="row">
            <div class="form-group">
              <label>Max Tokens</label>
              <input type="number" id="light_max_tokens" min="1" max="256000">
            </div>
            <div class="form-group">
              <label>Context Length (tokens)</label>
              <input type="number" id="light_context_length" min="0" max="100000000">
            </div>
            <div class="form-group">
              <label>Timeout (Sekunden)</label>
              <input type="number" id="light_timeout_seconds" min="10" max="3600">
            </div>
          </div>
          <div class="toggle-row">
            <span>max_completion_tokens (statt max_tokens)</span>
            <label class="toggle"><input type="checkbox" id="light_use_max_completion_tokens"><span class="slider"></span></label>
          </div>
          <div class="toggle-row">
            <span>Vision (image_url Support)</span>
            <label class="toggle"><input type="checkbox" id="light_is_vision"><span class="slider"></span></label>
          </div>
          <div class="row">
            <div class="form-group">
              <label>Temperatur-Override</label>
              <div class="toggle-row" style="margin:0;padding:0;border:0">
                <span>Aktiv (patcht temperature fuer dieses Modell)</span>
                <label class="toggle"><input type="checkbox" id="light_temperature_override_enabled"><span class="slider"></span></label>
              </div>
              <div class="hint">Aus = Client-Einstellung (z.B. Copilot) bleibt unveraendert. An = temperature wird auf den Wert rechts gepatcht.</div>
            </div>
            <div class="form-group">
              <label>Temperatur-Wert</label>
              <input type="number" id="light_temperature_override" min="0" max="2" step="0.05" placeholder="0.7">
              <div class="hint">Nur wirksam, wenn der Override aktiviert ist.</div>
            </div>
          </div>
          <button class="btn btn-small" onclick="testCategory('light',1)" style="margin-top:8px">Test Slot 1</button>
          <div class="status-line" id="light_test_status"></div>
        </div>

        <!-- ── Slot 2: Fallback ── -->
        <hr style="border-color:#30363d;margin:16px 0">
        <div class="model-slot">
          <h4 style="margin:0 0 8px;color:#f0883e;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.5px">Fallback 2</h4>
          <div class="form-group">
            <label>Label</label>
            <input type="text" id="light_label_2" placeholder="z.B. Gemini-2.5-flash">
          </div>
          <div class="form-group">
            <label>API URL</label>
            <input type="url" id="light_api_url_2" placeholder="https://api.openai.com/v1/chat/completions">
          </div>
          <div class="form-group">
            <label>API Key</label>
            <input type="password" id="light_api_key_2" placeholder="sk-...">
          </div>
          <div class="form-group">
            <label>Model Name</label>
            <input type="text" id="light_model_name_2" placeholder="gpt-4.1-mini">
          </div>
          <div class="row">
            <div class="form-group">
              <label>Max Tokens</label>
              <input type="number" id="light_max_tokens_2" min="1" max="256000">
            </div>
            <div class="form-group">
              <label>Context Length (tokens)</label>
              <input type="number" id="light_context_length_2" min="0" max="100000000">
            </div>
            <div class="form-group">
              <label>Timeout (Sekunden)</label>
              <input type="number" id="light_timeout_seconds_2" min="10" max="3600">
            </div>
          </div>
          <div class="toggle-row">
            <span>max_completion_tokens (statt max_tokens)</span>
            <label class="toggle"><input type="checkbox" id="light_use_max_completion_tokens_2"><span class="slider"></span></label>
          </div>
          <div class="toggle-row">
            <span>Vision (image_url Support)</span>
            <label class="toggle"><input type="checkbox" id="light_is_vision_2"><span class="slider"></span></label>
          </div>
          <div class="row">
            <div class="form-group">
              <label>Temperatur-Override</label>
              <div class="toggle-row" style="margin:0;padding:0;border:0">
                <span>Aktiv (patcht temperature fuer dieses Modell)</span>
                <label class="toggle"><input type="checkbox" id="light_temperature_override_enabled_2"><span class="slider"></span></label>
              </div>
              <div class="hint">Aus = Client-Einstellung (z.B. Copilot) bleibt unveraendert. An = temperature wird auf den Wert rechts gepatcht.</div>
            </div>
            <div class="form-group">
              <label>Temperatur-Wert</label>
              <input type="number" id="light_temperature_override_2" min="0" max="2" step="0.05" placeholder="0.7">
              <div class="hint">Nur wirksam, wenn der Override aktiviert ist.</div>
            </div>
          </div>
          <button class="btn btn-small" onclick="testCategory('light',2)" style="margin-top:8px">Test Slot 2</button>
          <div class="status-line" id="light_test_status_2"></div>
        </div>

        <!-- ── Slot 3: Fallback ── -->
        <hr style="border-color:#30363d;margin:16px 0">
        <div class="model-slot">
          <h4 style="margin:0 0 8px;color:#f0883e;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.5px">Fallback 3</h4>
          <div class="form-group">
            <label>Label</label>
            <input type="text" id="light_label_3" placeholder="z.B. DeepSeek-Chat">
          </div>
          <div class="form-group">
            <label>API URL</label>
            <input type="url" id="light_api_url_3" placeholder="https://api.openai.com/v1/chat/completions">
          </div>
          <div class="form-group">
            <label>API Key</label>
            <input type="password" id="light_api_key_3" placeholder="sk-...">
          </div>
          <div class="form-group">
            <label>Model Name</label>
            <input type="text" id="light_model_name_3" placeholder="gpt-4.1-mini">
          </div>
          <div class="row">
            <div class="form-group">
              <label>Max Tokens</label>
              <input type="number" id="light_max_tokens_3" min="1" max="256000">
            </div>
            <div class="form-group">
              <label>Context Length (tokens)</label>
              <input type="number" id="light_context_length_3" min="0" max="100000000">
            </div>
            <div class="form-group">
              <label>Timeout (Sekunden)</label>
              <input type="number" id="light_timeout_seconds_3" min="10" max="3600">
            </div>
          </div>
          <div class="toggle-row">
            <span>max_completion_tokens (statt max_tokens)</span>
            <label class="toggle"><input type="checkbox" id="light_use_max_completion_tokens_3"><span class="slider"></span></label>
          </div>
          <div class="toggle-row">
            <span>Vision (image_url Support)</span>
            <label class="toggle"><input type="checkbox" id="light_is_vision_3"><span class="slider"></span></label>
          </div>
          <div class="row">
            <div class="form-group">
              <label>Temperatur-Override</label>
              <div class="toggle-row" style="margin:0;padding:0;border:0">
                <span>Aktiv (patcht temperature fuer dieses Modell)</span>
                <label class="toggle"><input type="checkbox" id="light_temperature_override_enabled_3"><span class="slider"></span></label>
              </div>
              <div class="hint">Aus = Client-Einstellung (z.B. Copilot) bleibt unveraendert. An = temperature wird auf den Wert rechts gepatcht.</div>
            </div>
            <div class="form-group">
              <label>Temperatur-Wert</label>
              <input type="number" id="light_temperature_override_3" min="0" max="2" step="0.05" placeholder="0.7">
              <div class="hint">Nur wirksam, wenn der Override aktiviert ist.</div>
            </div>
          </div>
          <button class="btn btn-small" onclick="testCategory('light',3)" style="margin-top:8px">Test Slot 3</button>
          <div class="status-line" id="light_test_status_3"></div>
        </div>
      </div>

      <div id="modelCard_strong" class="model-card">
        <!-- ── Slot 1: Primary ── -->
        <div class="model-slot">
          <h4 style="margin:12px 0 8px;color:#58a6ff;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.5px">Primary</h4>
          <div class="form-group">
            <label>Label</label>
            <input type="text" id="strong_label_1" placeholder="z.B. Claude Sonnet">
          </div>
          <div class="form-group">
            <label>API URL (OpenAI-kompatibel)</label>
            <input type="url" id="strong_api_url" placeholder="https://api.anthropic.com/v1/chat/completions">
          </div>
          <div class="form-group">
            <label>API Key</label>
            <input type="password" id="strong_api_key" placeholder="sk-ant-...">
          </div>
          <div class="form-group">
            <label>Model Name</label>
            <input type="text" id="strong_model_name" placeholder="claude-sonnet-4-20250514">
          </div>
          <div class="row">
            <div class="form-group">
              <label>Max Tokens</label>
              <input type="number" id="strong_max_tokens" min="1" max="256000">
            </div>
            <div class="form-group">
              <label>Context Length (tokens)</label>
              <input type="number" id="strong_context_length" min="0" max="100000000">
            </div>
            <div class="form-group">
              <label>Timeout (Sekunden)</label>
              <input type="number" id="strong_timeout_seconds" min="10" max="3600">
            </div>
          </div>
          <div class="toggle-row">
            <span>max_completion_tokens (statt max_tokens)</span>
            <label class="toggle"><input type="checkbox" id="strong_use_max_completion_tokens"><span class="slider"></span></label>
          </div>
          <div class="toggle-row">
            <span>Vision (image_url Support)</span>
            <label class="toggle"><input type="checkbox" id="strong_is_vision"><span class="slider"></span></label>
          </div>
          <div class="row">
            <div class="form-group">
              <label>Temperatur-Override</label>
              <div class="toggle-row" style="margin:0;padding:0;border:0">
                <span>Aktiv (patcht temperature fuer dieses Modell)</span>
                <label class="toggle"><input type="checkbox" id="strong_temperature_override_enabled"><span class="slider"></span></label>
              </div>
              <div class="hint">Aus = Client-Einstellung (z.B. Copilot) bleibt unveraendert. An = temperature wird auf den Wert rechts gepatcht.</div>
            </div>
            <div class="form-group">
              <label>Temperatur-Wert</label>
              <input type="number" id="strong_temperature_override" min="0" max="2" step="0.05" placeholder="0.7">
              <div class="hint">Nur wirksam, wenn der Override aktiviert ist.</div>
            </div>
          </div>
          <button class="btn btn-small" onclick="testCategory('strong',1)" style="margin-top:8px">Test Slot 1</button>
          <div class="status-line" id="strong_test_status"></div>
        </div>

        <!-- ── Slot 2: Fallback ── -->
        <hr style="border-color:#30363d;margin:16px 0">
        <div class="model-slot">
          <h4 style="margin:0 0 8px;color:#f0883e;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.5px">Fallback 2</h4>
          <div class="form-group">
            <label>Label</label>
            <input type="text" id="strong_label_2" placeholder="z.B. Gemini 2.5 Pro">
          </div>
          <div class="form-group">
            <label>API URL</label>
            <input type="url" id="strong_api_url_2" placeholder="https://api.anthropic.com/v1/chat/completions">
          </div>
          <div class="form-group">
            <label>API Key</label>
            <input type="password" id="strong_api_key_2" placeholder="sk-ant-...">
          </div>
          <div class="form-group">
            <label>Model Name</label>
            <input type="text" id="strong_model_name_2" placeholder="claude-sonnet-4-20250514">
          </div>
          <div class="row">
            <div class="form-group">
              <label>Max Tokens</label>
              <input type="number" id="strong_max_tokens_2" min="1" max="256000">
            </div>
            <div class="form-group">
              <label>Context Length (tokens)</label>
              <input type="number" id="strong_context_length_2" min="0" max="100000000">
            </div>
            <div class="form-group">
              <label>Timeout (Sekunden)</label>
              <input type="number" id="strong_timeout_seconds_2" min="10" max="3600">
            </div>
          </div>
          <div class="toggle-row">
            <span>max_completion_tokens (statt max_tokens)</span>
            <label class="toggle"><input type="checkbox" id="strong_use_max_completion_tokens_2"><span class="slider"></span></label>
          </div>
          <div class="toggle-row">
            <span>Vision (image_url Support)</span>
            <label class="toggle"><input type="checkbox" id="strong_is_vision_2"><span class="slider"></span></label>
          </div>
          <div class="row">
            <div class="form-group">
              <label>Temperatur-Override</label>
              <div class="toggle-row" style="margin:0;padding:0;border:0">
                <span>Aktiv (patcht temperature fuer dieses Modell)</span>
                <label class="toggle"><input type="checkbox" id="strong_temperature_override_enabled_2"><span class="slider"></span></label>
              </div>
              <div class="hint">Aus = Client-Einstellung (z.B. Copilot) bleibt unveraendert. An = temperature wird auf den Wert rechts gepatcht.</div>
            </div>
            <div class="form-group">
              <label>Temperatur-Wert</label>
              <input type="number" id="strong_temperature_override_2" min="0" max="2" step="0.05" placeholder="0.7">
              <div class="hint">Nur wirksam, wenn der Override aktiviert ist.</div>
            </div>
          </div>
          <button class="btn btn-small" onclick="testCategory('strong',2)" style="margin-top:8px">Test Slot 2</button>
          <div class="status-line" id="strong_test_status_2"></div>
        </div>

        <!-- ── Slot 3: Fallback ── -->
        <hr style="border-color:#30363d;margin:16px 0">
        <div class="model-slot">
          <h4 style="margin:0 0 8px;color:#f0883e;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.5px">Fallback 3</h4>
          <div class="form-group">
            <label>Label</label>
            <input type="text" id="strong_label_3" placeholder="z.B. DeepSeek-V3">
          </div>
          <div class="form-group">
            <label>API URL</label>
            <input type="url" id="strong_api_url_3" placeholder="https://api.anthropic.com/v1/chat/completions">
          </div>
          <div class="form-group">
            <label>API Key</label>
            <input type="password" id="strong_api_key_3" placeholder="sk-ant-...">
          </div>
          <div class="form-group">
            <label>Model Name</label>
            <input type="text" id="strong_model_name_3" placeholder="claude-sonnet-4-20250514">
          </div>
          <div class="row">
            <div class="form-group">
              <label>Max Tokens</label>
              <input type="number" id="strong_max_tokens_3" min="1" max="256000">
            </div>
            <div class="form-group">
              <label>Context Length (tokens)</label>
              <input type="number" id="strong_context_length_3" min="0" max="100000000">
            </div>
            <div class="form-group">
              <label>Timeout (Sekunden)</label>
              <input type="number" id="strong_timeout_seconds_3" min="10" max="3600">
            </div>
          </div>
          <div class="toggle-row">
            <span>max_completion_tokens (statt max_tokens)</span>
            <label class="toggle"><input type="checkbox" id="strong_use_max_completion_tokens_3"><span class="slider"></span></label>
          </div>
          <div class="toggle-row">
            <span>Vision (image_url Support)</span>
            <label class="toggle"><input type="checkbox" id="strong_is_vision_3"><span class="slider"></span></label>
          </div>
          <div class="row">
            <div class="form-group">
              <label>Temperatur-Override</label>
              <div class="toggle-row" style="margin:0;padding:0;border:0">
                <span>Aktiv (patcht temperature fuer dieses Modell)</span>
                <label class="toggle"><input type="checkbox" id="strong_temperature_override_enabled_3"><span class="slider"></span></label>
              </div>
              <div class="hint">Aus = Client-Einstellung (z.B. Copilot) bleibt unveraendert. An = temperature wird auf den Wert rechts gepatcht.</div>
            </div>
            <div class="form-group">
              <label>Temperatur-Wert</label>
              <input type="number" id="strong_temperature_override_3" min="0" max="2" step="0.05" placeholder="0.7">
              <div class="hint">Nur wirksam, wenn der Override aktiviert ist.</div>
            </div>
          </div>
          <button class="btn btn-small" onclick="testCategory('strong',3)" style="margin-top:8px">Test Slot 3</button>
          <div class="status-line" id="strong_test_status_3"></div>
        </div>
      </div>

      <div id="modelCard_vision" class="model-card">
        <!-- ── Slot 1: Primary ── -->
        <div class="model-slot">
          <h4 style="margin:12px 0 8px;color:#58a6ff;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.5px">Primary</h4>
          <div class="form-group">
            <label>Label</label>
            <input type="text" id="vision_label_1" placeholder="z.B. GPT-4o">
          </div>
          <div class="form-group">
            <label>API URL (OpenAI-kompatibel)</label>
            <input type="url" id="vision_api_url" placeholder="https://api.openai.com/v1/chat/completions">
          </div>
          <div class="form-group">
            <label>API Key</label>
            <input type="password" id="vision_api_key" placeholder="sk-...">
          </div>
          <div class="form-group">
            <label>Model Name</label>
            <input type="text" id="vision_model_name" placeholder="gpt-4o">
          </div>
          <div class="row">
            <div class="form-group">
              <label>Max Tokens</label>
              <input type="number" id="vision_max_tokens" min="1" max="256000">
            </div>
            <div class="form-group">
              <label>Context Length (tokens)</label>
              <input type="number" id="vision_context_length" min="0" max="100000000">
            </div>
            <div class="form-group">
              <label>Timeout (Sekunden)</label>
              <input type="number" id="vision_timeout_seconds" min="10" max="3600">
            </div>
          </div>
          <div class="toggle-row">
            <span>max_completion_tokens (statt max_tokens)</span>
            <label class="toggle"><input type="checkbox" id="vision_use_max_completion_tokens"><span class="slider"></span></label>
          </div>
          <div class="toggle-row">
            <span>Vision (image_url Support)</span>
            <label class="toggle"><input type="checkbox" id="vision_is_vision"><span class="slider"></span></label>
          </div>
          <div class="row">
            <div class="form-group">
              <label>Temperatur-Override</label>
              <div class="toggle-row" style="margin:0;padding:0;border:0">
                <span>Aktiv (patcht temperature fuer dieses Modell)</span>
                <label class="toggle"><input type="checkbox" id="vision_temperature_override_enabled"><span class="slider"></span></label>
              </div>
              <div class="hint">Aus = Client-Einstellung (z.B. Copilot) bleibt unveraendert. An = temperature wird auf den Wert rechts gepatcht.</div>
            </div>
            <div class="form-group">
              <label>Temperatur-Wert</label>
              <input type="number" id="vision_temperature_override" min="0" max="2" step="0.05" placeholder="0.7">
              <div class="hint">Nur wirksam, wenn der Override aktiviert ist.</div>
            </div>
          </div>
          <button class="btn btn-small" onclick="testCategory('vision',1)" style="margin-top:8px">Test Slot 1</button>
          <div class="status-line" id="vision_test_status"></div>
        </div>

        <!-- ── Slot 2: Fallback ── -->
        <hr style="border-color:#30363d;margin:16px 0">
        <div class="model-slot">
          <h4 style="margin:0 0 8px;color:#f0883e;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.5px">Fallback 2</h4>
          <div class="form-group">
            <label>Label</label>
            <input type="text" id="vision_label_2" placeholder="z.B. Gemini Flash Vision">
          </div>
          <div class="form-group">
            <label>API URL</label>
            <input type="url" id="vision_api_url_2" placeholder="https://api.openai.com/v1/chat/completions">
          </div>
          <div class="form-group">
            <label>API Key</label>
            <input type="password" id="vision_api_key_2" placeholder="sk-...">
          </div>
          <div class="form-group">
            <label>Model Name</label>
            <input type="text" id="vision_model_name_2" placeholder="gpt-4o">
          </div>
          <div class="row">
            <div class="form-group">
              <label>Max Tokens</label>
              <input type="number" id="vision_max_tokens_2" min="1" max="256000">
            </div>
            <div class="form-group">
              <label>Context Length (tokens)</label>
              <input type="number" id="vision_context_length_2" min="0" max="100000000">
            </div>
            <div class="form-group">
              <label>Timeout (Sekunden)</label>
              <input type="number" id="vision_timeout_seconds_2" min="10" max="3600">
            </div>
          </div>
          <div class="toggle-row">
            <span>max_completion_tokens (statt max_tokens)</span>
            <label class="toggle"><input type="checkbox" id="vision_use_max_completion_tokens_2"><span class="slider"></span></label>
          </div>
          <div class="toggle-row">
            <span>Vision (image_url Support)</span>
            <label class="toggle"><input type="checkbox" id="vision_is_vision_2"><span class="slider"></span></label>
          </div>
          <div class="row">
            <div class="form-group">
              <label>Temperatur-Override</label>
              <div class="toggle-row" style="margin:0;padding:0;border:0">
                <span>Aktiv (patcht temperature fuer dieses Modell)</span>
                <label class="toggle"><input type="checkbox" id="vision_temperature_override_enabled_2"><span class="slider"></span></label>
              </div>
              <div class="hint">Aus = Client-Einstellung (z.B. Copilot) bleibt unveraendert. An = temperature wird auf den Wert rechts gepatcht.</div>
            </div>
            <div class="form-group">
              <label>Temperatur-Wert</label>
              <input type="number" id="vision_temperature_override_2" min="0" max="2" step="0.05" placeholder="0.7">
              <div class="hint">Nur wirksam, wenn der Override aktiviert ist.</div>
            </div>
          </div>
          <button class="btn btn-small" onclick="testCategory('vision',2)" style="margin-top:8px">Test Slot 2</button>
          <div class="status-line" id="vision_test_status_2"></div>
        </div>

        <!-- ── Slot 3: Fallback ── -->
        <hr style="border-color:#30363d;margin:16px 0">
        <div class="model-slot">
          <h4 style="margin:0 0 8px;color:#f0883e;font-size:0.85rem;text-transform:uppercase;letter-spacing:0.5px">Fallback 3</h4>
          <div class="form-group">
            <label>Label</label>
            <input type="text" id="vision_label_3" placeholder="z.B. Claude Vision">
          </div>
          <div class="form-group">
            <label>API URL</label>
            <input type="url" id="vision_api_url_3" placeholder="https://api.openai.com/v1/chat/completions">
          </div>
          <div class="form-group">
            <label>API Key</label>
            <input type="password" id="vision_api_key_3" placeholder="sk-...">
          </div>
          <div class="form-group">
            <label>Model Name</label>
            <input type="text" id="vision_model_name_3" placeholder="gpt-4o">
          </div>
          <div class="row">
            <div class="form-group">
              <label>Max Tokens</label>
              <input type="number" id="vision_max_tokens_3" min="1" max="256000">
            </div>
            <div class="form-group">
              <label>Context Length (tokens)</label>
              <input type="number" id="vision_context_length_3" min="0" max="100000000">
            </div>
            <div class="form-group">
              <label>Timeout (Sekunden)</label>
              <input type="number" id="vision_timeout_seconds_3" min="10" max="3600">
            </div>
          </div>
          <div class="toggle-row">
            <span>max_completion_tokens (statt max_tokens)</span>
            <label class="toggle"><input type="checkbox" id="vision_use_max_completion_tokens_3"><span class="slider"></span></label>
          </div>
          <div class="toggle-row">
            <span>Vision (image_url Support)</span>
            <label class="toggle"><input type="checkbox" id="vision_is_vision_3"><span class="slider"></span></label>
          </div>
          <div class="row">
            <div class="form-group">
              <label>Temperatur-Override</label>
              <div class="toggle-row" style="margin:0;padding:0;border:0">
                <span>Aktiv (patcht temperature fuer dieses Modell)</span>
                <label class="toggle"><input type="checkbox" id="vision_temperature_override_enabled_3"><span class="slider"></span></label>
              </div>
              <div class="hint">Aus = Client-Einstellung (z.B. Copilot) bleibt unveraendert. An = temperature wird auf den Wert rechts gepatcht.</div>
            </div>
            <div class="form-group">
              <label>Temperatur-Wert</label>
              <input type="number" id="vision_temperature_override_3" min="0" max="2" step="0.05" placeholder="0.7">
              <div class="hint">Nur wirksam, wenn der Override aktiviert ist.</div>
            </div>
          </div>
          <button class="btn btn-small" onclick="testCategory('vision',3)" style="margin-top:8px">Test Slot 3</button>
          <div class="status-line" id="vision_test_status_3"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ====== SEKTION: HINDSIGHT ====== -->
  <section id="section-hindsight">
    <div class="card">
      <h3>Hindsight Memory</h3>
      <div class="toggle-row">
        <span>Hindsight aktiviert</span>
        <label class="toggle"><input type="checkbox" id="hindsight_enabled"><span class="slider"></span></label>
      </div>
      <div class="form-group">
        <label>Qdrant URL</label>
        <input type="text" id="qdrant_url" placeholder="http://localhost:6333">
        <div class="hint">Leer lassen fuer JSONL-Fallback</div>
      </div>
      <div class="form-group">
        <label>Qdrant API Key</label>
        <input type="password" id="qdrant_api_key" placeholder="(optional)">
      </div>
      <div class="toggle-row">
        <span>Qdrant verwenden</span>
        <label class="toggle"><input type="checkbox" id="use_qdrant"><span class="slider"></span></label>
      </div>
      <div class="form-group">
        <label>Collection Name</label>
        <input type="text" id="hindsight_collection" placeholder="hindsight_memory">
      </div>
      <div class="row">
        <div class="form-group">
          <label>Embedding Dimension</label>
          <input type="number" id="embedding_dim" min="64" max="4096">
        </div>
        <div class="form-group">
          <label>Max Memory Tokens</label>
          <input type="number" id="max_memory_tokens" min="100" max="32000">
        </div>
      </div>
      <div class="row">
        <div class="form-group">
          <label>Min Similarity</label>
          <input type="number" id="min_similarity" min="0" max="1" step="0.01">
        </div>
        <div class="form-group">
          <label>Retain Delay (s)</label>
          <input type="number" id="retain_delay_seconds" min="0" max="60" step="0.1">
        </div>
      </div>
      <div class="form-group">
        <label>Speicherverzeichnis</label>
        <input type="text" id="hindsight_dir" placeholder="./.hindsight_memory">
      </div>
    </div>
  </section>

  <!-- ====== SEKTION: PROXY ====== -->
  <section id="section-proxy">
    <div class="card">
      <h3>Proxy-Einstellungen</h3>
      <div class="form-group">
        <label>Port</label>
        <input type="number" id="proxy_port" min="1" max="65535">
      </div>
      <div class="toggle-row">
        <span>Auth aktiviert</span>
        <label class="toggle"><input type="checkbox" id="proxy_auth_enabled"><span class="slider"></span></label>
      </div>
      <div class="hint">Der Proxy-Key wird nicht mehr separat gepflegt: Authentifizierung laeuft ueber die persoenlichen Benutzer-Tokens (Benutzer-Verwaltung) bzw. den Admin-Token (<code>ADMIN_TOKEN</code>).</div>
    </div>
    <div class="card">
      <h3>🔍 Debug-Logging</h3>
      <div class="toggle-row">
        <span>Debug-Logs schreiben (proxy.log, Payload-Dumps, I/O-Traces)</span>
        <label class="toggle"><input type="checkbox" id="debug_logging" checked><span class="slider"></span></label>
      </div>
      <div class="hint">An = voller Detail-Log: der komplette SSE-Stream wird pro Chunk geloggt, zusätzlich Payload-Dumps in data/debug/, I/O-Traces in data/io_traces/ und der Debug-Ring. Aus = diese Detail-/Stream-Ausgaben werden unterdrückt — das Standard-Log (Requests, Modell-Calls, Fehler, Startup) läuft unverändert weiter und bleibt im Log-Window sichtbar. Env-Var: DEBUG_LOGGING.</div>
    </div>
    <div class="card">
      <h3>Token-Schutz</h3>
      <div class="form-group">
        <label>Tool-Result-Cap (Zeichen, 0=aus)</label>
        <input type="number" id="tool_result_cap" min="0" max="1000000">
        <div class="hint">Kappt grosse grep/read-Ergebnisse auf dieses Limit. 0 = deaktiviert.</div>
      </div>
      <div class="form-group">
        <label>Reasoning-Cap (Zeichen, 0=aus)</label>
        <input type="number" id="reasoning_cap_chars" min="0" max="1000000">
        <div class="hint">Grober Backstop gegen Endlos-Denken: begrenzt reasoning_content pro Turn. 0 = deaktiviert. Der Text-Loop-Guard erkennt Wiederholungen praeziser und frueher.</div>
      </div>
      <div class="form-group">
        <label>Reasoning-Cap-Modus</label>
        <select id="reasoning_cap_mode">
          <option value="note">note — Reasoning kappen, Stream weiterlaufen lassen</option>
          <option value="restart">restart — Stream abbrechen, Folgeturn ohne Thinking</option>
        </select>
        <div class="hint">restart beendet Denk-Loops wirklich, liefert aber trotzdem eine Antwort.</div>
      </div>

      <h4 style="margin-top:24px;border-top:1px solid var(--border);padding-top:12px">🔁 Text-Loop-Guard</h4>
      <div class="hint">Erkennt wiederholte Saetze/Absaetze/N-Gramme im laufenden Stream (Thinking UND Antwort), bricht den Backend-Stream intern ab und startet einen Folgeturn mit Anti-Loop-Hinweis — fuer den Client unsichtbar.</div>
      <div class="form-group">
        <span>Loop-Guard aktiv</span>
        <label class="toggle"><input type="checkbox" id="loop_guard_enabled" checked><span class="slider"></span></label>
      </div>
      <div class="form-group">
        <label>Modus</label>
        <select id="loop_guard_mode">
          <option value="restart">restart — intern abbrechen + Folgeturn (empfohlen)</option>
          <option value="note">note — nur loggen (zum Messen der False-Positive-Rate)</option>
        </select>
      </div>
      <div class="form-group">
        <label>Max. Restarts pro Request</label>
        <input type="number" id="loop_guard_max_restarts" min="0" max="5">
      </div>
      <div class="form-group">
        <label>Mindestlaenge Text (Zeichen)</label>
        <input type="number" id="loop_guard_min_chars" min="0" max="10000">
        <div class="hint">Erst ab dieser Textmenge wird ueberhaupt geprueft.</div>
      </div>
      <div class="form-group">
        <label>Satz-Wiederholungen (Anzahl)</label>
        <input type="number" id="loop_guard_repeats" min="2" max="20">
        <div class="hint">Ab so vielen identischen Saetzen gilt es als Loop.</div>
      </div>
      <div class="form-group">
        <label>Satz-Mindestlaenge (Zeichen)</label>
        <input type="number" id="loop_guard_sentence_min" min="10" max="500">
        <div class="hint">Kuerzere Fragmente (Tabellen/Bullets) werden ignoriert.</div>
      </div>
      <div class="form-group">
        <label>Fenster (Saetze)</label>
        <input type="number" id="loop_guard_window" min="4" max="500">
        <div class="hint">Beobachtungsfenster fuer Wiederholungen.</div>
      </div>
      <div class="form-group">
        <label>Absatz-Mindestlaenge (Zeichen)</label>
        <input type="number" id="loop_guard_paragraph_min" min="20" max="5000">
      </div>
      <div class="form-group">
        <label>Absatz-Wiederholungen (Anzahl)</label>
        <input type="number" id="loop_guard_paragraph_repeats" min="2" max="10">
        <div class="hint">Wiederholte Absaetze sind ein starkes Loop-Signal.</div>
      </div>
      <div class="form-group">
        <label>N-Gramm-Laenge (Zeichen)</label>
        <input type="number" id="loop_guard_ngram_chars" min="16" max="1000">
        <div class="hint">Fenster fuer periodische Wiederholung ohne Satzgrenzen.</div>
      </div>
      <div class="form-group">
        <label>N-Gramm-Wiederholungen (Anzahl)</label>
        <input type="number" id="loop_guard_ngram_repeats" min="2" max="20">
      </div>
      <div class="form-group">
        <label>Anti-Loop-Hinweis (optional)</label>
        <textarea id="loop_guard_hint" rows="3" placeholder="Leer = Standardtext. Platzhalter {kind} und {count}."></textarea>
      </div>
      <h4 style="margin-top:24px;border-top:1px solid var(--border);padding-top:12px">🈶 Fremdzeichen-Guard</h4>
      <div class="hint">Erkennt chinesische/japanische/koreanische Schriftzeichen im laufenden Antwort-Stream. Bei einem Ausrutscher bricht der Proxy den Backend-Stream intern ab und haengt einen Sprach-Hinweis an die Konversation (Folgeturn) — fuer den Client unsichtbar. Einzelne zitierte Fremdtoerter loesen nichts aus.</div>
      <div class="form-group">
        <span>Fremdzeichen-Guard aktiv</span>
        <label class="toggle"><input type="checkbox" id="foreign_char_guard_enabled" checked><span class="slider"></span></label>
      </div>
      <div class="form-group">
        <label>Mindestanzahl fremde Zeichen</label>
        <input type="number" id="foreign_char_guard_min" min="1" max="200">
        <div class="hint">Erst ab dieser Anzahl fremder Zeichen im Text wird geprueft.</div>
      </div>
      <div class="form-group">
        <label>Anteil fremder Zeichen (0–1)</label>
        <input type="number" id="foreign_char_guard_ratio" min="0.1" max="1" step="0.05">
        <div class="hint">0.6 = 60 % des Textes muessen fremde Zeichen sein, damit der Guard greift.</div>
      </div>
      <div class="form-group">
        <label>Prueffenster (Zeichen)</label>
        <input type="number" id="foreign_char_guard_window" min="20" max="5000">
        <div class="hint">Textmenge im Stream-Puffer, ab der ueberhaupt geprueft wird.</div>
      </div>
      <div class="form-group">
        <label>Max. Folgeturns pro Request</label>
        <input type="number" id="foreign_char_guard_max_retries" min="0" max="5">
      </div>
      <div class="form-group">
        <label>Fremdwort-Bereinigung (Mindestlaenge, 0=aus)</label>
        <input type="number" id="foreign_char_guard_word_min" min="0" max="20">
        <div class="hint">Entfernt kurze CJK-Ausrutscher mitten im Wort, z. B. „叙事information" → „information". 0 = aus.</div>
      </div>
      <div class="form-group">
        <span>Latin Guard (auch freistehende Fremdzeichen entfernen)</span>
        <label class="toggle"><input type="checkbox" id="foreign_char_guard_standalone" checked><span class="slider"></span></label>
        <div class="hint">Auch von Leerzeichen umgebene CJK-Laeufe entfernen (z. B. „das Wort 中国 bedeutet" → „das Wort bedeutet"). Aus = nur an lateinischen Text geklebte Ausrutscher entfernen.</div>
      </div>
      <div class="form-group">
        <label>Sprach-Hinweis (optional)</label>
        <textarea id="foreign_char_guard_note" rows="3" placeholder="Leer = Standardtext. Platzhalter {snippet} = erkannte Fremdzeichen."></textarea>
      </div>
      <div class="form-group">
        <label>Read-Loop-Schwelle (0=aus)</label>
        <input type="number" id="read_loop_threshold" min="0" max="100">
        <div class="hint">Erkennt wiederholtes Lesen derselben Datei/Zeilen. Bei &gt;N Wiederholungen wird eine Intervention injiziert. 0 = deaktiviert.</div>
      </div>
      <div class="form-group">
        <label>Read-Loop-Interventionstext (optional)</label>
        <textarea id="read_loop_intervention" rows="3" placeholder="Leer = Standardtext verwenden. {count} wird durch Anzahl ersetzt."></textarea>
        <div class="hint">Eigener Interventionstext. Platzhalter {count} = Anzahl der Wiederholungen.</div>
      </div>
      <div class="form-group">
        <label>Search-Loop-Schwelle No-Match (0=aus)</label>
        <input type="number" id="search_loop_threshold" min="0" max="100">
        <div class="hint">Erkennt wiederholte erfolglose Suchen (No matches found). Bei &gt;N Wiederholungen wird eine Intervention injiziert. 0 = deaktiviert.</div>
      </div>
      <div class="form-group">
        <label>Search-Loop-Interventionstext (optional)</label>
        <textarea id="search_loop_intervention" rows="3" placeholder="Leer = Standardtext verwenden. {query} und {count} werden ersetzt."></textarea>
        <div class="hint">Eigener Interventionstext. Platzhalter {query} = Suchbegriff, {count} = Anzahl der Wiederholungen.</div>
      </div>
      <div class="form-group">
        <label>Search-Repeat-Schwelle auch mit Treffern (0=aus)</label>
        <input type="number" id="search_repeat_threshold" min="0" max="100">
        <div class="hint">Erkennt wiederholte identische Suchen AUCH wenn Treffer kommen (z.B. currentWeekShifts 10x). 0 = deaktiviert.</div>
      </div>
      <div class="form-group">
        <label>Search-Repeat-Interventionstext (optional)</label>
        <textarea id="search_repeat_intervention" rows="3" placeholder="Leer = Standardtext. {query}/{count}"></textarea>
      </div>
      <div class="form-group">
        <label>Response-Loop-Enforcement (0=aus)</label>
        <input type="number" id="response_loop_threshold" min="0" max="100">
        <div class="hint">Blockiert Tool-Calls in der Modell-Antwort, die denselben Read/Search-Loop fortsetzen. Default 3.</div>
      </div>
      <div class="form-group">
        <label>Generic-Tool-Loop-Schwelle (0=aus)</label>
        <input type="number" id="generic_tool_loop_threshold" min="0" max="100">
        <div class="hint">Erkennt wiederholte identische Aufrufe beliebiger Tools (z.B. manage_todo_list, create_file) mit denselben Argumenten. Default 3. 0 = deaktiviert.</div>
      </div>
      <div class="form-group">
        <label>Generic-Tool-Loop-Interventionstext (optional)</label>
        <textarea id="generic_tool_loop_intervention" rows="3" placeholder="Leer = Standardtext. {tool}/{count}"></textarea>
        <div class="hint">Eigener Interventionstext. Platzhalter {tool} = Tool-Name, {count} = Anzahl Wiederholungen.</div>
      </div>

      <h4 style="margin-top:24px;border-top:1px solid var(--border);padding-top:12px">🧠 Local-Model Sampling (Laguna-S-2.1)</h4>
      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px">
        <div class="form-group">
          <label>Temperature</label>
          <input type="number" id="local_temperature" step="0.05" min="0" max="2">
        </div>
        <div class="form-group">
          <label>Top-P</label>
          <input type="number" id="local_top_p" step="0.01" min="0" max="1">
        </div>
        <div class="form-group">
          <label>Top-K</label>
          <input type="number" id="local_top_k" min="0" max="200">
        </div>
        <div class="form-group">
          <label>Min-P</label>
          <input type="number" id="local_min_p" step="0.01" min="0" max="1">
        </div>
        <div class="form-group">
          <label>DRY Multiplier</label>
          <input type="number" id="local_dry_multiplier" step="0.1" min="0" max="5">
          <div class="hint">0 = DRY deaktiviert</div>
        </div>
        <div class="form-group">
          <label>DRY Base</label>
          <input type="number" id="local_dry_base" step="0.05" min="1" max="3">
        </div>
        <div class="form-group">
          <label>DRY Allowed Length</label>
          <input type="number" id="local_dry_allowed_length" min="0" max="20">
        </div>
        <div class="form-group">
          <label>DRY Penalty Last N</label>
          <input type="number" id="local_dry_penalty_last_n" min="-1" max="1000">
          <div class="hint">-1 = gesamter Kontext</div>
        </div>
        <div class="form-group">
          <label>DRY Sequence Breaker</label>
          <input type="text" id="local_dry_sequence_breaker">
          <div class="hint">Kommagetrennte Zeichen</div>
        </div>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">
        <div class="form-group">
          <label><input type="checkbox" id="local_enable_thinking" checked> Enable Thinking</label>
          <div class="hint">Reasoning in &lt;think&gt;-Tags aktivieren</div>
        </div>
        <div class="form-group">
          <label><input type="checkbox" id="local_preserve_thinking" checked> Preserve Thinking</label>
          <div class="hint">Vorherige &lt;think&gt;-Blöcke in Historie behalten</div>
        </div>
      </div>
      <div class="form-group">
        <label>Thinking Mode (überschreibt reasoning_effort aus dem VSCode-Request)</label>
        <select id="local_thinking_mode">
          <option value="passthrough">passthrough — Reasoning-Werte des Requests behalten</option>
          <option value="none">none — kein Reasoning</option>
          <option value="minimal">minimal</option>
          <option value="low">low</option>
          <option value="medium">medium</option>
          <option value="high">high</option>
          <option value="xhigh">xhigh</option>
          <option value="max">max</option>
        </select>
        <div class="hint">Wird in den ausgehenden Request als reasoning_effort gepatcht (none = Feld entfernt, passthrough = Request unverändert)</div>
      </div>
      <div class="form-group">
        <label>Anti-Loop-System-Prompt (optional)</label>
        <textarea id="local_anti_loop_system_prompt" rows="4" placeholder="Leer = Standard-Anti-Loop-Prompt"></textarea>
        <div class="hint">Zusätzlicher System-Prompt der dem lokalen Modell Anti-Loop-Regeln vorgibt.</div>
      </div>
    </div>
  </section>

  <!-- ====== SEKTION: TOOLS ====== -->
  <section id="section-tools">
    <div class="card" style="padding:16px;max-width:820px">
      <h3>Serverseitige Chat-Tools</h3>
      <p class="hint" style="margin-top:-4px;margin-bottom:14px">Das Chat-Modell darf diese Werkzeuge direkt auf dem Host ausf&uuml;hren (Agenten-Loop mit Live-Fortschritt im Chatfenster). Deaktiviert werden sie hier &uuml;bersprungen.</p>
      <div style="display:flex;flex-direction:column;gap:10px;margin-bottom:16px">
        <label style="font-size:0.85rem;display:flex;align-items:center;gap:8px"><input type="checkbox" id="tool_web_search" style="accent-color:var(--accent)"> <b>web_search</b> — Websuche (Bing/DuckDuckGo) mit Quellen-Zitation</label>
        <label style="font-size:0.85rem;display:flex;align-items:center;gap:8px"><input type="checkbox" id="tool_opencode_run" style="accent-color:var(--accent)"> <b>run_opencode</b> — eigenst&auml;ndiger OpenCode-Agent f&uuml;r Programmieraufgaben (Dateien, Tests, Repos)</label>
        <label style="font-size:0.85rem;display:flex;align-items:center;gap:8px"><input type="checkbox" id="tool_open_code_continue" style="accent-color:var(--accent)"> <b>open_code_continue</b> — Fortsetzung einer bestehenden OpenCode-Sitzung dieses Chats (Kontext bleibt erhalten)</label>
        <label style="font-size:0.85rem;display:flex;align-items:center;gap:8px"><input type="checkbox" id="tool_shell_exec" style="accent-color:var(--accent)"> <b>shell_exec</b> — einzelne Shell-Befehle lokal (destruktive Befehle werden blockiert)</label>
        <label style="font-size:0.85rem;display:flex;align-items:center;gap:8px"><input type="checkbox" id="tool_net_ping" style="accent-color:var(--accent)"> <b>net_ping</b> — ICMP-Erreichbarkeitspr&uuml;fung von Netzwerkger&auml;ten</label>
        <label style="font-size:0.85rem;display:flex;align-items:center;gap:8px"><input type="checkbox" id="tool_net_ports" style="accent-color:var(--accent)"> <b>net_ports</b> — TCP-Portcheck auf LAN-Ger&auml;ten (read-only)</label>
      </div>
      <div class="form-group" style="max-width:520px">
        <label for="opencode_binary">OpenCode-Binary-Pfad</label>
        <input type="text" id="opencode_binary" placeholder="~/.opencode/bin/opencode">
        <div class="hint">Pfad zur opencode-CLI. Wird f&uuml;r run_opencode und open_code_continue verwendet.</div>
      </div>
      <div class="form-group" style="max-width:520px">
        <label for="opencode_default_working_dir">Standard-Arbeitsverzeichnis (optional)</label>
        <input type="text" id="opencode_default_working_dir" placeholder="/home/user/projekte — leer = Home des Proxy-Prozesses">
        <div class="hint">Wird verwendet, wenn das Modell kein working_dir angibt.</div>
      </div>
      <div style="display:flex;gap:14px;flex-wrap:wrap">
        <div class="form-group" style="max-width:240px">
          <label for="opencode_timeout_seconds">OpenCode-Timeout (s)</label>
          <input type="number" id="opencode_timeout_seconds" min="30" max="7200">
        </div>
        <div class="form-group" style="max-width:240px">
          <label for="shell_timeout_seconds">Shell-Timeout (s)</label>
          <input type="number" id="shell_timeout_seconds" min="10" max="3600">
        </div>
      </div>
    </div>
  </section>

  <!-- ====== SEKTION: LOGS ====== -->
  <!-- ====== SEKTION: KONTO ====== -->
  <section id="section-account">
    <div class="card">
      <h3>Mein Konto</h3>
      <div class="form-group">
        <label>Angemeldet als</label>
        <div id="accountName" style="font-size:0.95rem">—</div>
      </div>
      <div class="form-group" style="margin-top:16px">
        <label>Mein Bearer-Token</label>
        <div class="hint" style="font-size:0.75rem;color:var(--text2);margin-bottom:8px">
          Erneut der persoenliche Token erneuern. Der bisherige Token wird
          sofort ungueltig — alle Clients muessen dann den neuen Token verwenden.
        </div>
        <button class="btn btn-primary" onclick="rotateOwnToken()">🔄 Meinen Token erneuern</button>
      </div>
    </div>
  </section>

  <!-- ====== SEKTION: BENUTZER (nur Admin) ====== -->
  <section id="section-users">
    <div class="card">
      <h3>Benutzer verwalten</h3>
      <div class="form-group" style="display:flex;gap:8px;align-items:flex-end;flex-wrap:wrap">
        <div style="flex:1;min-width:180px">
          <label for="newUserName">Neuer Benutzername</label>
          <input type="text" id="newUserName" placeholder="z.B. alice" autocomplete="off">
        </div>
        <button class="btn btn-primary" onclick="createUser()">+ Benutzer anlegen</button>
      </div>
      <div class="hint" style="font-size:0.75rem;color:var(--text2);margin-bottom:14px">
        Beim Anlegen wird automatisch ein persoenlicher Bearer-Token erzeugt.
        Token einmalig anzeigen und sicher weitergeben — er wird nur bei der
        Anlage und beim Erneuern angezeigt.
      </div>
      <table style="width:100%;border-collapse:collapse;font-size:0.85rem">
        <thead>
          <tr style="text-align:left;color:var(--text2);border-bottom:1px solid var(--border)">
            <th style="padding:8px 6px">ID</th>
            <th style="padding:8px 6px">Benutzername</th>
            <th style="padding:8px 6px">Rolle</th>
            <th style="padding:8px 6px">Eigene Einstellungen</th>
            <th style="padding:8px 6px;text-align:right">Aktionen</th>
          </tr>
        </thead>
        <tbody id="usersTableBody">
          <tr><td colspan="5" style="padding:12px;color:var(--text2)">Lade Benutzer...</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- ====== SEKTION: LOGS ====== -->
  <section id="section-logs">
    <div class="card" style="padding:12px">
      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:12px">
        <h3 style="margin:0">Proxy-Logs <span style="font-size:0.75rem;color:var(--text2);font-weight:400" id="logFileLabel"></span></h3>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <input type="text" id="logSearch" placeholder="Filter..." style="width:180px;padding:5px 10px;font-size:0.8rem" oninput="refreshLogs()">
          <select id="logLines" style="width:90px;padding:5px 8px;font-size:0.8rem" onchange="refreshLogs()">
            <option value="100">100</option>
            <option value="200" selected>200</option>
            <option value="500">500</option>
            <option value="1000">1000</option>
            <option value="5000">5000</option>
          </select>
          <button class="btn-small" id="logPauseBtn" onclick="toggleLogPause()" title="Auto-Refresh pausieren">⏸</button>
          <button class="btn-small" onclick="refreshLogs()" title="Manuell aktualisieren">🔄</button>
          <button class="btn-small" onclick="copyLogs()" title="In Zwischenablage kopieren">📋</button>
          <span style="font-size:0.75rem;color:var(--text2)" id="logStatus"></span>
        </div>
      </div>
      <pre id="logViewer" style="
        background:var(--bg);border:1px solid var(--border);border-radius:6px;
        padding:10px 14px;margin:0;overflow:auto;max-height:70vh;
        font-family:'Cascadia Code','Fira Code','JetBrains Mono','Consolas',monospace;
        font-size:0.78rem;line-height:1.55;white-space:pre-wrap;word-break:break-all;
        color:var(--text2);
      ">Lade Logs...</pre>
    </div>
  </section>


  <!-- ====== SEKTION: CHAT ====== -->
  <section id="section-chat">
    <div class="chat-layout">
      <div class="chat-sidebar">
        <div class="chat-sidebar-header">
          <button class="btn btn-primary" onclick="chatNew()">+ Neuer Chat</button>
        </div>
        <div class="chat-session-list" id="chatSessionList">
          <div class="chat-empty">Noch keine Chats.</div>
        </div>
      </div>
      <div class="chat-main">
        <div class="chat-toolbar">
          <input type="text" class="chat-title-input" id="chatTitle" placeholder="Titel…" onblur="chatRename()" />
          <span class="spacer"></span>
          <select id="chatModelSelect" title="Modell-Kategorie"></select>
          <div class="tool-toggles" id="chatToolChips" title="Serverseitige Tools des Chats — Klick schaltet an/aus"></div>
          <span class="vision-badge" id="chatVisionBadge" style="display:none">Bildanalyse an</span>
        </div>
        <div class="chat-log" id="chatLog">
          <div class="chat-welcome">Noch keine Nachricht.<br/>Tippe links auf <b>Neuer Chat</b> und leg los.</div>
        </div>
        <div class="chat-attachments" id="chatAttachments"></div>
        <div class="chat-status" id="chatStatus"></div>
        <div class="chat-input-row">
          <button class="icon-btn" id="chatFileBtn" onclick="document.getElementById('chatFileInput').click()" title="Datei anhängen (Text / Bild)">+</button>
          <input type="file" id="chatFileInput" multiple style="display:none" onchange="chatFilesPicked(this)" />
          <textarea id="chatInput" placeholder="Nachricht…  (Shift+Enter = Zeilenumbruch, Enter = senden)" rows="1"
                    oninput="chatAutoGrow(this)" onkeydown="chatKeydown(event)"></textarea>
          <button class="icon-btn send-btn" id="chatSendBtn" onclick="chatSend()" title="Senden">&#10148;</button>
          <button class="icon-btn" id="chatStopBtn" onclick="chatAbort()" title="Stop" style="display:none">&#9632;</button>
        </div>
      </div>
    </div>
  </section>

  <div class="actions">
    <button class="btn btn-primary" onclick="saveConfig()">Konfiguration speichern</button>
    <button class="btn btn-danger" onclick="restartProxy()">Proxy neustarten</button>
  </div>
</main>

<div class="toast" id="toast"></div>

<script>
// ============ NAVIGATION ============
document.querySelectorAll('nav button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const section = btn.dataset.section;
    document.querySelectorAll('main > section').forEach(s => s.classList.remove('active'));
    document.getElementById('section-' + section).classList.add('active');
  });
});

// ============ BENUTZER-VERWALTUNG ============
async function logout() {
  if (!confirm('Wirklich abmelden?')) return;
  try {
    await fetch('/webui/api/logout', {method: 'POST'});
  } catch (e) { /* Cookie wird trotzdem geloescht */ }
  document.cookie = 'webui_token=; path=/webui; max-age=0; SameSite=Lax';
  window.location.href = '/webui/login';
}

async function checkAdminAndInitUsers() {
  try {
    const r = await fetch('/webui/api/me');
    if (!r.ok) return;
    const me = await r.json();
    const nav = document.getElementById('navUsers');
    if (nav) nav.style.display = me.is_admin ? '' : 'none';
    const nameEl = document.getElementById('accountName');
    if (nameEl) nameEl.textContent = (me.username || '—') + (me.is_admin ? ' (admin)' : '');
    if (me.is_admin) loadUsers();
    else applyLocalReadonly();
  } catch (e) { /* nicht kritisch */ }
}

// local-Modelle sind admin-verwaltet: fuer Benutzer nur lesbar.
function applyLocalReadonly() {
  const card = document.getElementById('modelCard_local');
  if (!card) return;
  card.querySelectorAll('input, select').forEach(function(el) {
    el.disabled = true;
    el.readOnly = true;
  });
  card.querySelectorAll('button').forEach(function(b) { b.style.display = 'none'; });
  if (!document.getElementById('localReadonlyHint')) {
    const hint = document.createElement('div');
    hint.id = 'localReadonlyHint';
    hint.className = 'hint';
    hint.style.marginTop = '8px';
    hint.textContent = 'Das lokale Modell wird vom Admin verwaltet. Leere Kategorien (coworker/light/strong/vision) greifen automatisch auf das lokale Modell zurück.';
    card.appendChild(hint);
  }
}

async function rotateOwnToken() {
  if (!confirm('Meinen Bearer-Token wirklich erneuern? Der bisherige Token wird sofort ungueltig.')) return;
  try {
    const r = await fetch('/webui/api/me/rotate', {method: 'POST'});
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      showToast('Erneuern fehlgeschlagen: ' + (err.detail || r.status), 'error');
      return;
    }
    const data = await r.json();
    showTokenDialog('Neuer Token — jetzt sicher aufbewahren', data.token);
  } catch (e) {
    showToast('Netzwerkfehler: ' + e.message, 'error');
  }
}

async function loadUsers() {
  const body = document.getElementById('usersTableBody');
  if (!body) return;
  try {
    const r = await fetch('/webui/api/users');
    if (!r.ok) {
      body.innerHTML = '<tr><td colspan="5" style="padding:12px;color:#f85149">Kein Zugriff (' + r.status + ')</td></tr>';
      return;
    }
    const data = await r.json();
    if (!data.users || !data.users.length) {
      body.innerHTML = '<tr><td colspan="5" style="padding:12px;color:var(--text2)">Keine Benutzer vorhanden.</td></tr>';
      return;
    }
    body.innerHTML = data.users.map(u => `
      <tr style="border-bottom:1px solid var(--border)">
        <td style="padding:8px 6px;color:var(--text2)">${u.id}</td>
        <td style="padding:8px 6px">${escapeHtml(u.username)}</td>
        <td style="padding:8px 6px">${u.is_admin ? '<span class="badge">admin</span>' : 'user'}</td>
        <td style="padding:8px 6px">${u.has_settings ? 'ja' : '—'}</td>
        <td style="padding:8px 6px;text-align:right">
          <button class="btn-small" onclick="rotateUserToken(${u.id}, '${escapeHtml(u.username)}')">Token erneuern</button>
          <button class="btn-small" onclick="deleteUser(${u.id}, '${escapeHtml(u.username)}')" title="Loeschen">🗑</button>
        </td>
      </tr>`).join('');
  } catch (e) {
    body.innerHTML = '<tr><td colspan="5" style="padding:12px;color:#f85149">Fehler: ' + e.message + '</td></tr>';
  }
}

async function createUser() {
  const nameEl = document.getElementById('newUserName');
  const username = (nameEl.value || '').trim();
  if (!username) { showToast('Bitte Benutzernamen eingeben', 'error'); return; }
  try {
    const r = await fetch('/webui/api/users', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({username})
    });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      showToast('Anlegen fehlgeschlagen: ' + (err.detail || r.status), 'error');
      return;
    }
    const data = await r.json();
    nameEl.value = '';
    showTokenDialog('Token für Benutzer "' + data.username + '"', data.token);
    loadUsers();
  } catch (e) {
    showToast('Netzwerkfehler: ' + e.message, 'error');
  }
}

async function rotateUserToken(id, username) {
  if (!confirm('Bearer-Token für "' + username + '" wirklich erneuern? Der alte Token ist danach ungültig.')) return;
  try {
    const r = await fetch('/webui/api/users/' + id + '/rotate', {method: 'POST'});
    if (!r.ok) { showToast('Erneuern fehlgeschlagen (' + r.status + ')', 'error'); return; }
    const data = await r.json();
    showTokenDialog('Neuer Token für "' + username + '"', data.token);
  } catch (e) {
    showToast('Netzwerkfehler: ' + e.message, 'error');
  }
}

async function deleteUser(id, username) {
  if (!confirm('Benutzer "' + username + '" wirklich loeschen?')) return;
  try {
    const r = await fetch('/webui/api/users/' + id, {method: 'DELETE'});
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      showToast('Loeschen fehlgeschlagen: ' + (err.detail || r.status), 'error');
      return;
    }
    showToast('Benutzer geloescht', 'success');
    loadUsers();
  } catch (e) {
    showToast('Netzwerkfehler: ' + e.message, 'error');
  }
}

function showTokenDialog(title, token) {
  const overlay = document.createElement('div');
  overlay.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.6);display:flex;align-items:center;justify-content:center;z-index:9999';
  overlay.innerHTML = `
    <div style="background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:24px;max-width:560px;width:90vw">
      <h3 style="margin:0 0 12px;font-size:1rem">${escapeHtml(title)}</h3>
      <div style="font-size:0.78rem;color:var(--text2);margin-bottom:8px">Jetzt kopieren — dieser Token wird danach nicht mehr angezeigt.</div>
      <input type="text" readonly value="${escapeHtml(token)}" style="width:100%;padding:10px;font-family:monospace;font-size:0.8rem;background:var(--bg);border:1px solid var(--border);border-radius:6px;color:var(--accent)" onclick="this.select()">
      <div style="display:flex;gap:8px;justify-content:flex-end;margin-top:16px">
        <button class="btn-small" onclick="navigator.clipboard.writeText(this.dataset.t).then(()=>showToast('Token kopiert','success'))" data-t="${escapeHtml(token)}">📋 Kopieren</button>
        <button class="btn btn-primary" onclick="this.closest('div[style*=fixed]').remove()">Fertig</button>
      </div>
    </div>`;
  overlay.addEventListener('click', e => { if (e.target === overlay) overlay.remove(); });
  document.body.appendChild(overlay);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

document.addEventListener('DOMContentLoaded', checkAdminAndInitUsers);

// ============ MODEL-TABS ============
document.querySelectorAll('.model-tabs button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.model-tabs button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const model = btn.dataset.model;
    document.querySelectorAll('.model-card').forEach(c => c.classList.remove('active'));
    document.getElementById('modelCard_' + model).classList.add('active');
  });
});

// ============ TOAST ============
function showToast(msg, type) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = 'toast ' + type + ' show';
  setTimeout(() => { t.classList.remove('show'); }, 3000);
}

// ============ IDENTIFIER-LISTE ============
async function loadIdentifiers() {
  const el = document.getElementById('identifierList');
  if (!el) return;
  try {
    const r = await fetch('/healthz');
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const data = await r.json();
    const ids = data.identifiers || {};
    const chips = [];
    for (const cat of ['local','coworker','light','strong','vision']) {
      for (const id of (ids[cat] || [])) chips.push(id);
    }
    el.innerHTML = chips.length
      ? chips.map(c => '<code>' + escapeHtml(c) + '</code>').join('')
      : '<span class="hint">Keine Modelle konfiguriert</span>';
  } catch (e) {
    el.innerHTML = '<span class="hint">Identifier konnten nicht geladen werden: '
      + escapeHtml(e.message) + '</span>';
  }
}

const CHAT_TOOL_LABELS = { web_search: 'Web-Suche', opencode_run: 'OpenCode', open_code_continue: 'OpenCode-Fortsetzung', shell_exec: 'Shell-Befehle', net_ping: 'Ping', net_ports: 'Port-Check' };

function chatRenderToolChips(cfg) {
  const box = document.getElementById('chatToolChips');
  if (!box) return;
  box.innerHTML = '';
  const tools = (cfg && cfg.tools) || {};
  for (const name of Object.keys(tools)) {
    const on = !!(tools[name] && tools[name].enabled !== false);
    const chip = document.createElement('span');
    chip.className = 'tool-chip' + (on ? ' active' : '');
    chip.textContent = (CHAT_TOOL_LABELS[name] || name) + (on ? '' : ' (aus)');
    chip.title = on ? 'Serverseitiges Tool aktiv — Klick deaktiviert.' : 'Deaktiviert — Klick aktiviert.';
    chip.addEventListener('click', () => chatToggleTool(name, cfg));
    box.appendChild(chip);
  }
}

async function chatToggleTool(name, cfg) {
  const tools = (cfg && cfg.tools) || {};
  const cur = tools[name] || {};
  const wasOn = cur.enabled !== false;
  const next = !wasOn;
  tools[name] = Object.assign({}, cur, { enabled: next });
  cfg.tools = tools;
  chatRenderToolChips(cfg);
  try {
    const r = await fetch('/webui/api/config', {
      method: 'PUT',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(cfg),
    });
    if (!r.ok) throw new Error('Speichern fehlgeschlagen');
    showToast(next ? 'Tool aktiviert: ' + (CHAT_TOOL_LABELS[name] || name)
                   : 'Tool deaktiviert: ' + (CHAT_TOOL_LABELS[name] || name), 'success');
  } catch (e) {
    showToast('Tool-Umschaltung fehlgeschlagen: ' + e.message, 'error');
    chatRenderToolChips(cfg);
  }
}

// ============ LOAD CONFIG ============
async function loadConfig() {
  try {
    const r = await fetch('/webui/api/config');
    const cfg = await r.json();

    // Default category
    document.getElementById('defaultCategory').value = cfg.default_category || 'light';

    // Model categories
    const cats = cfg.model_categories || {};
    for (const key of ['local','coworker','light','strong','vision']) {
      const c = cats[key];
      if (Array.isArray(c)) {
        // Array-Struktur (light/strong/vision): 3 Slots
        for (let i = 0; i < 3; i++) {
          const def = c[i] || {};
          const suffix = i === 0 ? '' : '_' + (i+1);
          const urlEl = document.getElementById(key + '_api_url' + suffix);
          if (urlEl) {
            urlEl.value = def.api_url || '';
            document.getElementById(key + '_api_key' + suffix).value = def.api_key || '';
            document.getElementById(key + '_model_name' + suffix).value = def.model_name || '';
            document.getElementById(key + '_max_tokens' + suffix).value = def.max_tokens || 65536;
            const ctxEl = document.getElementById(key + '_context_length' + suffix);
            if (ctxEl) ctxEl.value = def.context_length || 0;
            document.getElementById(key + '_timeout_seconds' + suffix).value = def.timeout_seconds || 180;
            document.getElementById(key + '_use_max_completion_tokens' + suffix).checked = !!def.use_max_completion_tokens;
            document.getElementById(key + '_is_vision' + suffix).checked = !!def.is_vision;
            const toEnEl = document.getElementById(key + '_temperature_override_enabled' + suffix);
            if (toEnEl) toEnEl.checked = !!def.temperature_override_enabled;
            const toValEl = document.getElementById(key + '_temperature_override' + suffix);
            if (toValEl) toValEl.value = def.temperature_override != null ? def.temperature_override : 0.7;
            // Label ist optional
            const labelEl = document.getElementById(key + '_label_' + (i+1));
            if (labelEl) labelEl.value = def.label || '';
          }
        }
      } else if (c) {
        // Single-Def (local) oder legacy
        document.getElementById(key + '_api_url').value = c.api_url || '';
        document.getElementById(key + '_api_key').value = c.api_key || '';
        document.getElementById(key + '_model_name').value = c.model_name || '';
        document.getElementById(key + '_max_tokens').value = c.max_tokens || 65536;
        const ctxElSingle = document.getElementById(key + '_context_length');
        if (ctxElSingle) ctxElSingle.value = c.context_length || 0;
        document.getElementById(key + '_timeout_seconds').value = c.timeout_seconds || 180;
        const rtEl = document.getElementById(key + '_read_timeout_seconds');
        if (rtEl) rtEl.value = c.read_timeout_seconds || c.timeout_seconds || 120;
        const retryEl = document.getElementById(key + '_retry_on_timeout');
        if (retryEl) retryEl.value = c.retry_on_timeout != null ? c.retry_on_timeout : 2;
        const retryDelayEl = document.getElementById(key + '_retry_delay_seconds');
        if (retryDelayEl) retryDelayEl.value = c.retry_delay_seconds || 5;
        document.getElementById(key + '_use_max_completion_tokens').checked = !!c.use_max_completion_tokens;
        document.getElementById(key + '_is_vision').checked = !!c.is_vision;
        const toEnSingle = document.getElementById(key + '_temperature_override_enabled');
        if (toEnSingle) toEnSingle.checked = !!c.temperature_override_enabled;
        const toValSingleEl = document.getElementById(key + '_temperature_override');
        if (toValSingleEl) toValSingleEl.value = c.temperature_override != null ? c.temperature_override : 0.7;
        const labelEl = document.getElementById(key + '_label_1');
        if (labelEl) labelEl.value = c.label || key;
      }
    }

    // Hindsight
    const hs = cfg.hindsight || {};
    document.getElementById('hindsight_enabled').checked = hs.enabled !== false;
    document.getElementById('qdrant_url').value = hs.qdrant_url || '';
    document.getElementById('qdrant_api_key').value = hs.qdrant_api_key || '';
    document.getElementById('use_qdrant').checked = !!hs.use_qdrant;
    document.getElementById('hindsight_collection').value = hs.collection || 'hindsight_memory';
    document.getElementById('embedding_dim').value = hs.embedding_dim || 768;
    document.getElementById('max_memory_tokens').value = hs.max_memory_tokens || 4000;
    document.getElementById('min_similarity').value = hs.min_similarity || 0.18;
    document.getElementById('retain_delay_seconds').value = hs.retain_delay_seconds || 0;
    document.getElementById('hindsight_dir').value = hs.dir || './.hindsight_memory';

    // Proxy
    const px = cfg.proxy || {};
    document.getElementById('proxy_port').value = px.port || 9001;
    document.getElementById('proxy_auth_enabled').checked = px.auth_enabled !== false;

    // Chat-Tools (Agenten-Loop)
    const tl = cfg.tools || {};
    for (const name of ['web_search','opencode_run','open_code_continue','shell_exec','net_ping','net_ports']) {
      const el = document.getElementById('tool_' + name);
      if (el) el.checked = !!(tl[name] && tl[name].enabled !== false);
    }
    const oc = tl.opencode_run || {};
    document.getElementById('opencode_binary').value = oc.binary || '~/.opencode/bin/opencode';
    document.getElementById('opencode_default_working_dir').value = oc.default_working_dir || '';
    document.getElementById('opencode_timeout_seconds').value = oc.timeout_seconds || 900;
    document.getElementById('shell_timeout_seconds').value = (tl.shell_exec || {}).timeout_seconds || 180;
    chatRenderToolChips(cfg);

    // Tokens
    const tk = cfg.tokens || {};
    document.getElementById('tool_result_cap').value = tk.tool_result_cap || 0;
    document.getElementById('debug_logging').checked = tk.debug_logging !== false;
    document.getElementById('read_loop_threshold').value = tk.read_loop_threshold != null ? tk.read_loop_threshold : 3;
    document.getElementById('read_loop_intervention').value = tk.read_loop_intervention || '';
    document.getElementById('search_loop_threshold').value = tk.search_loop_threshold != null ? tk.search_loop_threshold : 3;
    document.getElementById('search_loop_intervention').value = tk.search_loop_intervention || '';
    document.getElementById('search_repeat_threshold').value = tk.search_repeat_threshold != null ? tk.search_repeat_threshold : 3;
    document.getElementById('search_repeat_intervention').value = tk.search_repeat_intervention || '';
    document.getElementById('response_loop_threshold').value = tk.response_loop_threshold != null ? tk.response_loop_threshold : 3;
    document.getElementById('generic_tool_loop_threshold').value = tk.generic_tool_loop_threshold != null ? tk.generic_tool_loop_threshold : 3;
    document.getElementById('generic_tool_loop_intervention').value = tk.generic_tool_loop_intervention || '';
    // Reasoning-Cap
    document.getElementById('reasoning_cap_chars').value = tk.reasoning_cap_chars || 0;
    document.getElementById('reasoning_cap_mode').value = tk.reasoning_cap_mode || 'note';
    // Text-Loop-Guard
    document.getElementById('loop_guard_enabled').checked = tk.loop_guard_enabled !== false;
    document.getElementById('loop_guard_mode').value = tk.loop_guard_mode || 'restart';
    document.getElementById('loop_guard_max_restarts').value = tk.loop_guard_max_restarts != null ? tk.loop_guard_max_restarts : 1;
    document.getElementById('loop_guard_min_chars').value = tk.loop_guard_min_chars != null ? tk.loop_guard_min_chars : 120;
    document.getElementById('loop_guard_repeats').value = tk.loop_guard_repeats != null ? tk.loop_guard_repeats : 3;
    document.getElementById('loop_guard_sentence_min').value = tk.loop_guard_sentence_min != null ? tk.loop_guard_sentence_min : 40;
    document.getElementById('loop_guard_paragraph_repeats').value = tk.loop_guard_paragraph_repeats != null ? tk.loop_guard_paragraph_repeats : 2;
    document.getElementById('loop_guard_ngram_chars').value = tk.loop_guard_ngram_chars != null ? tk.loop_guard_ngram_chars : 96;
    document.getElementById('loop_guard_ngram_repeats').value = tk.loop_guard_ngram_repeats != null ? tk.loop_guard_ngram_repeats : 3;
    document.getElementById('loop_guard_hint').value = tk.loop_guard_hint || '';
    // Fremdzeichen-Guard
    document.getElementById('foreign_char_guard_enabled').checked = tk.foreign_char_guard_enabled !== false;
    document.getElementById('foreign_char_guard_min').value = tk.foreign_char_guard_min != null ? tk.foreign_char_guard_min : 8;
    document.getElementById('foreign_char_guard_ratio').value = tk.foreign_char_guard_ratio != null ? tk.foreign_char_guard_ratio : 0.6;
    document.getElementById('foreign_char_guard_window').value = tk.foreign_char_guard_window != null ? tk.foreign_char_guard_window : 240;
    document.getElementById('foreign_char_guard_max_retries').value = tk.foreign_char_guard_max_retries != null ? tk.foreign_char_guard_max_retries : 1;
    document.getElementById('foreign_char_guard_word_min').value = tk.foreign_char_guard_word_min != null ? tk.foreign_char_guard_word_min : 2;
    document.getElementById('foreign_char_guard_standalone').checked = tk.foreign_char_guard_standalone !== false;
    document.getElementById('foreign_char_guard_note').value = tk.foreign_char_guard_note || '';
    const ls = tk.local_sampling || {};
    document.getElementById('local_temperature').value = ls.temperature != null ? ls.temperature : 0.7;
    document.getElementById('local_top_p').value = ls.top_p != null ? ls.top_p : 0.95;
    document.getElementById('local_top_k').value = ls.top_k != null ? ls.top_k : 20;
    document.getElementById('local_min_p').value = ls.min_p != null ? ls.min_p : 0.0;
    document.getElementById('local_dry_multiplier').value = ls.dry_multiplier != null ? ls.dry_multiplier : 0.8;
    document.getElementById('local_dry_base').value = ls.dry_base != null ? ls.dry_base : 1.75;
    document.getElementById('local_dry_allowed_length').value = ls.dry_allowed_length != null ? ls.dry_allowed_length : 3;
    document.getElementById('local_dry_penalty_last_n').value = ls.dry_penalty_last_n != null ? ls.dry_penalty_last_n : -1;
    document.getElementById('local_dry_sequence_breaker').value = ls.dry_sequence_breaker || '\\n,:,",*,;,{,}';
    document.getElementById('local_enable_thinking').checked = ls.enable_thinking !== false;
    document.getElementById('local_preserve_thinking').checked = ls.preserve_thinking !== false;
    document.getElementById('local_thinking_mode').value = ls.thinking_mode || 'none';
    const lsTOEl = document.getElementById('local_thinking_off');
    if (lsTOEl) lsTOEl.checked = ls.thinking_off === true;
    document.getElementById('local_anti_loop_system_prompt').value = ls.anti_loop_system_prompt || '';

    // Co-Worker-Delegation Settings
    const cw = tk.coworker || {};
    const cwEnabledEl = document.getElementById('coworker_enabled');
    if (cwEnabledEl) cwEnabledEl.checked = cw.enabled !== false;
    const cwMaxEl = document.getElementById('coworker_max_delegations');
    if (cwMaxEl) cwMaxEl.value = cw.max_delegations_per_request != null ? cw.max_delegations_per_request : 2;
    const cwTaskEl = document.getElementById('coworker_task_cap');
    if (cwTaskEl) cwTaskEl.value = cw.task_cap_chars != null ? cw.task_cap_chars : 8000;
    const cwResultEl = document.getElementById('coworker_result_cap');
    if (cwResultEl) cwResultEl.value = cw.result_cap_chars != null ? cw.result_cap_chars : 0;
    const cwFilesEl = document.getElementById('coworker_files_cap');
    if (cwFilesEl) cwFilesEl.value = cw.files_cap_chars != null ? cw.files_cap_chars : 60000;
    const cwHIntEl = document.getElementById('coworker_health_interval');
    if (cwHIntEl) cwHIntEl.value = cw.health_interval_seconds != null ? cw.health_interval_seconds : 60;
    const cwPTOEl = document.getElementById('coworker_probe_timeout');
    if (cwPTOEl) cwPTOEl.value = cw.probe_timeout_seconds != null ? cw.probe_timeout_seconds : 5;
    const cwFJEl = document.getElementById('coworker_fork_join');
    if (cwFJEl) cwFJEl.checked = cw.enable_fork_join !== false;
    const cwMPEl = document.getElementById('coworker_max_parallel');
    if (cwMPEl) cwMPEl.value = cw.max_parallel != null ? cw.max_parallel : 3;
    const cwDCEl = document.getElementById('coworker_dispatch_cap');
    if (cwDCEl) cwDCEl.value = cw.dispatch_cap_per_request != null ? cw.dispatch_cap_per_request : 12;
    const cwTTLEl = document.getElementById('coworker_bg_ttl');
    if (cwTTLEl) cwTTLEl.value = cw.bg_ttl_seconds != null ? cw.bg_ttl_seconds : 1800;
    const cwTDEl = document.getElementById('coworker_teach_delegation');
    if (cwTDEl) cwTDEl.checked = cw.teach_delegation !== false;
    const cwDFEl = document.getElementById('coworker_files_first');
    if (cwDFEl) cwDFEl.checked = cw.files_first !== false;
    const cwDMEl = document.getElementById('coworker_driver_mode');
    if (cwDMEl) cwDMEl.checked = cw.driver_mode !== false;
    const cwADEl = document.getElementById('coworker_auto_dispatch');
    if (cwADEl) cwADEl.checked = cw.auto_dispatch === true;
    const cwBBEl = document.getElementById('coworker_big_build_nudge');
    if (cwBBEl) cwBBEl.checked = cw.big_build_nudge !== false;
    const cwTOEl = document.getElementById('coworker_thinking_off');
    if (cwTOEl) cwTOEl.checked = cw.thinking_off === true;
    const cwSPEl = document.getElementById('coworker_system_prompt');
    if (cwSPEl) cwSPEl.value = cw.system_prompt || '';

  } catch(e) {
    showToast('Fehler beim Laden: ' + e.message, 'error');
  }
}

// ============ SAVE CONFIG ============
async function saveConfig() {
  const cfg = {};

  cfg.default_category = document.getElementById('defaultCategory').value;

  cfg.model_categories = {};
  for (const key of ['local','coworker','light','strong','vision']) {
    if (key === 'local' || key === 'coworker') {
      // local & coworker bleiben Single-Def Dict
      const _toValSingleRaw = parseFloat(document.getElementById(key + '_temperature_override')?.value);
      const _toValSingle = Number.isFinite(_toValSingleRaw) ? _toValSingleRaw : 0.7;
      cfg.model_categories[key] = {
        label: document.getElementById(key + '_label_1')?.value || key,
        api_url: document.getElementById(key + '_api_url').value,
        api_key: document.getElementById(key + '_api_key').value,
        retry_on_timeout: parseInt(document.getElementById(key + '_retry_on_timeout')?.value) || 0,
        retry_delay_seconds: parseFloat(document.getElementById(key + '_retry_delay_seconds')?.value) || 5,
        model_name: document.getElementById(key + '_model_name').value,
        max_tokens: parseInt(document.getElementById(key + '_max_tokens').value) || 65536,
        context_length: parseInt(document.getElementById(key + '_context_length')?.value) || 0,
        timeout_seconds: parseFloat(document.getElementById(key + '_timeout_seconds').value) || 180,
        read_timeout_seconds: parseFloat(document.getElementById(key + '_read_timeout_seconds')?.value) || 120,
        use_max_completion_tokens: document.getElementById(key + '_use_max_completion_tokens').checked,
        is_vision: document.getElementById(key + '_is_vision').checked,
        temperature_override_enabled: !!document.getElementById(key + '_temperature_override_enabled')?.checked,
        temperature_override: _toValSingle,
      };
    } else {
      // Array mit 3 Slots
      const arr = [];
      for (let i = 0; i < 3; i++) {
        const suffix = i === 0 ? '' : '_' + (i+1);
        const _toValRaw = parseFloat(document.getElementById(key + '_temperature_override' + suffix)?.value);
        const _toVal = Number.isFinite(_toValRaw) ? _toValRaw : 0.7;
        arr.push({
          label: document.getElementById(key + '_label_' + (i+1))?.value || (i === 0 ? key + ' primary' : key + ' fallback ' + (i+1)),
          api_url: document.getElementById(key + '_api_url' + suffix).value,
          api_key: document.getElementById(key + '_api_key' + suffix).value,
          model_name: document.getElementById(key + '_model_name' + suffix).value,
          max_tokens: parseInt(document.getElementById(key + '_max_tokens' + suffix).value) || 65536,
          context_length: parseInt(document.getElementById(key + '_context_length' + suffix)?.value) || 0,
          timeout_seconds: parseFloat(document.getElementById(key + '_timeout_seconds' + suffix).value) || 180,
          use_max_completion_tokens: document.getElementById(key + '_use_max_completion_tokens' + suffix).checked,
          is_vision: document.getElementById(key + '_is_vision' + suffix).checked,
          temperature_override_enabled: !!document.getElementById(key + '_temperature_override_enabled' + suffix)?.checked,
          temperature_override: _toVal,
        });
      }
      cfg.model_categories[key] = arr;
    }
  }

  cfg.hindsight = {
    enabled: document.getElementById('hindsight_enabled').checked,
    qdrant_url: document.getElementById('qdrant_url').value,
    qdrant_api_key: document.getElementById('qdrant_api_key').value,
    use_qdrant: document.getElementById('use_qdrant').checked,
    collection: document.getElementById('hindsight_collection').value,
    embedding_dim: parseInt(document.getElementById('embedding_dim').value) || 768,
    max_memory_tokens: parseInt(document.getElementById('max_memory_tokens').value) || 4000,
    min_similarity: parseFloat(document.getElementById('min_similarity').value) || 0.18,
    retain_delay_seconds: parseFloat(document.getElementById('retain_delay_seconds').value) || 0,
    dir: document.getElementById('hindsight_dir').value,
  };

  cfg.proxy = {
    port: parseInt(document.getElementById('proxy_port').value) || 9001,
    auth_enabled: document.getElementById('proxy_auth_enabled').checked,
  };

  cfg.tokens = {
    tool_result_cap: parseInt(document.getElementById('tool_result_cap').value) || 0,
    debug_logging: document.getElementById('debug_logging').checked,
    read_loop_threshold: parseInt(document.getElementById('read_loop_threshold').value) || 0,
    read_loop_intervention: document.getElementById('read_loop_intervention').value || '',
    search_loop_threshold: parseInt(document.getElementById('search_loop_threshold').value) || 0,
    search_loop_intervention: document.getElementById('search_loop_intervention').value || '',
    search_repeat_threshold: parseInt(document.getElementById('search_repeat_threshold').value) || 0,
    search_repeat_intervention: document.getElementById('search_repeat_intervention').value || '',
    response_loop_threshold: parseInt(document.getElementById('response_loop_threshold').value) || 0,
    generic_tool_loop_threshold: parseInt(document.getElementById('generic_tool_loop_threshold').value) || 0,
    generic_tool_loop_intervention: document.getElementById('generic_tool_loop_intervention').value || '',
    reasoning_cap_chars: parseInt(document.getElementById('reasoning_cap_chars').value) || 0,
    reasoning_cap_mode: document.getElementById('reasoning_cap_mode').value || 'note',
    loop_guard_enabled: document.getElementById('loop_guard_enabled').checked,
    loop_guard_mode: document.getElementById('loop_guard_mode').value || 'restart',
    loop_guard_max_restarts: parseInt(document.getElementById('loop_guard_max_restarts').value) || 0,
    loop_guard_min_chars: parseInt(document.getElementById('loop_guard_min_chars').value) || 120,
    loop_guard_sentence_min: parseInt(document.getElementById('loop_guard_sentence_min').value) || 40,
    loop_guard_repeats: parseInt(document.getElementById('loop_guard_repeats').value) || 3,
    loop_guard_window: parseInt(document.getElementById('loop_guard_window')?.value) || 60,
    loop_guard_paragraph_min: parseInt(document.getElementById('loop_guard_paragraph_min')?.value) || 200,
    loop_guard_paragraph_repeats: parseInt(document.getElementById('loop_guard_paragraph_repeats').value) || 2,
    loop_guard_ngram_chars: parseInt(document.getElementById('loop_guard_ngram_chars').value) || 96,
    loop_guard_ngram_repeats: parseInt(document.getElementById('loop_guard_ngram_repeats').value) || 3,
    loop_guard_hint: document.getElementById('loop_guard_hint').value || '',
    foreign_char_guard_enabled: document.getElementById('foreign_char_guard_enabled')?.checked ?? true,
    foreign_char_guard_min: parseInt(document.getElementById('foreign_char_guard_min')?.value) || 8,
    foreign_char_guard_ratio: parseFloat(document.getElementById('foreign_char_guard_ratio')?.value) || 0.6,
    foreign_char_guard_window: parseInt(document.getElementById('foreign_char_guard_window')?.value) || 240,
    foreign_char_guard_max_retries: parseInt(document.getElementById('foreign_char_guard_max_retries')?.value) || 1,
    foreign_char_guard_word_min: (v => Number.isFinite(v) && v >= 0 ? v : 2)(parseInt(document.getElementById('foreign_char_guard_word_min')?.value, 10)),
    foreign_char_guard_standalone: document.getElementById('foreign_char_guard_standalone')?.checked ?? true,
    foreign_char_guard_note: document.getElementById('foreign_char_guard_note')?.value || '',
    coworker: {
      enabled: document.getElementById('coworker_enabled')?.checked ?? true,
      max_delegations_per_request: parseInt(document.getElementById('coworker_max_delegations')?.value) || 2,
      task_cap_chars: parseInt(document.getElementById('coworker_task_cap')?.value) || 8000,
      result_cap_chars: (v => Number.isFinite(v) && v >= 0 ? v : 0)(parseInt(document.getElementById('coworker_result_cap')?.value, 10)),
      files_cap_chars: parseInt(document.getElementById('coworker_files_cap')?.value) ?? 60000,
      health_interval_seconds: parseFloat(document.getElementById('coworker_health_interval')?.value) || 60,
      probe_timeout_seconds: parseFloat(document.getElementById('coworker_probe_timeout')?.value) || 5,
      enable_fork_join: document.getElementById('coworker_fork_join')?.checked ?? true,
      max_parallel: parseInt(document.getElementById('coworker_max_parallel')?.value) || 3,
      dispatch_cap_per_request: parseInt(document.getElementById('coworker_dispatch_cap')?.value) || 12,
      bg_ttl_seconds: parseFloat(document.getElementById('coworker_bg_ttl')?.value) || 1800,
      teach_delegation: document.getElementById('coworker_teach_delegation')?.checked ?? true,
      auto_dispatch: document.getElementById('coworker_auto_dispatch')?.checked ?? false,
      files_first: document.getElementById('coworker_files_first')?.checked ?? true,
      driver_mode: document.getElementById('coworker_driver_mode')?.checked ?? true,
      big_build_nudge: document.getElementById('coworker_big_build_nudge')?.checked ?? true,
      thinking_off: document.getElementById('coworker_thinking_off')?.checked ?? false,
      system_prompt: document.getElementById('coworker_system_prompt')?.value || '',
    },
    local_sampling: {
      temperature: parseFloat(document.getElementById('local_temperature').value) || 0.7,
      top_p: parseFloat(document.getElementById('local_top_p').value) || 0.95,
      top_k: parseInt(document.getElementById('local_top_k').value) || 20,
      min_p: parseFloat(document.getElementById('local_min_p').value) || 0.0,
      dry_multiplier: parseFloat(document.getElementById('local_dry_multiplier').value) || 0,
      dry_base: parseFloat(document.getElementById('local_dry_base').value) || 1.75,
      dry_allowed_length: parseInt(document.getElementById('local_dry_allowed_length').value) || 3,
      dry_penalty_last_n: parseInt(document.getElementById('local_dry_penalty_last_n').value),
      dry_sequence_breaker: document.getElementById('local_dry_sequence_breaker').value || '',
      enable_thinking: document.getElementById('local_enable_thinking').checked,
      preserve_thinking: document.getElementById('local_preserve_thinking').checked,
      thinking_mode: document.getElementById('local_thinking_mode').value || 'none',
      thinking_off: document.getElementById('local_thinking_off')?.checked ?? false,
      anti_loop_system_prompt: document.getElementById('local_anti_loop_system_prompt').value || '',
    },
  };

  // Chat-Tools (Agenten-Loop)
  cfg.tools = {
    web_search: { enabled: document.getElementById('tool_web_search').checked },
    opencode_run: {
      enabled: document.getElementById('tool_opencode_run').checked,
      binary: document.getElementById('opencode_binary').value.trim() || '~/.opencode/bin/opencode',
      default_working_dir: document.getElementById('opencode_default_working_dir').value.trim(),
      timeout_seconds: parseInt(document.getElementById('opencode_timeout_seconds').value) || 900,
    },
    open_code_continue: { enabled: document.getElementById('tool_open_code_continue').checked },
    shell_exec: {
      enabled: document.getElementById('tool_shell_exec').checked,
      timeout_seconds: parseInt(document.getElementById('shell_timeout_seconds').value) || 180,
    },
    net_ping: { enabled: document.getElementById('tool_net_ping').checked },
    net_ports: { enabled: document.getElementById('tool_net_ports').checked },
  };

  try {
    const r = await fetch('/webui/api/config', {
      method: 'PUT',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(cfg),
    });
    if (!r.ok) { const err = await r.json(); throw new Error(err.detail || 'Fehler'); }
    showToast('Konfiguration gespeichert', 'success');
  } catch(e) {
    showToast('Fehler: ' + e.message, 'error');
  }
}

// ============ RESTART PROXY ============
async function restartProxy() {
  if (!confirm('Proxy wirklich neustarten? Laufende Requests werden abgebrochen.')) return;
  try {
    await fetch('/webui/api/restart', {method:'POST'});
    showToast('Neustart eingeleitet...', 'success');
  } catch(e) {
    showToast('Neustart-Fehler: ' + e.message, 'error');
  }
}

// ============ TEST ENDPOINT ============
async function testCategory(key, slot) {
  slot = slot || 1;
  const suffix = slot === 1 ? '' : '_' + slot;
  const apiUrl = document.getElementById(key + '_api_url' + suffix).value;
  const apiKey = document.getElementById(key + '_api_key' + suffix).value;
  const modelName = document.getElementById(key + '_model_name' + suffix).value;
  const statusEl = document.getElementById(key + '_test_status' + suffix);
  if (!statusEl) return;

  if (!apiUrl || !modelName) {
    statusEl.innerHTML = '<span class="status-dot err"></span> URL und Model-Name erforderlich';
    return;
  }

  statusEl.innerHTML = '<span class="status-dot" style="background:var(--warn)"></span> Teste...';

  try {
    const r = await fetch('/webui/api/test-endpoint', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({api_url: apiUrl, api_key: apiKey, model_name: modelName}),
    });
    const data = await r.json();
    if (data.ok) {
      statusEl.innerHTML = '<span class="status-dot ok"></span> OK (' + data.duration + ')';
    } else {
      statusEl.innerHTML = '<span class="status-dot err"></span> ' + (data.error || 'Unbekannter Fehler');
    }
  } catch(e) {
    statusEl.innerHTML = '<span class="status-dot err"></span> ' + e.message;
  }
}

// ============ LOG VIEWER ============
let _logAutoRefresh = true;
let _logTimer = null;
let _logScrolledToBottom = true;

function toggleLogPause() {
  _logAutoRefresh = !_logAutoRefresh;
  const btn = document.getElementById('logPauseBtn');
  btn.textContent = _logAutoRefresh ? '\u23F8' : '\u25B6';
  btn.title = _logAutoRefresh ? 'Auto-Refresh pausieren' : 'Auto-Refresh fortsetzen';
  if (_logAutoRefresh) { refreshLogs(); }
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function colorizeLogLine(line) {
  // Farbcodierung fuer verschiedene Log-Level und Keywords
  let cls = '';
  const lower = line.toLowerCase();
  if (/\b(error|fail|exception|traceback|fehlgeschlagen|ungültig)\b/i.test(line)) {
    cls = 'log-error';
  } else if (/\b(warn|warning|achtung|warnung)\b/i.test(line)) {
    cls = 'log-warn';
  } else if (/\b(success|ok\b|erfolg|bestanden)\b/i.test(line)) {
    cls = 'log-ok';
  } else if (/\b(model ok|fallback success|auth-ok)\b/i.test(line)) {
    cls = 'log-ok';
  } else if (/\b(auth-fail|401|403|429|5\d\d)\b/i.test(line)) {
    cls = 'log-error';
  } else if (/\b\[webui\]/i.test(line)) {
    cls = 'log-webui';
  } else if (/\b(req-in|req-out)\b/i.test(line)) {
    cls = 'log-req';
  }
  return cls;
}

async function refreshLogs() {
  const viewer = document.getElementById('logViewer');
  const statusEl = document.getElementById('logStatus');
  const lines = document.getElementById('logLines').value;
  const search = document.getElementById('logSearch').value;

  // Scroll-Position merken
  const wasAtBottom = viewer.scrollHeight - viewer.scrollTop - viewer.clientHeight < 40;
  _logScrolledToBottom = wasAtBottom;

  try {
    statusEl.textContent = 'Lade...';
    const params = new URLSearchParams({lines: lines});
    if (search) params.set('search', search);
    const r = await fetch('/webui/api/logs?' + params.toString());
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const data = await r.json();

    if (data.error) {
      viewer.innerHTML = '<span style="color:var(--danger)">Fehler: ' + escapeHtml(data.error) + '</span>';
      statusEl.textContent = 'Fehler';
      return;
    }

    document.getElementById('logFileLabel').textContent = data.file ? ' — ' + data.file.split('/').pop().split('\\').pop() : '';

    if (data.lines.length === 0) {
      viewer.innerHTML = '<span style="color:var(--text2);font-style:italic">(keine Logs' + (search ? ' fuer Filter "' + escapeHtml(search) + '"' : '') + ')</span>';
      statusEl.textContent = '0 Zeilen';
      return;
    }

    // Zeilen mit Farbcodierung rendern. Admin: Namensauflösung (user=NAME)
    // wird als Prefix vorangestellt — der Admin sieht ALLE Eintraege,
    // Benutzer nur ihre eigenen (serverseitig gefiltert).
    const isAdminScope = data.scope === 'all';
    let html = '';
    for (const line of data.lines) {
      const cls = colorizeLogLine(line);
      let display = line;
      if (isAdminScope) {
        const m = line.match(/\[user=([^\]]+)\]/);
        const name = m ? m[1] : 'system';
        display = name + ': ' + line.replace(/\s*\[user=[^\]]+\]/, '');
      }
      const escaped = escapeHtml(display);
      if (cls) {
        html += '<span class="' + cls + '">' + escaped + '</span>\n';
      } else {
        html += escaped + '\n';
      }
    }
    viewer.innerHTML = html;

    // Auto-scroll wenn vorher am Ende
    if (_logScrolledToBottom) {
      viewer.scrollTop = viewer.scrollHeight;
    }

    const now = new Date();
    const timeStr = now.toLocaleTimeString('de-DE', {hour:'2-digit', minute:'2-digit', second:'2-digit'});
    statusEl.textContent = data.total + ' Zeilen @ ' + timeStr;
  } catch(e) {
    viewer.innerHTML = '<span style="color:var(--danger)">Fehler: ' + escapeHtml(e.message) + '</span>';
    statusEl.textContent = 'Fehler';
  }

  // Auto-Refresh Timer
  if (_logTimer) clearTimeout(_logTimer);
  if (_logAutoRefresh) {
    _logTimer = setTimeout(refreshLogs, 3000);
  }
}

async function copyLogs() {
  const viewer = document.getElementById('logViewer');
  try {
    await navigator.clipboard.writeText(viewer.textContent);
    showToast('Logs in Zwischenablage kopiert', 'success');
  } catch(e) {
    // Fallback: Selection
    const range = document.createRange();
    range.selectNodeContents(viewer);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    showToast('Logs selektiert — bitte Strg+C druecken', 'success');
  }
}

// Tab-Klick triggern
document.querySelectorAll('nav button').forEach(btn => {
  btn.addEventListener('click', () => {
    setTimeout(() => {
      const logsSection = document.getElementById('section-logs');
      if (logsSection && logsSection.classList.contains('active')) {
        if (!_logTimer) refreshLogs();
      } else {
        if (_logTimer) { clearTimeout(_logTimer); _logTimer = null; }
      }
    }, 50);
  });
});

// ============ PASSWORD TOGGLE ============
function togglePw(btn) {
  const input = btn.parentElement.querySelector('input');
  const show = input.type === 'password';
  input.type = show ? 'text' : 'password';
  btn.textContent = show ? '🙈' : '👁';
}


// ============ CHAT ============
const CHAT = { session: null, messages: [], streaming: false, abort: null, files: [], models: null };
const CHAT_MIME_IMG = /^(image\/(png|jpeg|jpg|gif|webp|bmp|svg\+xml))$/i;

async function chatInit() {
  try {
    const r = await fetch('/webui/api/chat/models'); CHAT.models = (await r.json()).categories;
    chatBuildModelSelect();
    await chatLoadSessions();
    const last = (CHAT.session);
    if (!CHAT.session) { const s = await fetch('/webui/api/chat/sessions'); const j = await s.json();
      if (j.sessions && j.sessions.length) chatOpen(j.sessions[0].id, true); }
  } catch (e) { chatStatus('Chat-Setup-Fehler: ' + e.message, true); }
}

function chatBuildModelSelect() {
  const sel = document.getElementById('chatModelSelect');
  sel.innerHTML = '';
  for (const cat of ['local', 'coworker', 'light', 'strong', 'vision']) {
    const slots = (CHAT.models[cat] && CHAT.models[cat].slots) || [];
    slots.forEach((s, i) => {
      if (!s.configured && cat !== 'local' && s.model_name === '') return;
      const o = document.createElement('option');
      o.value = s.identifier;
      o.textContent = cat + (i > 0 ? '-' + (i + 1) : '') + (s.label ? ' — ' + s.label : '');
      sel.appendChild(o);
    });
  }
  sel.value = CHAT.models.local.slots[0] ? CHAT.models.local.slots[0].identifier : 'local';
  sel.onchange = () => { if (CHAT.session) chatSaveModel(); chatUpdateVisionBadge(); };
  chatUpdateVisionBadge();
}

function chatCurrentSlot() {
  const id = document.getElementById('chatModelSelect').value || 'local';
  const m = id.match(/^(local|coworker|light|strong|vision)(\d*)$/);
  if (!m) return { is_vision: false };
  const slots = (CHAT.models[m[1]] && CHAT.models[m[1]].slots) || [];
  return slots[m[2] ? parseInt(m[2]) - 1 : 0] || { is_vision: false };
}

function chatUpdateVisionBadge() {
  const on = !!chatCurrentSlot().is_vision;
  document.getElementById('chatVisionBadge').style.display = on ? '' : 'none';
  const hint = document.getElementById('chatFileBtn');
  hint.title = on ? 'Text oder Bild anhängen (Vision aktiv)' : 'Nur Textdateien anhängbar — Bildanalyse ist bei diesem Modell nicht scharfgeschaltet';
}

async function chatLoadSessions() {
  const r = await fetch('/webui/api/chat/sessions'); const j = await r.json();
  const list = document.getElementById('chatSessionList');
  if (!j.sessions || !j.sessions.length) { list.innerHTML = '<div class="chat-empty">Noch keine Chats.</div>'; return; }
  list.innerHTML = '';
  for (const s of j.sessions) {
    const d = document.createElement('div');
    d.className = 'chat-session' + (CHAT.session && CHAT.session.id === s.id ? ' active' : '');
    const dt = new Date(s.updated_at * 1000);
    d.innerHTML = '<div class="title"></div><div class="meta"><span>' + s.category +
      (s.slot ? s.slot + 1 : '') + '</span><span>' +
      (dt.toLocaleDateString() === new Date().toLocaleDateString() ? dt.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'}) : dt.toLocaleDateString()) +
      '</span></div><button class="del" title="Löschen">×</button>';
    d.querySelector('.title').textContent = s.title;
    d.onclick = (e) => { if (!e.target.classList.contains('del')) chatOpen(s.id); };
    d.querySelector('.del').onclick = (e) => { e.stopPropagation(); chatDelete(s.id); };
    list.appendChild(d);
  }
}

async function chatNew() {
  const id = document.getElementById('chatModelSelect').value || 'local';
  const m = id.match(/^(local|coworker|light|strong|vision)(\d*)$/);
  const body = { category: m ? m[1] : 'local', slot: m && m[2] ? parseInt(m[2]) - 1 : 0 };
  const r = await fetch('/webui/api/chat/sessions', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  CHAT.session = await r.json();
  CHAT.session.slot = body.slot;
  CHAT.messages = CHAT.session.messages = [];
  document.getElementById('chatModelSelect').value = id;
  chatUpdateVisionBadge();
  chatRender(); chatLoadSessions();
  document.getElementById('chatInput').focus();
}

async function chatOpen(id, silent) {
  if (CHAT.streaming) { chatStatus('Bitte warte bis die Antwort fertig ist oder drücke Stop.', true); return; }
  const r = await fetch('/webui/api/chat/sessions/' + id);
  if (!r.ok) { chatStatus('Chat konnte nicht geladen werden.', true); return; }
  CHAT.session = await r.json();
  CHAT.messages = CHAT.session.messages || [];
  if (CHAT.session.category) {
    const sel = document.getElementById('chatModelSelect');
    const want = (CHAT.session.slot ? CHAT.session.category + (CHAT.session.slot + 1) : CHAT.session.category);
    if (sel.querySelector('option[value="' + want + '"]')) sel.value = want;
  }
  chatUpdateVisionBadge();
  chatRender(); chatLoadSessions();
}

async function chatDelete(id) {
  if (!confirm('Diesen Chat löschen?')) return;
  await fetch('/webui/api/chat/sessions/' + id, { method: 'DELETE' });
  if (CHAT.session && CHAT.session.id === id) { CHAT.session = null; CHAT.messages = []; chatRender(); }
  chatLoadSessions();
}

async function chatRename() {
  const t = document.getElementById('chatTitle').value.trim();
  if (!CHAT.session || !t || t === CHAT.session.title) return;
  CHAT.session.title = t;
  await fetch('/webui/api/chat/sessions/' + CHAT.session.id, { method: 'PATCH', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ title: t }) });
  chatLoadSessions();
}

async function chatSaveModel() {
  if (!CHAT.session) return;
  const id = document.getElementById('chatModelSelect').value || 'local';
  const m = id.match(/^(local|coworker|light|strong|vision)(\d*)$/);
  if (!m) return;
  CHAT.session.category = m[1]; CHAT.session.slot = m[2] ? parseInt(m[2]) - 1 : 0;
  await fetch('/webui/api/chat/sessions/' + CHAT.session.id, { method: 'PATCH', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ category: m[1], slot: CHAT.session.slot }) });
}

function chatRender() {
  const log = document.getElementById('chatLog');
  document.getElementById('chatTitle').value = CHAT.session ? CHAT.session.title : '';
  document.getElementById('chatAttachments').innerHTML = '';
  chatRenderAttachments();
  if (!CHAT.session || !CHAT.messages.length) {
    log.innerHTML = '<div class="chat-welcome">Noch keine Nachricht.<br/>Tippe links auf <b>Neuer Chat</b> und leg los.</div>';
    return;
  }
  log.innerHTML = '';
  for (const m of CHAT.messages) log.appendChild(chatRenderMsg(m));
  log.scrollTop = log.scrollHeight;
}

function chatRenderMsg(m) {
  const div = document.createElement('div');
  div.className = 'chat-msg ' + (m.role === 'user' ? 'user' : 'assistant');
  const role = document.createElement('div'); role.className = 'role';
  role.textContent = m.role === 'user' ? 'Du' : (document.getElementById('chatModelSelect').value || 'assistant');
  div.appendChild(role);
  const body = document.createElement('div'); body.className = 'body';
  if (typeof m.content === 'string') {
    body.innerHTML = chatFormat(m.content);
  } else if (Array.isArray(m.content)) {
    for (const p of m.content) {
      if (p.type === 'text') body.innerHTML += chatFormat(p.text || '');
      else if (p.type === 'image_url') {
        const img = document.createElement('img'); img.src = p.image_url.url; img.alt = 'Bild';
        img.onclick = () => window.open(p.image_url.url, '_blank');
        body.appendChild(img);
      }
    }
  }
  div.appendChild(body);
  return div;
}

function chatFormat(s) {
  let esc = s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  esc = esc.replace(/```(\w*)\n([\s\S]*?)```/g, (m0, l, code) => '<pre class="codeblock">' + code + '</pre>');
  esc = esc.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  return esc;
}

function chatFilesPicked(input) {
  for (const f of input.files) {
    if (f.size > 10 * 1024 * 1024) { chatStatus(f.name + ': > 10 MB, übersprungen.', true); continue; }
    const reader = new FileReader();
    reader.onload = () => {
      const data = String(reader.result).split(',')[1] || '';
      const isImg = /^image\//.test(f.type);
      if (!isImg && !/\.(txt|md|csv|log|py|js|ts|json|yaml|yml|toml|html|css|c|cpp|h|rs|go|java|sql|xml|sh|ini|conf)$/i.test(f.name) && !f.type.startsWith('text/')) {
        chatStatus(f.name + ': Nur Textdateien oder Bilder.', true); return;
      }
      if (CHAT.files.length >= 12) { chatStatus('Max. 12 Dateien pro Nachricht.', true); return; }
      CHAT.files.push({ name: f.name, mime: f.type || 'application/octet-stream', data, isImg });
      chatRenderAttachments();
    };
    reader.readAsDataURL(f);
  }
  input.value = '';
}

function chatRenderAttachments() {
  const box = document.getElementById('chatAttachments');
  box.innerHTML = '';
  CHAT.files.forEach((f, i) => {
    const d = document.createElement('div'); d.className = 'chat-attachment';
    if (f.isImg) { const t = document.createElement('img'); t.className = 'thumb'; t.src = 'data:' + f.mime + ';base64,' + f.data; d.appendChild(t); }
    const s = document.createElement('span');
    s.textContent = f.name + ' (' + Math.round(f.data.length * 3 / 4 / 1024) + ' KB)';
    s.style.cssText = 'overflow:hidden;text-overflow:ellipsis;white-space:nowrap';
    d.appendChild(s);
    const b = document.createElement('button'); b.textContent = '×';
    b.onclick = () => { CHAT.files.splice(i, 1); chatRenderAttachments(); };
    d.appendChild(b);
    box.appendChild(d);
  });
}

function chatAutoGrow(t) { t.style.height = 'auto'; t.style.height = Math.min(t.scrollHeight, 180) + 'px'; }
function chatKeydown(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); if (!CHAT.streaming) chatSend(); }
}

async function chatSend() {
  const input = document.getElementById('chatInput');
  const text = input.value;
  if ((!text.trim() && !CHAT.files.length) || CHAT.streaming) return;
  if (!CHAT.session) await chatNew();
  const hasImg = CHAT.files.some(f => f.isImg);
  if (hasImg && !chatCurrentSlot().is_vision)
    chatStatus('Hinweis: dieses Modell hat keinen Vision-Support — Bilder werden serverseitig entfernt.', true);
  CHAT.streaming = true;
  document.getElementById('chatSendBtn').style.display = 'none';
  document.getElementById('chatStopBtn').style.display = '';
  chatStatus('Sende…');
  const log = document.getElementById('chatLog');
  if (!CHAT.messages.length) log.innerHTML = '';
  const bodyModel = document.getElementById('chatModelSelect').value || 'local';
  const userMsg = { role: 'user', content: [] };
  if (text.trim()) userMsg.content.push({ type: 'text', text: text });
  for (const f of CHAT.files) if (f.isImg) userMsg.content.push({ type: 'image_url', image_url: { url: 'data:' + f.mime + ';base64,' + f.data } });
  CHAT.messages.push(userMsg);
  log.appendChild(chatRenderMsg(userMsg));
  const asstEl = document.createElement('div');
  asstEl.className = 'chat-msg assistant';
  const asstRole = document.createElement('div'); asstRole.className = 'role'; asstRole.textContent = bodyModel;
  asstEl.appendChild(asstRole);
  const asstBody = document.createElement('div'); asstBody.className = 'body';
  asstBody.innerHTML = '<span class="hint">Denkt nach…</span>';
  asstEl.appendChild(asstBody);
  log.appendChild(asstEl);
  const payload = { session: CHAT.session.id, content: text, model: bodyModel, files: CHAT.files.map(f => ({ name: f.name, mime: f.mime, data: f.data })) };
  CHAT.files = []; chatRenderAttachments();
  input.value = ''; chatAutoGrow(input);
  let full = ''; let reasoning = ''; let gotError = false; let lastStatus = null;
  const chunkStack = [];  // for rewind: one entry per content chunk sent
  const paint = () => {
    let html = '';
    if (lastStatus && !full) html += '<div class="tool-progress">' + chatFormat(lastStatus) + '</div>';
    if (reasoning) html += '<details class="reasoning"><summary>Reasoning</summary><pre></pre></details>';
    html += chatFormat(full || (!gotError ? '…' : ''));
    asstBody.innerHTML = html;
    if (reasoning) { const pre = asstBody.querySelector('details.reasoning pre'); if (pre) pre.textContent = reasoning; }
    log.scrollTop = log.scrollHeight;
  };
  try {
    const ctrl = new AbortController(); CHAT.abort = ctrl;
    const r = await fetch('/webui/api/chat/stream', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload), signal: ctrl.signal });
    if (!r.ok) {
      gotError = true;
      const err = (await r.text()).slice(0, 500);
      asstBody.innerHTML = '<span style="color:var(--danger)">' + chatFormat('Fehler HTTP ' + r.status + ': ' + err) + '</span>';
      chatStatus('Server-Fehler.', true);
    } else {
      const reader = r.body.getReader(); const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf('\n\n')) >= 0) {
          const block = buf.slice(0, idx); buf = buf.slice(idx + 2);
          for (const line of block.split('\n')) {
            const t = line.trim();
            if (!t.startsWith('data:')) continue;
            const d = t.slice(5).trim();
            if (d === '[DONE]') continue;
            let j; try { j = JSON.parse(d); } catch (e) { continue; }
            if (j.error) { gotError = true; full = full || ('[Fehler] ' + j.error); asstBody.innerHTML = '<span style="color:var(--danger)">' + chatFormat(full) + '</span>'; chatStatus('Backend-Fehler.', true); }
            else if (j.content) { full += j.content; chunkStack.push(j.content); lastStatus = null; paint(); }
            else if (j.rewind) { const n = Number(j.rewind) || 0; for (let i = 0; i < n && chunkStack.length; i++) chunkStack.pop(); full = chunkStack.join(''); paint(); }
            else if (j.reasoning) { reasoning += j.reasoning; paint(); }
            else if (j.status) { lastStatus = j.status; chatStatus(j.status); paint(); }
          }
        }
      }
      if (!full && !gotError) full = '[Keine Antwort erhalten]';
      if (!gotError) paint();
    }
  } catch (e) {
    if (e.name === 'AbortError') { asstBody.innerHTML += ' <span style="color:var(--warn)">[abgebrochen]</span>'; }
    else { gotError = true; asstBody.innerHTML = '<span style="color:var(--danger)">' + chatFormat('Netzfehler: ' + e.message) + '</span>'; }
  } finally {
    CHAT.streaming = false; CHAT.abort = null;
    document.getElementById('chatStopBtn').style.display = 'none';
    document.getElementById('chatSendBtn').style.display = '';
    setTimeout(() => { if (!CHAT.streaming) chatStatus(''); }, 2500);
    if (CHAT.session) {
      const rr = await fetch('/webui/api/chat/sessions/' + CHAT.session.id);
      if (rr.ok) { const fresh = await rr.json(); if (fresh && Array.isArray(fresh.messages)) {
        if (fresh.messages.length >= CHAT.messages.length) { CHAT.session = fresh; CHAT.messages = fresh.messages; }
      } chatRender(); chatLoadSessions(); }
    }
  }
}

function chatAbort() {
  if (CHAT.abort) CHAT.abort.abort();
}

function chatStatus(msg, isErr) {
  const el = document.getElementById('chatStatus');
  el.textContent = msg || '';
  el.className = 'chat-status' + (isErr ? ' err' : '');
}

async function _initChatTools() { try { const r = await fetch('/webui/api/config'); chatRenderToolChips(await r.json()); } catch (e) {} }

// ============ INIT ============
loadConfig().then(_initChatTools);
loadIdentifiers();
chatInit();
// Fuege Show/Hide-Buttons zu allen Passwortfeldern hinzu
document.querySelectorAll('input[type=password]').forEach(function(inp) {
  var wrapper = document.createElement('span');
  wrapper.className = 'pw-wrapper';
  inp.parentNode.insertBefore(wrapper, inp);
  wrapper.appendChild(inp);
  var btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'pw-toggle';
  btn.textContent = '👁';
  btn.onclick = function() { togglePw(btn); };
  wrapper.appendChild(btn);
});
</script>
</body>
</html>"""


# ═══════════════════════════════════════════════════════════════════════════
# API Endpoints
# ═══════════════════════════════════════════════════════════════════════════

def _resolve_live_proxy_module():
    """Loest das Modul, dessen Global-Variablen der LAUFENDEN Server bedient.

    Wichtig: Bei Start via 'python proxy.py' ist das laufende Server-Modul
    '__main__' — NICHT 'proxy'. Ein 'import proxy' / 'from proxy import ...'
    legt eine ZWEITE Modul-Kopie mit eigenen Globals an; ein Reload wuerde dort
    schreiben, waehrend die Requests weiterhin die (alten) Globals von '__main__'
    lesen. Deshalb wird das lebende Modul explizit aufgeloest:
      - '__main__' ist das laufende Proxy-Modul, wenn 'python proxy.py' gestartet
        wurde (erkennbar am Attribut _apply_config_file).
      - Sonst (z.B. 'uvicorn proxy:app') ist es das 'proxy'-Modul.
    """
    import sys
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "_apply_config_file"):
        return main_mod
    proxy_mod = sys.modules.get("proxy")
    if proxy_mod is None:
        import proxy as proxy_mod  # type: ignore
    return proxy_mod


def _reload_proxy_config() -> None:
    global _DEBUG_LOGGING
    try:
        proxy_mod = _resolve_live_proxy_module()
        _DEBUG_LOGGING = bool(getattr(proxy_mod, "DEBUG_LOGGING", True))
        # Rueckkopie: WebUI-Schalter auf den Wert des lebenden Moduls setzen,
        # damit beide Prozesse/Module konsistent bleiben.
        try:
            proxy_mod.DEBUG_LOGGING = _DEBUG_LOGGING
        except Exception:
            pass
        proxy_mod._apply_config_file()
        _log("Proxy-Config aus config.json neu geladen (in-process)")
    except Exception as e:
        _log(f"Proxy-Config-Reload fehlgeschlagen: {e}")


def _trigger_restart() -> None:
    _log("Neustart angefordert via WebUI")
    import threading as _th
    import subprocess as _sp

    def _do_restart():
        time.sleep(0.5)
        try:
            result = _sp.run(["systemctl", "restart", "localproxy"], capture_output=True, timeout=5)
            if result.returncode == 0:
                _log("systemctl restart localproxy ausgefuehrt")
                return
        except Exception as e:
            _log(f"systemctl nicht verfuegbar ({e}), versuche SIGTERM...")
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        except Exception as e:
            _log(f"SIGTERM fehlgeschlagen: {e}")

    _th.Thread(target=_do_restart, daemon=True).start()



# ═══════════════════════════════════════════════════════════════════════════
# Chat — integriertes Chatfenster mit Session-Persistenz (data/chats/)
# ═══════════════════════════════════════════════════════════════════════════

CHAT_DIR = CONFIG_PATH.parent / "chats"
CHAT_MAX_UPLOAD_BYTES = int(os.getenv("CHAT_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
CHAT_MAX_TOTAL_UPLOAD_BYTES = int(os.getenv("CHAT_MAX_TOTAL_UPLOAD_BYTES", str(20 * 1024 * 1024)))
CHAT_MAX_DOC_CHARS = int(os.getenv("CHAT_MAX_DOC_CHARS", "200000"))
# Dynamisches Dokument-Cap fuer Chat-Attachments: statt fester Zeichenanzahl
# wird die Groesse des Context-Fensters des eingestellten Modells abgeleitet.
# Quellen-Prioritaet:
#   1. Env CHAT_MAX_DOC_CHARS (Hard-Override, wenn gesetzt)
#   2. Config-Feld "context_length" pro Modell-Slot (Tokens; 0 = auto)
#   3. Best-Effort-API-Query ans Backend (/v1/models, /props, /api/show),
#      zwischengespeichert (TTL)
#   4. Fallback: CHAT_MAX_DOC_CHARS
CHAT_CHARS_PER_TOKEN = 3        # konservative Schaetzung fuer dt./gemischten Text
CHAT_CTX_RESERVE_TOKENS = 8192  # Puffer fuer System-Prompt + History
CHAT_CTX_QUERY_TTL = 300.0      # Sekunden; Cache fuer API-Query-Ergebnisse
_CHAT_CTX_CACHE: Dict[Tuple[str, str], Tuple[float, Optional[int]]] = {}


def _chat_slot_cfg_for_identifier(cfg: Dict[str, Any], identifier: str) -> Optional[Dict[str, Any]]:
    """Loest einen Chat-Identifier ('local', 'light2', 'strong3', ...) in die
    Slot-Config auf (api_url, model_name, context_length, ...). None wenn unbekannt."""
    m = re.fullmatch(r"([a-z]+)(\d*)", (identifier or "").strip().lower())
    if not m:
        return None
    cat = m.group(1)
    num = int(m.group(2) or 1)
    slot = (cfg.get("model_categories") or {}).get(cat)
    if isinstance(slot, dict):
        return slot
    if isinstance(slot, list) and slot:
        idx = max(0, num - 1)
        if idx < len(slot) and isinstance(slot[idx], dict):
            return slot[idx]
    return None


def _pick_context_tokens(d: Any) -> Optional[int]:
    """Extrahiert eine Context-Laenge (Tokens) aus einem API-Response-Objekt."""
    if not isinstance(d, dict):
        return None
    for k in ("context_length", "max_context_length", "n_ctx", "max_model_len", "ctx_len"):
        v = d.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return int(v)
    return None


async def _fetch_backend_context_tokens(api_url: str, model_name: str, api_key: str) -> Optional[int]:
    """Best-Effort-Query: Context-Fenster (Tokens) des Backend-Modells.

    Probiert der Reihe nach: OpenAI-kompatibles /v1/models (Felder
    context_length/max_context_length/n_ctx/max_model_len), llama.cpp /props
    und Ollama /api/show. Gibt None zurueck, wenn nichts verfuegbar ist —
    dann faellt der Caller auf CHAT_MAX_DOC_CHARS zurueck."""
    if not api_url:
        return None
    base = api_url.strip()
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    base = base.rstrip("/")
    if not base:
        return None
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(4.0, connect=2.0)) as hc:
            # 1) OpenAI-kompatibles /v1/models
            try:
                r = await hc.get(f"{base}/v1/models", headers=headers)
                if r.status_code == 200:
                    data = (r.json() or {}).get("data") or []
                    exact: Optional[int] = None
                    for mdef in data:
                        if not isinstance(mdef, dict):
                            continue
                        mid = str(mdef.get("id") or "")
                        if model_name and mid and (mid == model_name
                                or model_name.endswith("/" + mid)
                                or mid.endswith("/" + model_name)):
                            exact = _pick_context_tokens(mdef)
                            if exact:
                                break
                    if exact:
                        return exact
                    for mdef in data:
                        v = _pick_context_tokens(mdef)
                        if v:
                            return v
            except Exception:
                pass
            # 2) llama.cpp /props
            try:
                r = await hc.get(f"{base}/props", headers=headers)
                if r.status_code == 200:
                    j = r.json() or {}
                    v = (_pick_context_tokens(j)
                         or _pick_context_tokens(j.get("default_generation_settings"))
                         or _pick_context_tokens(j.get("completion")))
                    if v:
                        return v
            except Exception:
                pass
            # 3) Ollama /api/show
            if model_name:
                try:
                    r = await hc.post(f"{base}/api/show", json={"name": model_name}, headers=headers)
                    if r.status_code == 200:
                        j = r.json() or {}
                        v = _pick_context_tokens(j)
                        if not v:
                            mi = j.get("model_info")
                            if isinstance(mi, dict):
                                for k, val in mi.items():
                                    if str(k).endswith(".context_length") and isinstance(val, (int, float)) and val > 0:
                                        v = int(val)
                                        break
                        if v:
                            return v
                except Exception:
                    pass
    except Exception:
        pass
    return None


async def _cached_backend_context_tokens(api_url: str, model_name: str, api_key: str) -> Optional[int]:
    key = (api_url, model_name)
    now = time.time()
    hit = _CHAT_CTX_CACHE.get(key)
    if hit is not None and now - hit[0] < CHAT_CTX_QUERY_TTL:
        return hit[1]
    val = await _fetch_backend_context_tokens(api_url, model_name, api_key)
    _CHAT_CTX_CACHE[key] = (now, val)
    if len(_CHAT_CTX_CACHE) > 64:
        for old_k in sorted(_CHAT_CTX_CACHE, key=lambda k: _CHAT_CTX_CACHE[k][0])[:len(_CHAT_CTX_CACHE) - 64]:
            _CHAT_CTX_CACHE.pop(old_k, None)
    return val


def _chat_doc_char_cap(slot_cfg: Optional[Dict[str, Any]], ctx_tokens: Optional[int]) -> int:
    """Zeichen-Cap fuer Text-Attachments im Chat — dynamisch nach dem
    Context-Fenster des eingestellten Modells.

    Prioritaet: Env CHAT_MAX_DOC_CHARS (Hard-Override) > Config-Feld
    context_length > API-Query-Ergebnis > Fallback CHAT_MAX_DOC_CHARS.
    Fuer System-Prompt, History und Antwort (max_tokens + Puffer) wird
    reserve zurueckgestellt."""
    if os.getenv("CHAT_MAX_DOC_CHARS") is not None:
        return CHAT_MAX_DOC_CHARS
    if not ctx_tokens or ctx_tokens <= 0:
        return CHAT_MAX_DOC_CHARS
    reserve = int((slot_cfg or {}).get("max_tokens") or 0) + CHAT_CTX_RESERVE_TOKENS
    usable = max(1024, ctx_tokens - reserve)
    return max(20000, usable * CHAT_CHARS_PER_TOKEN)


CHAT_MAX_SESSIONS = 500
_CHAT_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_CHAT_CATEGORIES = ("local", "coworker", "light", "strong", "vision")
_TEXT_MIME_EXT = {
    ".txt": "text/plain", ".md": "text/markdown", ".csv": "text/csv",
    ".log": "text/plain", ".py": "text/x-python", ".js": "text/javascript",
    ".ts": "text/typescript", ".json": "application/json", ".yaml": "application/yaml",
    ".yml": "application/yaml", ".toml": "application/toml", ".html": "text/html",
    ".css": "text/css", ".c": "text/x-c", ".cpp": "text/x-c++", ".h": "text/x-c",
    ".rs": "text/rust", ".go": "text/go", ".java": "text/java", ".sql": "text/sql",
    ".xml": "text/xml", ".sh": "text/x-sh", ".ini": "text/plain", ".conf": "text/plain",
}


def _chat_path(chat_id: str) -> Path:
    if not _CHAT_ID_RE.fullmatch(chat_id):
        raise HTTPException(status_code=400, detail="Ungueltige Chat-ID")
    return CHAT_DIR / f"{chat_id}.json"


def _chat_atomic_write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _chat_save(chat: Dict[str, Any]) -> None:
    _chat_atomic_write(_chat_path(chat["id"]), chat)


def _chat_index_load() -> List[Dict[str, Any]]:
    p = CHAT_DIR / "index.json"
    if not p.exists():
        return []
    try:
        idx = json.loads(p.read_text(encoding="utf-8"))
        return [e for e in idx if isinstance(e, dict)] if isinstance(idx, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _chat_index_entry(chat: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": chat["id"],
        "title": chat.get("title") or "Neuer Chat",
        "category": chat.get("category", "local"),
        "slot": chat.get("slot", 0),
        "updated_at": chat.get("updated_at", 0),
    }


def _chat_index_update(entry: Dict[str, Any]) -> None:
    idx = [e for e in _chat_index_load() if e.get("id") != entry["id"]]
    idx.insert(0, entry)
    idx.sort(key=lambda e: e.get("updated_at", 0), reverse=True)
    _chat_atomic_write(CHAT_DIR / "index.json", idx[:CHAT_MAX_SESSIONS])


def _chat_index_remove(chat_id: str) -> None:
    _chat_atomic_write(CHAT_DIR / "index.json",
                       [e for e in _chat_index_load() if e.get("id") != chat_id])


def _chat_load(chat_id: str) -> Dict[str, Any]:
    path = _chat_path(chat_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chat nicht gefunden")
    try:
        chat = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise HTTPException(status_code=500, detail=f"Chat korrupt: {exc}")
    if not isinstance(chat, dict) or "messages" not in chat:
        raise HTTPException(status_code=500, detail="Chat korrupt")
    return chat


def _chat_title_from(text: str) -> str:
    first = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    return (first[:60] + "\u2026") if len(first) > 60 else (first or "Neuer Chat")


def _chat_text_from_parts(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content
                        if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _is_probably_text(raw: bytes) -> bool:
    if not raw:
        return False
    if b"\x00" in raw[:1024]:
        return False
    try:
        raw[:20000].decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


# Fallback fuer Nicht-UTF-8-Bytes: cp1252 (Windows, Westeuropa) deckt die
# Umlaute inkl. Euro und Damion ab, iso-8859-1 ist seine Teilmenge.
_TEXT_FALLBACK_ENCODINGS = ("cp1252", "iso-8859-1")


def _decode_text_bytes(raw: bytes) -> Tuple[str, str]:
    """Dekodiert hochgeladene Textdateien und liefert (text, encoding).

    Windows-/ISO-codierte Dateien (cp1252 bzw. iso-8859-1) wuerden mit
    reinem UTF-8-Decode zu '?' bzw. zu Buchstabensalat wie 'â€œ'; deshalb
    Reihenfolge: UTF-8-BOM -> UTF-8 -> cp1252 -> iso-8859-1.
    """
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace"), "utf-8-sig"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    for enc in _TEXT_FALLBACK_ENCODINGS:
        try:
            return raw.decode(enc, errors="strict"), enc
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("latin-1", errors="replace"), "latin-1"


def _format_doc_chunk(name: str, text: str, enc: str) -> str:
    """Baut den Kontext-Block fuer eine hochgeladene Datei; bei Nicht-UTF-8
    Quellen wird das erkannte Encoding ausgewiesen."""
    label = f"Datei '{name}' ({enc} dekodiert)" if enc != "utf-8" else f"Datei '{name}'"
    return f"{label}:\n```\n{text}\n```"


def _chat_slot_identifier(category: str, slot: int) -> str:
    return category if slot <= 0 else f"{category}{slot + 1}"


# ═══════════════════════════════════════════════════════════════════════
# Chat-Tools — generischer Agent-Loop
# Das Modell bekommt OpenAI-Tool-Definitionen und darf serverseitig Tools
# aufrufen; der Loop fuehrt sie aus und reicht die Ergebnisse zurueck, bis
# das Modell antwortet oder ein Rundenlimit greift. Web-Recherche ist damit
# nur noch eines von vielen Tools — weitere (OpenCode, Shell, Netzwerk)
# lassen sich ueber CHAT_TOOLS registrieren. Jeder Executor ist ein Async-
# Generator, der {'status': ...}-Events fuer Live-Fortschritt liefert und
# am Ende genau ein {'result': str} anhaengt.
# ═══════════════════════════════════════════════════════════════════════

CHAT_TOOL_MAX_ROUNDS = int(os.getenv("CHAT_AGENT_MAX_ROUNDS", "8"))
CHAT_TOOL_RESULT_CAP = int(os.getenv("CHAT_TOOL_RESULT_CAP", str(40_000)))


class ToolContext:
    """Pro-Turn-Kontext, den alle Chat-Tools teilen."""

    def __init__(self, chat_id: str):
        self.chat_id = chat_id
        # OpenCode-Sessions pro Chat: {task_key: ses_ID} — bleibt ueber
        # mehrere Turns erhalten, damit open_code_continue funktioniert.
        self.opencode_sessions: Dict[str, str] = {}
        # Bereits durchgefuehrte Suchanfragen (Dedup).
        self.seen_queries: Set[str] = set()
        # Abbruch: wird vom SSE-Relay gesetzt, wenn der Nutzer Stop drueckt.
        self.abort_event = asyncio.Event()

    @property
    def aborted(self) -> bool:
        return self.abort_event.is_set()


def _tool_cfg(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Tool-Einstellungen aus config.json ('tools'-Sektion), mit Defaults gemischt."""
    saved = (cfg or {}).get("tools") or {}
    out: Dict[str, Any] = {}
    for name, defaults in _DEFAULT_CHAT_TOOLS_CFG.items():
        merged = dict(defaults)
        if isinstance(saved.get(name), dict):
            merged.update({k: v for k, v in saved[name].items()})
        out[name] = merged
    return out


OPENCODE_RUN_TOOL = {
    "type": "function",
    "function": {
        "name": "run_opencode",
        "description": (
            "Startet eine eigenstaendige OpenCode-Agent-Sitzung auf dem Host fuer "
            "Programmieraufgaben: Code schreiben oder aendern, Dateien lesen/schreiben, "
            "Tests ausfuehren, Repositories analysieren, Befehle im Projekt starten. "
            "Das Tool wartet bis die Aufgabe fertig ist und liefert die Ergebnis-Ausgabe "
            "zurueck. Fuer Folgearbeiten am selben Thema open_code_continue mit demselben "
            "task_key nutzen."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Die komplette, selbstverstaendliche Aufgabenstellung f"
                                   "uer den Agenten.",
                },
                "working_dir": {
                    "type": "string",
                    "description": "Optionales Arbeitsverzeichnis des Projekts (absoluter Pfad).",
                },
            },
            "required": ["task"],
        },
    },
}

OPENCODE_CONTINUE_TOOL = {
    "type": "function",
    "function": {
        "name": "open_code_continue",
        "description": (
            "Setzt eine bestehende OpenCode-Sitzung dieses Chats fort — der Agent behaelt "
            "den kompletten Kontext seiner vorherigen Arbeit bei. task_key muss exakt der "
            "Key sein, der beim letzten run_opencode zurueckgemeldet wurde."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task_key": {"type": "string", "description": "Der Key der zu fortsetzenden Sitzung."},
                "message": {"type": "string", "description": "Folgeanweisung an den Agenten."},
            },
            "required": ["task_key", "message"],
        },
    },
}

SHELL_EXEC_TOOL = {
    "type": "function",
    "function": {
        "name": "shell_exec",
        "description": (
            "Fuehrt EINEN einzelnen Shell-Befehl auf dem Host aus und liefert stdout/stderr "
            "sowie Exit-Code zurueck. Bevorzugt read-only Befehle (ls, cat, git log/status/diff, "
            "curl -I, systemctl status, df …). Destruktive oder systemkritische Befehle werden "
            "abgelehnt. Fuer mehrstufige Programmieraufgaben stattdessen run_opencode nutzen."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Der einzelne Befehl (eine Zeile, ohne Newlines)."},
                "working_dir": {"type": "string", "description": "Optionales Arbeitsverzeichnis."},
            },
            "required": ["command"],
        },
    },
}

NET_PING_TOOL = {
    "type": "function",
    "function": {
        "name": "net_ping",
        "description": "Prueft per ICMP-Ping, ob ein Rechner im Netzwerk erreichbar ist.",
        "parameters": {
            "type": "object",
            "properties": {
                "host": {"type": "string", "description": "Hostname oder IP des Ziels."},
            },
            "required": ["host"],
        },
    },
}

NET_PORTS_TOOL = {
    "type": "function",
    "function": {
        "name": "net_ports",
        "description": (
            "Prueft TCP-Ports auf LAN-Geraeten (welche Dienste laufen/erreichbar sind) und "
            "gibt pro Port offen/geschlossen zurueck."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "hosts": {
                    "type": "array", "items": {"type": "string"}, "maxItems": 5,
                    "description": "Hostnamen/IPs der Ziele (max. 5).",
                },
                "ports": {
                    "type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 65535},
                    "maxItems": 12,
                    "description": "Zu pruefende Ports (max. 12).",
                },
            },
            "required": ["hosts", "ports"],
        },
    },
}


async def _stream_cmd(cmd: List[str], cwd: Optional[str], timeout_s: int,
                      prefix: str, ctx: ToolContext, sink: Dict[str, Any]):
    """Fuehrt einen Prozess aus; yields {'status': ...}-Events fuer jede neue
    stdout-Zeile. Am Ende werden sink['output'], sink['rc'] und sink['timed_out'] gesetzt."""
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        cwd=cwd, start_new_session=True,
    )
    chunks: List[str] = []
    buf = ""
    deadline = time.monotonic() + max(timeout_s, 5)
    timed_out = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or ctx.aborted:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass
            break
        try:
            raw = await asyncio.wait_for(proc.stdout.read(4096), timeout=min(remaining, 25))
        except asyncio.TimeoutError:
            yield {"status": f"{prefix}: laeuft…"}
            continue
        if not raw:
            break
        text = raw.decode("utf-8", errors="replace")
        chunks.append(text)
        buf += text
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            line = line.strip()
            if line:
                yield {"status": f"{prefix} — {line[-280:]}"}
    rc: Optional[int] = None
    for _ in range(50):
        try:
            rc = await asyncio.wait_for(proc.wait(), timeout=1.0)
            break
        except asyncio.TimeoutError:
            if timed_out:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
                break
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        rc = -9
    output = "".join(chunks) + buf
    sink["output"] = output[:CHAT_TOOL_RESULT_CAP * 3]
    sink["rc"] = rc
    sink["timed_out"] = timed_out


def _tail_lines(text: str, n: int) -> str:
    lines = (text or "").strip().splitlines()
    return "\n".join(lines[-n:])


# ── Tool-Executors ───────────────────────────────────────────────────────

async def _tool_web_search(ctx: ToolContext, args: Dict[str, Any]):
    query = str(args.get("query") or "").strip()
    if not query:
        yield {"result": "Keine Suchanfrage angegeben."}
        return
    if query in ctx.seen_queries:
        yield {"result": ("Diese Anfrage wurde bereits durchgefuehrt. Nutze die bisherigen "
                          "Ergebnisse oder eine andere Suchanfrage.")}
        return
    ctx.seen_queries.add(query)
    yield {"status": f"Websuche: {query[:80]}"}
    try:
        results = await _web_search(query)
    except Exception as exc:
        yield {"result": f"Suche fehlgeschlagen: {exc}"}
        return
    if results:
        parts = [f"{i}. {res['title']}\n   URL: {res['url']}\n   {res['snippet']}"
                 for i, res in enumerate(results, 1)]
        yield {"result": "Suchergebnisse:\n" + "\n\n".join(parts)}
    else:
        yield {"result": "Keine Treffer fuer diese Suchanfrage."}


_OPENCODE_KEY_RE = re.compile(r"\W+")


def _opencode_task_key(task: str) -> str:
    key = _OPENCODE_KEY_RE.sub("_", task.lower())[:48].strip("_")
    return key or "aufgabe"


def _opencode_cwd(working_dir: str, cfg: Dict[str, Any]) -> Optional[str]:
    wd = os.path.expanduser(str(working_dir or cfg.get("default_working_dir") or ""))
    return wd if wd and Path(wd).is_dir() else None


async def _run_opencode_cmd(cfg: Dict[str, Any], cmd_args: List[str], cwd: Optional[str],
                            label: str, session_key: str, ctx: ToolContext):
    """Gemeinsamer Kuerper fuer run/continue: streamt den Prozess live als
    Status-Events, merkt die OpenCode-Session-ID unter session_key und liefert
    das formatierte Ergebnis."""
    binary = str(cfg.get("binary") or "")
    timeout_s = int(cfg.get("timeout_seconds") or 900)
    full_cmd = [binary] + cmd_args
    t0 = time.monotonic()
    sink: Dict[str, Any] = {}
    try:
        async for ev in _stream_cmd(full_cmd, cwd, timeout_s, label, ctx, sink):
            yield ev
    except FileNotFoundError:
        yield {"result": f"Fehler: OpenCode-Binary nicht gefunden unter '{binary}'. "
                         "Pfad in den WebUI-Einstellungen (tools.opencode_run.binary) pruefen."}
        return
    except Exception as exc:
        yield {"result": f"Fehler bei {label}: {exc}"}
        return
    out = (sink.get("output") or "").strip()
    rc = sink.get("rc")
    dur = int(time.monotonic() - t0)
    # Session-ID ernten — open_code_continue braucht sie fuer Folgeturns.
    m = re.search(r"(ses_[A-Za-z0-9]+)", out)
    if m:
        ctx.opencode_sessions[session_key] = m.group(1)
    tail = _tail_lines(out, 60)
    head = out.splitlines()[0][:200] if out else ""
    key_note = f"\ntask_key: {session_key}" if not sink.get("timed_out") else ""
    if rc == 0:
        result = (f"OpenCode fertig nach {dur}s.\nErste Zeile: {head}\n\n"
                  f"Ausgabe/Antwort:\n{tail}{key_note}")
    elif sink.get("timed_out"):
        result = (f"OpenCode lief ueber das Timeout ({timeout_s}s) hinaus bzw. wurde abgebrochen. "
                 f"Bisherige Ausgabe:\n{tail}")
    else:
        result = f"OpenCode endete mit Exit-Code {rc}.\nAusgabe:\n{tail}"
    yield {"result": result}


async def _tool_opencode_run(ctx: ToolContext, args: Dict[str, Any]):
    task = str(args.get("task") or "").strip()[:8000]
    if not task:
        yield {"result": "Keine Aufgabe angegeben."}
        return
    cfg = _tool_cfg()["opencode_run"]
    key = _opencode_task_key(task)
    cmd_args = ["run", "--auto"]
    sid = ctx.opencode_sessions.get(key)
    if sid:
        cmd_args += ["-s", sid]
    cmd_args.append(task)
    cwd = _opencode_cwd(str(args.get("working_dir") or ""), cfg)
    async for ev in _run_opencode_cmd(cfg, cmd_args, cwd, f"OpenCode [{key}]", key, ctx):
        yield ev


async def _tool_open_code_continue(ctx: ToolContext, args: Dict[str, Any]):
    key = re.sub(r"\W+", "_", str(args.get("task_key") or "").lower())[:48].strip("_")
    message = str(args.get("message") or "").strip()[:8000]
    if not key or not message:
        yield {"result": "task_key und message sind erforderlich."}
        return
    sid = ctx.opencode_sessions.get(key)
    if not sid:
        known = ", ".join(sorted(ctx.opencode_sessions)) or "(keine)"
        yield {"result": f"Keine OpenCode-Sitzung mit dem Key '{key}' bekannt. Bekannte Keys: {known}."}
        return
    cfg = _tool_cfg()["opencode_run"]
    async for ev in _run_opencode_cmd(cfg, ["run", "--auto", "-s", sid, message],
                                      _opencode_cwd("", cfg),
                                      f"OpenCode [{key}] (Fortsetzung)", key, ctx):
        yield ev


_SHELL_BLOCKED_COMMANDS = {
    "rm", "rmdir", "dd", "mkfs", "fdisk", "parted", "shutdown", "reboot",
    "halt", "poweroff", "init", "systemctl", "service", "useradd", "userdel",
    "passwd", "chmod", "chown", "mount", "umount", "iptables", "ufw",
    "killall", "pkill", "mv", "ln", "tee", "truncate", "shred", "wipefs",
}


def _shell_check(cmdline: str) -> Optional[str]:
    """Liefert einen Ablehnungsgrund oder None, wenn der Befehl erlaubt ist."""
    s = cmdline.strip()
    if "\n" in s or "\r" in s:
        return "Nur einzelne Zeilen ohne Newlines werden ausgefuehrt."
    try:
        tokens = shlex.split(s)
    except ValueError as exc:
        return f"Befehl konnte nicht geparst werden: {exc}"
    if not tokens:
        return "Leerer Befehl."
    head = Path(tokens[0]).name
    if head in _SHELL_BLOCKED_COMMANDS:
        return f"'{head}' ist aus Sicherheitsgruenden blockiert."
    # Pipeline-/Subshell-Teile ebenfalls pruefen.
    rest = re.findall(r"[|;&]\s*([A-Za-z_][\w.-]*)", s)
    bad = [t for t in rest if t in _SHELL_BLOCKED_COMMANDS]
    if bad:
        return f"Geblockte Befehle im Kommando: {', '.join(bad)}."
    return None


async def _tool_shell_exec(ctx: ToolContext, args: Dict[str, Any]):
    cmdline = str(args.get("command") or "").strip()[:2000]
    reason = _shell_check(cmdline) if cmdline else "Kein Befehl angegeben."
    if reason:
        yield {"result": f"Befehl abgelehnt: {reason}"}
        return
    cfg = _tool_cfg()["shell_exec"]
    wd_arg = os.path.expanduser(str(args.get("working_dir") or ""))
    cwd = wd_arg if wd_arg and Path(wd_arg).is_dir() else None
    sink: Dict[str, Any] = {}
    label = f"Shell: {cmdline[:120]}"
    try:
        async for ev in _stream_cmd(["/bin/sh", "-c", cmdline], cwd,
                                    int(cfg.get("timeout_seconds") or 180), "Shell", ctx, sink):
            yield ev
    except Exception as exc:
        yield {"result": f"Fehler bei Shell-Ausfuehrung: {exc}"}
        return
    out = (sink.get("output") or "").rstrip()
    rc = sink.get("rc")
    tail = _tail_lines(out, 60) or "(keine Ausgabe)"
    status_note = " bzw. wurde abgebrochen" if sink.get("timed_out") else ""
    yield {"result": f"Exit-Code: {rc}{status_note}\n\nAusgabe:\n{tail}"}


async def _probe_port(host: str, port: int) -> bool:
    def _connect():
        with socket.create_connection((host, port), timeout=1.5):
            pass

    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, _connect)
        return True
    except OSError:
        return False


async def _tool_net_ping(ctx: ToolContext, args: Dict[str, Any]):
    host = str(args.get("host") or "").strip()
    if not host:
        yield {"result": "Kein Host angegeben."}
        return
    ping_bin = shutil.which("ping")
    if not ping_bin:
        yield {"result": "'ping' ist auf diesem System nicht verfuegbar — nutze net_ports mit einem bekannten Port."}
        return
    sink: Dict[str, Any] = {}
    try:
        async for ev in _stream_cmd([ping_bin, "-c", "3", "-W", "2", host], None, 15,
                                    f"Ping {host}", ctx, sink):
            yield ev
    except Exception as exc:
        yield {"result": f"Ping fehlgeschlagen: {exc}"}
        return
    out = (sink.get("output") or "").strip()
    m = re.search(r"(\d+(?:\.\d+)?)% packet loss", out)
    loss = m.group(1) if m else "?"
    tmo = re.search(r"time=(\d+\.?\d*) ms", out)
    rtt = f"{tmo.group(1)} ms" if tmo else ""
    if sink.get("rc") == 0 and float(loss.replace(",", ".")) < 100:
        yield {"result": f"{host} erreichbar ({loss}% Packetverlust, RTT ~{rtt})."}
    elif sink.get("rc") == 0:
        yield {"result": f"{host} NICHT erreichbar (100% Packetverlust)."}
    else:
        yield {"result": f"Ping nach '{host}' fehlgeschlagen:\n{_tail_lines(out, 8)}"}


async def _tool_net_ports(ctx: ToolContext, args: Dict[str, Any]):
    hosts_raw = args.get("hosts") or []
    ports_raw = args.get("ports") or []
    hosts = [str(h).strip()[:64] for h in hosts_raw][:5] if isinstance(hosts_raw, list) else []
    ports: List[int] = []
    if isinstance(ports_raw, list):
        for p in ports_raw[:12]:
            try:
                ip_ = int(p)
            except (TypeError, ValueError):
                continue
            if 1 <= ip_ <= 65535:
                ports.append(ip_)
    if not hosts or not ports:
        yield {"result": "hosts und ports sind erforderlich (max. 5 Hosts, max. 12 Ports)."}
        return
    probes = [(h, p) for h in hosts for p in ports]
    results = await asyncio.gather(*[_probe_port(h, p) for h, p in probes])
    open_pairs = [(h, p) for (h, p), ok in zip(probes, results) if ok]
    if not open_pairs:
        yield {"result": f"Keine offenen Ports gefunden.\nGeprueft: {len(results)} Kombinationen."}
        return
    by_host: Dict[str, List[int]] = {}
    for h, p in open_pairs:
        by_host.setdefault(h, []).append(p)
    lines = ["Offene Ports:"]
    for h in sorted(by_host):
        lines.append("- " + h + ": " + ", ".join(str(p) + "/tcp" for p in sorted(set(by_host[h]))))
    closed_count = len(results) - len(open_pairs)
    lines.append("")
    lines.append(f"Geprueft: {len(results)} Kombinationen, davon {closed_count} geschlossen.")
    yield {"result": "\n".join(lines)}



WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Sucht das Web (Bing, Fallback DuckDuckGo) nach aktuellen Informationen. "
            "Gibt eine Liste von Treffern mit Titel, URL und Kurzbeschreibung zurueck. "
            "Nutze dieses Tool fuer Fakten, aktuelle Ereignisse und Quellen, die du zitieren sollst."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Die Suchanfrage (kurz und praezise).",
                }
            },
            "required": ["query"],
        },
    },
}

def _bing_real_url(href: str) -> str:
    """Entpackt Bing-Redirect-Links (bing.com/ck/a?...u=<base64>) zur echten URL."""
    import urllib.parse
    import base64
    href = (href or "").strip().replace("&amp;", "&")
    if "bing.com/ck/a" in href:
        try:
            q = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            u = q.get("u", [""])[0]
            if u:
                body = u[2:] if u.startswith("a1") else u
                pad = body + "=" * (-len(body) % 4)
                return base64.b64decode(pad).decode("utf-8", "replace")
        except Exception:
            pass
    return href

def _ddg_real_url(href: str) -> str:
    """Entpackt DuckDuckGo-Redirect-Links (//duckduckgo.com/l/?uddg=...) zur echten URL."""
    import urllib.parse
    href = (href or "").strip()
    if href.startswith("//"):
        href = "https:" + href
    if "duckduckgo.com/l/" in href or "uddg=" in href:
        try:
            q = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            if "uddg" in q:
                return q["uddg"][0]
        except Exception:
            pass
    return href

async def _web_search_bing(query: str, max_results: int) -> List[Dict[str, str]]:
    """Bing-HTML-Suche (Primärquelle)."""
    headers = {"User-Agent": _DDG_UA}
    async with httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=10.0), follow_redirects=True) as hc:
        r = await hc.get("https://www.bing.com/search", params={"q": query}, headers=headers)
        r.raise_for_status()
        html = r.text
    blocks = re.findall(r'<li class="b_algo".*?</li>', html, re.S)
    results: List[Dict[str, str]] = []
    for b in blocks[:max_results]:
        m = re.search(r'<h2>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', b, re.S)
        if not m:
            continue
        s = re.search(r'<p[^>]*>(.*?)</p>', b, re.S)
        results.append({
            "title": _strip_html(m.group(2)),
            "url": _bing_real_url(m.group(1)),
            "snippet": _strip_html(s.group(1)) if s else "",
        })
    return results

async def _web_search_ddg(query: str, max_results: int) -> List[Dict[str, str]]:
    """DuckDuckGo-HTML-Suche (Fallback)."""
    headers = {"User-Agent": _DDG_UA}
    async with httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=10.0), follow_redirects=True) as hc:
        r = await hc.get("https://html.duckduckgo.com/html/", params={"q": query}, headers=headers)
        r.raise_for_status()
        html = r.text
    anchors = re.findall(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, re.S)
    snippets = re.findall(r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>', html, re.S)
    results: List[Dict[str, str]] = []
    for i, (href, title) in enumerate(anchors[:max_results]):
        snippet = _strip_html(snippets[i]) if i < len(snippets) else ""
        results.append({
            "title": _strip_html(title),
            "url": _ddg_real_url(href),
            "snippet": snippet,
        })
    return results

async def _web_search(query: str, max_results: int = 8) -> List[Dict[str, str]]:
    """Web-Suche: Bing als Primärquelle, DuckDuckGo als Fallback. Liefert [{title, url, snippet}]."""
    errors: List[str] = []
    for engine in (_web_search_bing, _web_search_ddg):
        try:
            results = await engine(query, max_results)
            if results:
                return results
            errors.append(f"{engine.__name__}: keine Treffer")
        except Exception as exc:
            errors.append(f"{engine.__name__}: {exc}")
    raise RuntimeError("; ".join(errors) or "Suche fehlgeschlagen")

# ── Registry & Agent-Loop ────────────────────────────────────────────────

CHAT_TOOLS: Dict[str, Dict[str, Any]] = {
    "web_search": {
        "definition": WEB_SEARCH_TOOL,
        "hint": "web_search(query) — Websuche mit Quellen",
        "executor": _tool_web_search,
    },
    "opencode_run": {
        "definition": OPENCODE_RUN_TOOL,
        "hint": ("run_opencode(task[, working_dir]) — delegiert komplette Programmier-/Datei-"
                 "Aufgaben an einen eigenstaendigen OpenCode-Agenten"),
        "executor": _tool_opencode_run,
    },
    "open_code_continue": {
        "definition": OPENCODE_CONTINUE_TOOL,
        "hint": "open_code_continue(task_key, message) — setzt eine bestehende OpenCode-Sitzung fort",
        "executor": _tool_open_code_continue,
    },
    "shell_exec": {
        "definition": SHELL_EXEC_TOOL,
        "hint": "shell_exec(command[, working_dir]) — ein einzelner lokaler Shell-Befehl",
        "executor": _tool_shell_exec,
    },
    "net_ping": {
        "definition": NET_PING_TOOL,
        "hint": "net_ping(host) — ICMP-Erreichbarkeitspruefung",
        "executor": _tool_net_ping,
    },
    "net_ports": {
        "definition": NET_PORTS_TOOL,
        "hint": "net_ports(hosts, ports) — TCP-Portscan auf LAN-Geraeten (read-only)",
        "executor": _tool_net_ports,
    },
}


def _chat_tool_system_hint(enabled_names: List[str], cfg: Dict[str, Any]) -> str:
    tool_lines = [f"- {CHAT_TOOLS[n]['hint']}" for n in enabled_names if n in CHAT_TOOLS]
    return (
        "Du kannst serverseitig Tools aufrufen — sie werden direkt auf dem Host ausgef"
        "uehrt und ihre Ergebnisse kommen zu dir zurueck.\n"
        + "\n".join(tool_lines) + "\n\nRegeln:\n"
        "- Waehle das einfachste passende Tool. Fuer mehrstufige Programmieraufgaben IMMER "
        "run_opencode statt shell_exec nutzen; shell_exec nur fuer schnelle Einzelbefehle.\n"
        "- Bei Folgefragen oder Nachbesserungen zum selben Thema: open_code_continue mit dem "
        "genannten task_key (der Agent behaelt dann seinen Kontext).\n"
        f"- Fuehre maximal {max(CHAT_TOOL_MAX_ROUNDS - 1, 2)} Tool-Schritte durch, dann antworte "
        "zusammenfassend in Text OHNE weitere Tool-Calls.\n"
        "- Antworte auf Deutsch und erwahne kurz, was du ausgefuehrt hast."
    )


def _chat_fg_cfg(fg_tokens: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Fremdzeichen-Guard-Konfiguration fuer den Chat-Modul-Loop.

    Werte kommen aus den WebUI-Einstellungen (fg_tokens); fuehlt sich
    etwas wird auf den Proxy-Wert des lebenden Moduls zurueckgefallen.
    """
    mod = _resolve_live_proxy_module()
    def _pick(key: str, fallback: Any) -> Any:
        v = (fg_tokens or {}).get(key)
        return fallback if v is None else v
    return {
        "enabled": bool(_pick("foreign_char_guard_enabled",
                              getattr(mod, "FOREIGN_CHAR_GUARD_ENABLED", True))),
        "min": int(_pick("foreign_char_guard_min",
                         getattr(mod, "FOREIGN_CHAR_GUARD_MIN", 8))),
        "ratio": float(_pick("foreign_char_guard_ratio",
                             getattr(mod, "FOREIGN_CHAR_GUARD_RATIO", 0.6))),
        "window": int(_pick("foreign_char_guard_window",
                            getattr(mod, "FOREIGN_CHAR_GUARD_WINDOW", 240))),
        "max_retries": int(_pick("foreign_char_guard_max_retries",
                                  getattr(mod, "FOREIGN_CHAR_GUARD_MAX_RETRIES", 1))),
        "word_min": int(_pick("foreign_char_guard_word_min",
                               getattr(mod, "FOREIGN_CHAR_GUARD_WORD_MIN", 2))),
        "standalone": bool(_pick("foreign_char_guard_standalone",
                                 getattr(mod, "FOREIGN_CHAR_GUARD_STANDALONE", True))),
        "note": str(_pick("foreign_char_guard_note",
                          getattr(mod, "FOREIGN_CHAR_GUARD_NOTE", "")) or ""),
    }


def _chat_foreign_heavy(text: str, fg: Dict[str, Any]) -> str:
    """True-Fall des Guards: ueberwiegend Fremdschrift im Text?

    Liefert den erkannten fremden Ausschnitt (fuer den Hinweis-Text) oder
    "". Gleiche Semantik wie der Proxy-Guard (Mindestanzahl + Anteil)."""
    if not fg.get("enabled") or not text:
        return ""
    window = max(1, int(fg.get("window", 240)))
    probe = text[-window:]
    import re as _re
    foreign_re = _re.compile(
        "[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
        "\u3040-\u30ff\uac00-\ud7af]")
    foreign_punct = _re.compile("[\u3000-\u303f]")
    chars = [ch for ch in probe
             if not foreign_punct.match(ch) and not ch.isspace()]
    if not chars:
        return ""
    fc = sum(1 for ch in chars if foreign_re.match(ch))
    min_need = max(1, int(fg.get("min", 8)))
    if fc < min_need:
        return ""
    if fc / len(chars) < float(fg.get("ratio", 0.6)):
        return ""
    best_len = best_start = -1
    cur_len = cur_start = -1
    for i, ch in enumerate(probe):
        if foreign_re.match(ch):
            if cur_len < 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
        else:
            cur_len = -1
    if best_len < max(4, min_need // 2):
        return ""
    return probe[best_start:best_start + best_len]


def _chat_foreign_scan(content_parts: List[str], fg: Dict[str, Any]) -> Tuple[bool, str, int]:
    """Sucht den laengsten fremden Lauf im bereits gesendeten Text.

    Liefert (Treffer, Ausschnitt, absoluteStartposition). Wird beim
    Restart benutzt, um zu bestimmen, wie viele bereits gestreamte
    Chunks zurueckgerissen werden muessen."""
    text = "".join(content_parts)
    snippet = _chat_foreign_heavy(text, fg)
    if not snippet:
        return (False, "", -1)
    pos = text.rfind(snippet)
    return (True, snippet, pos if pos >= 0 else -1)


def _chat_word_scrubber(fg: Dict[str, Any]):
    """Fremdwort-Scrubber (aus dem Proxy-Modul) fuer den Chat-Stream.

    Gibt None zurueck, wenn die Wort-Bereinigung aus ist. Der Scrubber
    entfernt kurze an lateinischen Text geklebte CJK-Ausrutscher und
    haelt dafuer die letzten Zeichen zurueck (finalize() am Rundenende).
    """
    try:
        wm = int(fg.get("word_min", 0) or 0)
    except (TypeError, ValueError):
        wm = 0
    if wm <= 0 or not fg.get("enabled", True):
        return None
    mod = _resolve_live_proxy_module()
    scrub_cls = getattr(mod, "_ForeignWordScrubber", None)
    if scrub_cls is None:
        return None
    return scrub_cls(word_min=wm, standalone=bool(fg.get("standalone", True)))


def _chat_foreign_hint_text(snippet: str, fg: Dict[str, Any]) -> str:
    """Hinweis-Nachricht fuer den Chat-Fremdzeichen-Guard."""
    note = str(fg.get("note") or "").strip()
    if not note:
        note = ("Deine letzte Antwort enthaelt uebermaessig chinesische/"
                "japanische/koreanische Schriftzeichen ({snippet}). "
                "Antworte ausschliesslich auf Deutsch — kein CJK-Text.")
    try:
        return note.format(snippet=snippet)
    except Exception:
        return note.replace("{snippet}", snippet)


async def _chat_agent_loop(api_messages: List[Dict[str, Any]], url: str,
                           headers: Dict[str, str], model: str, chat: Dict[str, Any],
                           fg_tokens: Optional[Dict[str, Any]] = None):
    """Generischer Chat-Agenten-Loop mit LIVE-Streaming: jede Runde streamt der
    Proxy token-fuer-token durch ({'content': ...}/{'reasoning': ...}), waehrend
    tool_calls parallel akkumuliert werden. Am Rundenende werden ausfuehrbare
    Tool-Calls serverseitig ausgefuehrt; ihre Ergebnisse kommen als role:"tool"-
    Nachrichten zurueck und es geht eine Runde weiter — bis das Modell antwortet
    oder CHAT_TOOL_MAX_ROUNDS greift. Yields SSE-Events: {'status', 'content',
    'reasoning', 'error'}.

    `fg_tokens`: Fremdzeichen-Guard-Einstellungen (WebUI-Ebene). Enthaelt
    eine Runde uebermaessig CJK-Zeichen, wird der Turn intern abgebrochen,
    der fremde Anhang verworfen und die Runde mit einem Sprach-Hinweis neu
    gestartet — bereits gestreamte Fremdzeichen-Chunks werden vor dem
    Weiterstellen zurueckgerissen (Event-Rewind)."""
    ctx = ToolContext(str(chat.get("id") or ""))
    stored_sessions = chat.get("opencode_sessions") or {}
    if isinstance(stored_sessions, dict):
        for k, v in stored_sessions.items():
            if isinstance(v, str) and v.startswith("ses_"):
                ctx.opencode_sessions[k] = v

    cfg = _tool_cfg(_load_config())
    tools: List[Dict[str, Any]] = []
    enabled: List[str] = []
    for name, entry in CHAT_TOOLS.items():
        if cfg.get(name, {}).get("enabled"):
            tools.append(entry["definition"])
            enabled.append(name)

    # api_messages enthaelt den kompletten Verlauf bis zur aktuellen User-Nachricht;
    # der Loop haengt assistant/tool-Runden nur lokal an und persistiert am Ende
    # ausschliesslich die finale Antwort (wie bisher im Streaming-Pfad).
    messages: List[Dict[str, Any]] = [dict(m) for m in api_messages]

    hint = _chat_tool_system_hint(enabled, cfg)
    if any(m.get("role") == "system" for m in messages):
        for m in messages:
            if m.get("role") == "system":
                m["content"] = f"{m.get('content', '')}\n\n{hint}".strip()
                break
    else:
        messages.insert(0, {"role": "system", "content": hint})

    # Fremdzeichen-Guard (Chat-Modul): Restarts pro Turn und die
    # Konfiguration aus den WebUI-Einstellungen (fg_tokens).
    fg_cfg = _chat_fg_cfg(fg_tokens)
    fg_restarts_left = int(fg_cfg.get("max_retries", 1)) if fg_cfg.get("enabled") else 0

    async with httpx.AsyncClient(timeout=httpx.Timeout(1800.0, connect=15.0)) as hc:
        try:
            final_content = ""
            round_no = 0
            while round_no < CHAT_TOOL_MAX_ROUNDS + max(0, int(fg_cfg.get("max_retries", 1))):
                round_no += 1
                payload = {"model": model, "messages": messages, "stream": True,
                           "tools": tools, "tool_choice": "auto"}
                content_parts: List[str] = []
                reasoning_parts: List[str] = []
                tc_acc: Dict[int, Dict[str, Any]] = {}  # index → {id,name,args}
                try:
                    async with hc.stream("POST", url, json=payload, headers=headers) as r:
                        if r.status_code != 200:
                            err = (await r.aread()).decode("utf-8", errors="replace")[:400]
                            yield {"error": f"Backend HTTP {r.status_code}: {err}"}
                            return
                        buf = ""
                        # Fremdzeichen-Guard: pro weitergeleitetem Content-
                        # Chunk wird die Offset-Grenze mitgezaehlt. Bei
                        # einem Treffer wird der fremde Lauf verworfen und
                        # ein Rewind-Event mit der Anzahl zurueckzurissender
                        # Chunks gesendet.
                        yields_round: int = 0
                        chunk_ends: List[int] = []
                        foreign_restart = False
                        foreign_snippet = ""
                        foreign_run_start = -1
                        done_round = False
                        # Rohtext (ungekuerzt) fuer die Erkennung: der
                        # Scrubber haelt Zeichen zurueck, die muessen aber
                        # mitgeprueft werden.
                        raw_tail = ""
                        _fg_window = max(1, int(fg_cfg.get("window", 240)))
                        # Entfernt kurze CJK-Ausrutscher mitten im Wort
                        # (z. B. "叙事information"), bevor sie zum Client
                        # gehen; haelt dafuer die letzten Zeichen zurueck.
                        round_scrub = _chat_word_scrubber(fg_cfg)
                        async for raw_bytes in r.aiter_raw():
                            buf += raw_bytes.decode("utf-8", errors="replace")
                            while "\n" in buf:
                                line, buf = buf.split("\n", 1)
                                line = line.strip()
                                if not line.startswith("data:"):
                                    continue
                                data_s = line[5:].strip()
                                if data_s == "[DONE]":
                                    done_round = True
                                    break
                                try:
                                    chunk = json.loads(data_s)
                                except json.JSONDecodeError:
                                    continue
                                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                                c = delta.get("content")
                                rc = delta.get("reasoning_content")
                                if isinstance(c, str) and c:
                                    raw_tail = (raw_tail + c)[-_fg_window:]
                                    emit = (round_scrub.feed(c)
                                            if round_scrub is not None else c)
                                    if emit:
                                        content_parts.append(emit)
                                        yields_round += 1
                                        chunk_ends.append(
                                            sum(len(x) for x in content_parts))
                                    if fg_cfg.get("enabled") and fg_restarts_left > 0:
                                        _snap = _chat_foreign_heavy(raw_tail, fg_cfg)
                                        if _snap:
                                            foreign_restart = True
                                            foreign_snippet = _snap
                                            break
                                    if emit:
                                        yield {"content": emit}
                                elif isinstance(rc, str) and rc:
                                    reasoning_parts.append(rc)
                                    yield {"reasoning": rc}
                                for tcd in delta.get("tool_calls") or []:
                                    idx = int(tcd.get("index") or 0)
                                    acc = tc_acc.setdefault(idx, {"id": "", "name": "", "args": ""})
                                    cid = tcd.get("id")
                                    if cid:
                                        acc["id"] = cid
                                    fn = tcd.get("function") or {}
                                    if fn.get("name"):
                                        acc["name"] += fn["name"]
                                    if fn.get("arguments"):
                                        acc["args"] += fn["arguments"]
                            if foreign_restart or done_round:
                                break
                        # Rest des Scrubbers nachliefern (Hold-Back), sofern
                        # die Runde nicht ohnehin verworfen wird.
                        if not foreign_restart and round_scrub is not None:
                            _tail = round_scrub.finalize()
                            if _tail:
                                content_parts.append(_tail)
                                yields_round += 1
                                chunk_ends.append(
                                    sum(len(x) for x in content_parts))
                                yield {"content": _tail}
                except Exception as exc:
                    _log(f"Chat-Agent Stream-Fehler (Runde {round_no + 1}): {exc}")
                    yield {"error": str(exc)}
                    return

                if foreign_restart:
                    # Wie viel wurde bereits gesendet? Nur das, was der
                    # Nutzer schon sieht, muss zurueckgerissen werden.
                    fg_restarts_left -= 1
                    window = int(fg_cfg.get("window", 240))
                    _hit_sent, _snap_sent, _rs_sent = _chat_foreign_scan(
                        content_parts, fg_cfg)
                    if _hit_sent:
                        keep_n = len([e for e in chunk_ends if e <= _rs_sent])
                    else:
                        keep_n = yields_round
                    keep_text = "".join(content_parts[:keep_n])
                    if len(keep_text) > window:
                        keep_text = keep_text[-window:]
                    content_parts[:] = [keep_text] if keep_text else []
                    if keep_n < yields_round:
                        yield {"rewind": yields_round - keep_n}
                    yield {"status": "Fremdzeichen erkannt — Antwort wird neu formuliert…"}
                    messages.append({
                        "role": "user",
                        "content": _chat_foreign_hint_text(foreign_snippet, fg_cfg)})
                    _log(f"Chat Fremdzeichen-Guard: {foreign_snippet!r} — "
                         f"Rewind {yields_round - keep_n} Chunks, Restart "
                         f"(verbleibend {fg_restarts_left})")
                    continue

                tool_calls = [{"id": v["id"], "type": "function",
                               "function": {"name": v["name"], "arguments": v["args"]}}
                              for _, v in sorted(tc_acc.items()) if v["name"]]
                # Keine Tool-Calls → finale Antwort erreicht. Restarts
                # koennten erschoepft sein: letzten fremden Lauf noch
                # hersausschneiden, damit nichts Fremdes persistiert wird.
                if not tool_calls:
                    if fg_cfg.get("enabled") and fg_restarts_left <= 0:
                        _hit, _snap, _rs = _chat_foreign_scan(
                            content_parts, fg_cfg)
                        if _hit:
                            _acc = 0
                            _keep = []
                            for _part in content_parts:
                                if _acc + len(_part) > _rs:
                                    break
                                _keep.append(_part)
                                _acc += len(_part)
                            _kt = "".join(_keep)
                            content_parts[:] = (
                                [_kt[-int(fg_cfg.get("window", 240)):]]
                                if _kt else [])
                    final_content = "".join(content_parts)
                    if not final_content.strip():
                        yield {"error": "Modell hat ohne Text und ohne Tool-Calls geantwortet."}
                    return

                messages.append({
                    "role": "assistant",
                    "content": "".join(content_parts),
                    "tool_calls": tool_calls,
                })
                for idx, tc in enumerate(tool_calls):
                    fn_name = str((tc.get("function") or {}).get("name") or "")
                    try:
                        args = json.loads((tc.get("function") or {}).get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    call_id = tc.get("id") or f"call_{round_no}_{idx}"
                    entry = next((e for n, e in CHAT_TOOLS.items()
                                  if e["definition"]["function"]["name"] == fn_name), None)
                    result_text: Optional[str] = None
                    if ctx.aborted:
                        result_text = ("Der Nutzer hat den Lauf abgebrochen — beende die Arbeit "
                                       "und fasse kurz zusammen.")
                    elif entry is None:
                        available = ", ".join(t["function"]["name"] for t in tools)
                        result_text = f"Unbekanntes Tool: '{fn_name}'. Verfuegbar sind: {available}."
                    else:
                        async for ev in entry["executor"](ctx, args):
                            if "result" in ev:
                                result_text = str(ev["result"])[:CHAT_TOOL_RESULT_CAP]
                            elif "status" in ev:
                                yield ev
                        if result_text is None:
                            result_text = "(Tool lieferte kein Ergebnis)"
                    messages.append({"role": "tool", "tool_call_id": call_id,
                                     "content": result_text})
            # Rundenlimit erreicht: zwingend finale Antwort OHNE Tools (gestreamt).
            yield {"status": "Agent: Rundenlimit erreicht, fasse zusammen…"}
            messages.append({"role": "user", "content": (
                "Du hast jetzt genug gearbeitet. Fasse das bisherige Ergebnis zusammen und "
                "antworte direkt auf Deutsch OHNE weitere Tool-Calls."
            )})
            payload = {"model": model, "messages": messages, "stream": True}
            # Auch die Final-Fassung bekommt den Fremdzeichen-Guard: bis zu
            # 2 interne Restarts mit Sprach-Hinweis.
            _fg_final_restarts = 2 if fg_cfg.get("enabled") else 0
            _fg_final_left = _fg_final_restarts
            try:
                for _fg_final_attempt in range(_fg_final_restarts + 1):
                    content_parts: List[str] = []
                    chunk_ends: List[int] = []
                    yields_round = 0
                    foreign_restart = False
                    foreign_snippet = ""
                    foreign_run_start = -1
                    done_round = False
                    raw_tail = ""
                    _fg_window = max(1, int(fg_cfg.get("window", 240)))
                    round_scrub = _chat_word_scrubber(fg_cfg)
                    async with hc.stream("POST", url, json=payload, headers=headers) as r:
                        if r.status_code != 200:
                            err = (await r.aread()).decode("utf-8", errors="replace")[:400]
                            yield {"error": f"Backend HTTP {r.status_code}: {err}"}
                            return
                        buf = ""
                        async for raw_bytes in r.aiter_raw():
                            buf += raw_bytes.decode("utf-8", errors="replace")
                            while "\n" in buf:
                                line, buf = buf.split("\n", 1)
                                line = line.strip()
                                if not line.startswith("data:"):
                                    continue
                                data_s = line[5:].strip()
                                if data_s == "[DONE]":
                                    done_round = True
                                    break
                                try:
                                    chunk = json.loads(data_s)
                                except json.JSONDecodeError:
                                    continue
                                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                                c = delta.get("content")
                                rc = delta.get("reasoning_content")
                                if isinstance(c, str) and c:
                                    raw_tail = (raw_tail + c)[-_fg_window:]
                                    emit = (round_scrub.feed(c)
                                            if round_scrub is not None else c)
                                    if emit:
                                        content_parts.append(emit)
                                        yields_round += 1
                                        chunk_ends.append(
                                            sum(len(x) for x in content_parts))
                                    if (fg_cfg.get("enabled")
                                            and _fg_final_left > 0):
                                        _snap = _chat_foreign_heavy(
                                            raw_tail, fg_cfg)
                                        if _snap:
                                            foreign_restart = True
                                            foreign_snippet = _snap
                                            break
                                    if emit:
                                        yield {"content": emit}
                                elif isinstance(rc, str) and rc:
                                    yield {"reasoning": rc}
                            if foreign_restart or done_round:
                                break
                        if not foreign_restart and round_scrub is not None:
                            _tail = round_scrub.finalize()
                            if _tail:
                                content_parts.append(_tail)
                                yields_round += 1
                                chunk_ends.append(
                                    sum(len(x) for x in content_parts))
                                yield {"content": _tail}
                    if foreign_restart:
                        _fg_final_left -= 1
                        window = int(fg_cfg.get("window", 240))
                        _hit_sent, _snap_sent, _rs_sent = _chat_foreign_scan(
                            content_parts, fg_cfg)
                        keep_n = (len([e for e in chunk_ends if e <= _rs_sent])
                                  if _hit_sent else yields_round)
                        keep_text = "".join(content_parts[:keep_n])
                        if len(keep_text) > window:
                            keep_text = keep_text[-window:]
                        content_parts[:] = [keep_text] if keep_text else []
                        if keep_n and keep_n < yields_round:
                            yield {"rewind": yields_round - keep_n}
                        yield {"status": "Fremdzeichen erkannt — Antwort wird neu formuliert…"}
                        messages.append({
                            "role": "user",
                            "content": _chat_foreign_hint_text(
                                foreign_snippet, fg_cfg)})
                        _log(f"Chat Final-Fassung Fremdzeichen-Guard: "
                             f"{foreign_snippet!r} — Restart")
                        continue
                    break
            except Exception as exc:
                _log(f"Chat-Agent Final-Antwort Fehler: {exc}")
                yield {"error": str(exc)}
                return
            # Restarts erschoepft und trotzdem fremd: letzten Lauf noch
            # hersausschneiden, damit nichts Fremdes persistiert wird.
            if fg_cfg.get("enabled") and _fg_final_left <= 0:
                _hit, _snap, _rs = _chat_foreign_scan(content_parts, fg_cfg)
                if _hit:
                    _acc = 0
                    _keep = []
                    for _part in content_parts:
                        if _acc + len(_part) > _rs:
                            break
                        _keep.append(_part)
                        _acc += len(_part)
                    _kt = "".join(_keep)
                    content_parts[:] = (
                        [_kt[-int(fg_cfg.get("window", 240)):]]
                        if _kt else [])
                    _log(f"Chat Final-Fassung: Restarts erschoepft — "
                         f"{_snap!r} herausgeschnitten")
            final_content = "".join(content_parts)
        finally:
            _persist_opencode_sessions(ctx.chat_id, ctx.opencode_sessions)
            # Finale Antwort persistieren — der Frontend holt den Chat nach dem
            # Stream neu vom Server und rendert ihn; ohne diesen Schritt
            # verschwindet die live gestreamte Antwort beim Resync.
            if final_content.strip():
                chat["messages"].append({"role": "assistant", "content": final_content})


def _persist_opencode_sessions(chat_id: str, stored: Dict[str, str]) -> None:
    """OpenCode-Session-Mapping ins Chat-JSON schreiben — ueberlebt Neuladen und
    wird im naechsten Agenten-Turn wiederhergestellt."""
    clean = {k: v for k, v in (stored or {}).items() if isinstance(v, str) and v.startswith("ses_")}
    try:
        c = _chat_load(chat_id)
        if dict(c.get("opencode_sessions") or {}) != clean:
            c["opencode_sessions"] = clean
            _chat_save(c)
    except Exception as exc:  # pragma: no cover
        _log(f"Chat OpenCode-Sessions persistieren fehlgeschlagen: {exc}")


# ═══════════════════════════════════════════════════════════════════════════
# Web-Recherche: HTML-Suche (Bing, Fallback DuckDuckGo) + Tool-Loop fuer den lokalen Chat.
# Der Proxy bleibt ein reiner Pass-Through; der Tool-Loop laeuft hier, weil
# nur der WebUI-Chat ihn braucht.
# ═══════════════════════════════════════════════════════════════════════════

_DDG_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
           "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")



def _strip_html(s: str) -> str:
    import html as _html
    s = re.sub(r"<[^>]+>", "", s or "")
    return _html.unescape(s).strip()


def _register_chat_routes(webapp: FastAPI) -> None:
    """Chat-API und SSE-Relueber ueber den lokalen /v1/chat/completions-Endpunkt."""

    @webapp.get("/api/chat/models")
    async def chat_models(request: Request):
        cfg = _effective_config_for_user(_current_user_from_request(request))
        cats: Dict[str, Any] = {}
        for key in _CHAT_CATEGORIES:
            cat = cfg.get("model_categories", {}).get(key)
            slots = cat if isinstance(cat, list) else ([cat] if isinstance(cat, dict) else [])
            entries = []
            for i, d in enumerate(slots):
                if not isinstance(d, dict):
                    continue
                identifier = _chat_slot_identifier(key, i)
                entries.append({
                    "identifier": identifier,
                    "label": str(d.get("label") or d.get("model_name") or identifier),
                    "model_name": str(d.get("model_name", "")),
                    "is_vision": bool(d.get("is_vision", False)),
                    "configured": bool(d.get("api_url") and d.get("model_name")),
                })
            cats[key] = {"slots": entries}
        return JSONResponse(content={
            "categories": cats,
            "default_category": cfg.get("default_category", "local"),
        })

    @webapp.get("/api/chat/sessions")
    async def chat_sessions():
        idx = _chat_index_load()
        idx.sort(key=lambda e: e.get("updated_at", 0), reverse=True)
        return JSONResponse(content={"sessions": idx[:200]})

    @webapp.post("/api/chat/sessions")
    async def chat_create(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        cat = str(body.get("category") or "local")
        if cat not in _CHAT_CATEGORIES:
            cat = "local"
        try:
            slot = max(0, int(body.get("slot") or 0))
        except (TypeError, ValueError):
            slot = 0
        chat = {
            "id": uuid.uuid4().hex,
            "title": "Neuer Chat",
            "category": cat,
            "slot": slot,
            "created_at": time.time(),
            "updated_at": time.time(),
            "messages": [],
        }
        _chat_save(chat)
        _chat_index_update(_chat_index_entry(chat))
        return JSONResponse(content=chat)

    @webapp.get("/api/chat/sessions/{chat_id}")
    async def chat_get(chat_id: str):
        return JSONResponse(content=_chat_load(chat_id))

    @webapp.patch("/api/chat/sessions/{chat_id}")
    async def chat_patch(chat_id: str, request: Request):
        chat = _chat_load(chat_id)
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Ungueltiges JSON")
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Ungueltiger Body")
        if body.get("title"):
            t = str(body["title"]).strip()
            if t:
                chat["title"] = t[:120]
        if body.get("category") in _CHAT_CATEGORIES:
            chat["category"] = body["category"]
            if "slot" in body:
                try:
                    chat["slot"] = max(0, int(body["slot"]))
                except (TypeError, ValueError):
                    pass
        chat["updated_at"] = time.time()
        _chat_save(chat)
        _chat_index_update(_chat_index_entry(chat))
        return JSONResponse(content=_chat_index_entry(chat))

    @webapp.delete("/api/chat/sessions/{chat_id}")
    async def chat_delete(chat_id: str):
        path = _chat_path(chat_id)
        if path.exists():
            path.unlink()
        _chat_index_remove(chat_id)
        return JSONResponse(content={"status": "ok"})

    @webapp.post("/api/chat/stream")
    async def chat_stream(request: Request):
        """Chat-Turn: user-Nachricht persists, Antwort als SSE-Zeile fuer fetch()."""
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Ungueltiges JSON")
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Ungueltiger Body")

        chat_id = str(body.get("session") or "")
        chat = _chat_load(chat_id)
        user_text = str(body.get("content") or "")

        # Bild-/Dokument-Uploads (base64) → parts, persistent im Chat-Verlauf.
        parts: List[Dict[str, Any]] = []
        try:
            files_in = body.get("files") or []
        except Exception:
            files_in = []
        if not isinstance(files_in, list) or len(files_in) > 12:
            raise HTTPException(status_code=400, detail="max. 12 Dateien pro Nachricht")

        # Dynamisches Dokument-Cap nach dem Context-Fenster des gewaehlten
        # Modells: Config-Feld context_length > Backend-API-Query > Fallback.
        identifier = str(body.get("model") or _chat_slot_identifier(chat["category"], int(chat.get("slot", 0))))
        cfg_now = _load_config()
        _fg_tok_src = cfg_now.get("tokens", {}) or {}
        slot_cfg = _chat_slot_cfg_for_identifier(cfg_now, identifier)
        ctx_tokens: Optional[int] = None
        if slot_cfg is not None:
            ctx_tokens = int(slot_cfg.get("context_length") or 0) or None
            if ctx_tokens is None:
                ctx_tokens = await _cached_backend_context_tokens(
                    str(slot_cfg.get("api_url") or ""),
                    str(slot_cfg.get("model_name") or ""),
                    str(slot_cfg.get("api_key") or ""))
        doc_cap = _chat_doc_char_cap(slot_cfg, ctx_tokens)
        truncation_warnings: List[str] = []

        doc_chunks: List[str] = []
        total_bytes = 0
        for f in files_in:
            if not isinstance(f, dict):
                continue
            name = str(f.get("name") or "datei")[:200].replace("\n", " ")
            mime = str(f.get("mime") or "")
            b64 = str(f.get("data") or "")
            if not b64:
                continue
            try:
                raw = base64.b64decode(b64 + "=" * (-len(b64) % 4))
            except Exception:
                raise HTTPException(status_code=400, detail=f"{name}: ungueltes Base64")
            total_bytes += len(raw)
            if len(raw) > CHAT_MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail=f"{name}: zu groß (max. {CHAT_MAX_UPLOAD_BYTES // (1024 * 1024)} MB)")
            if mime.startswith("image/"):
                if not mime.startswith("image/"):
                    raise HTTPException(status_code=415, detail=f"{name}: Nur Text und Bilder (max. 12 Dateien).")
                parts.append({"type": "image_url",
                              "image_url": {"url": f"data:{mime};base64,{b64}"}})
            elif mime.startswith("text/") or _TEXT_MIME_EXT.get(os.path.splitext(name)[1].lower()):
                full_text, enc = _decode_text_bytes(raw)
                if len(full_text) > doc_cap:
                    truncation_warnings.append(
                        f"Datei '{name}' gekuerzt: nur die ersten {doc_cap:,} von "
                        f"{len(full_text):,} Zeichen passen ins Context-Fenster "
                        f"des Modells '{identifier}'.")
                text = full_text[:doc_cap]
                doc_chunks.append(_format_doc_chunk(name, text, enc))
            elif _is_probably_text(raw):
                full_text, enc = _decode_text_bytes(raw)
                if len(full_text) > doc_cap:
                    truncation_warnings.append(
                        f"Datei '{name}' gekuerzt: nur die ersten {doc_cap:,} von "
                        f"{len(full_text):,} Zeichen passen ins Context-Fenster "
                        f"des Modells '{identifier}'.")
                text = full_text[:doc_cap]
                doc_chunks.append(_format_doc_chunk(name, text, enc))
            else:
                raise HTTPException(status_code=415,
                                    detail=f"{name}: Nur Text-Dateien und Bilder sind unterstuetzt (PDF/Binaer geht hier nicht).")
        if total_bytes > CHAT_MAX_TOTAL_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Gesamt-Upload zu groß (max. 20 MB)")

        text_content = user_text
        if doc_chunks:
            text_content = ((user_text + "\n\n") if user_text else "") + "\n\n".join(doc_chunks)
        if text_content:
            parts.insert(0, {"type": "text", "text": text_content})
        if not parts:
            raise HTTPException(status_code=400, detail="Leere Nachricht")
        user_msg = {"role": "user", "content": parts}

        if not any(m.get("role") == "user" for m in chat["messages"]):
            chat["title"] = _chat_title_from(_chat_text_from_parts(text_content))
        chat["messages"].append(user_msg)
        chat["updated_at"] = time.time()
        _chat_save(chat)
        _chat_index_update(_chat_index_entry(chat))

        # Payload an /v1/chat/completions — history unveraendert (der Proxy
        # entfernt image_parts selbstaendig, wenn das Backend kein Vision hat).
        # Die Fremdzeichen-Einstellungen werden hier als Request-Ebene an den
        # Proxy durchgereicht (Request-Ebene > User-Ebene > Globale), damit
        # auch der WebUI-Chat den Guard mit den eingestellten Werten nutzt.
        api_messages = [{"role": m["role"], "content": m.get("content", "")}
                        for m in chat["messages"]
                        if isinstance(m, dict) and m.get("role") in ("user", "assistant", "system")]
        _fg_tokens: Dict[str, Any] = {
            "foreign_char_guard_enabled": bool(_fg_tok_src.get(
                "foreign_char_guard_enabled", True)),
            "foreign_char_guard_min": int(_fg_tok_src.get(
                "foreign_char_guard_min", 8)),
            "foreign_char_guard_ratio": float(_fg_tok_src.get(
                "foreign_char_guard_ratio", 0.6)),
            "foreign_char_guard_window": int(_fg_tok_src.get(
                "foreign_char_guard_window", 240)),
            "foreign_char_guard_max_retries": int(_fg_tok_src.get(
                "foreign_char_guard_max_retries", 1)),
            "foreign_char_guard_word_min": int(_fg_tok_src.get(
                "foreign_char_guard_word_min", 2)),
            "foreign_char_guard_standalone": bool(_fg_tok_src.get(
                "foreign_char_guard_standalone", True)),
            "foreign_char_guard_note": str(_fg_tok_src.get(
                "foreign_char_guard_note", "") or ""),
        }

        port = os.getenv("PROXY_PORT") or str(cfg_now.get("proxy", {}).get("port", 9001))
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        headers: Dict[str, str] = {}
        key = (os.getenv("ADMIN_TOKEN") or os.getenv("PROXY_API_KEY")
               or str(cfg_now.get("proxy", {}).get("api_key", "") or ""))
        if key:
            headers["Authorization"] = f"Bearer {key}"

        async def relay():
            """SSE-Relay ueber den generischen Agenten-Loop: streamt Content und
            Reasoning live durch, fuehrt Tool-Calls serverseitig aus."""
            for w in truncation_warnings:
                yield f"data: {json.dumps({'status': '⚠ ' + w})}\n\n"
            try:
                async for ev in _chat_agent_loop(api_messages, url, headers,
                                                identifier, chat,
                                                fg_tokens=_fg_tokens):
                    yield f"data: {json.dumps(ev)}\n\n"
            except Exception as exc:
                _log(f"Chat-Stream Fehler: {exc}")
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            finally:
                # Der Loop hat finale Antwort + OpenCode-Sessions bereits an
                # 'chat' angehaengt (auch bei Fehlern); hier nur noch speichern.
                chat["updated_at"] = time.time()
                try:
                    _chat_save(chat)
                    _chat_index_update(_chat_index_entry(chat))
                except Exception as exc:
                    _log(f"Chat-Speichern fehlgeschlagen: {exc}")
            yield "data: [DONE]\n\n"

        return StreamingResponse(relay(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})


def create_webui_app() -> FastAPI:
    webapp = FastAPI(docs_url=None, openapi_url=None, redoc_url=None)
    _register_chat_routes(webapp)

    @webapp.middleware("http")
    async def _auth_middleware(request: Request, call_next):
        if request.url.path in ("/webui/login", "/webui/api/login", "/webui/api/logout"):
            return await call_next(request)
        # NUR Cookie — Query-Param-Token (?token=...) landet in Logs, Browser-History
        # und Referer-Headern und ist damit ein Sicherheitsrisiko.
        token = request.cookies.get(COOKIE_NAME, "")
        if not token or not _validate_token(token):
            return RedirectResponse(url="/webui/login", status_code=302)
        return await call_next(request)

    @webapp.get("/login", response_class=HTMLResponse)
    async def login_page():
        return LOGIN_HTML

    @webapp.post("/api/login")
    async def api_login(request: Request, response: Response):
        try:
            data = await request.json()
        except Exception:
            raise HTTPException(status_code=400)
        username = str(data.get("username", ""))
        token_in = str(data.get("password", ""))
        # Login ausschliesslich per Benutzername + persoenlichem Bearer-Token.
        # Admin: "admin" + Admin-Token (PROXY_API_KEY bzw. Store-Token).
        user = _authenticate(username, token_in)
        if user is None:
            raise HTTPException(status_code=401, detail="Ungueltige Anmeldedaten")
        session_token = _generate_token(user.id)
        return {"token": session_token, "redirect": "/webui/",
                "is_admin": bool(user.is_admin)}

    @webapp.post("/api/logout")
    async def api_logout(request: Request, response: Response):
        token = request.cookies.get(COOKIE_NAME) or ""
        if token:
            _remove_token(token)
        # Cookie serverseitig entwerten, damit es auch ohne JS-Anteil greift.
        response.delete_cookie(COOKIE_NAME, path="/webui")
        return {"status": "ok"}

    @webapp.get("/", response_class=HTMLResponse)
    async def dashboard():
        return DASHBOARD_HTML

    @webapp.get("/api/config")
    async def get_config(request: Request):
        user = _current_user_from_request(request)
        cfg = _effective_config_for_user(user)
        # API keys maskieren
        for key in ("local", "coworker", "light", "strong", "vision"):
            cat = cfg.get("model_categories", {}).get(key)
            if isinstance(cat, list):
                for d in cat:
                    if isinstance(d, dict) and d.get("api_key"):
                        d["api_key"] = _mask_key(d["api_key"])
            elif isinstance(cat, dict) and cat.get("api_key"):
                cat["api_key"] = _mask_key(cat["api_key"])
        return JSONResponse(content=cfg)

    @webapp.put("/api/config")
    async def put_config(request: Request):
        try:
            new_cfg = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Ungueltiges JSON")

        user = _current_user_from_request(request)
        is_admin = bool(user and user.is_admin)

        if is_admin:
            # Admin: schreibt die globale Baseline (config.json).
            current = _load_config()
            _preserve_masked_keys(current, new_cfg)
            _deep_merge(current, new_cfg)
            _save_config(current)
            _reload_proxy_config()
            return JSONResponse(content={
                "status": "ok", "scope": "global",
                "message": "Globale Config gespeichert + Proxy neu geladen"})

        # Benutzer: nur Overlay gegen Baseline speichern, kein globaler Reload.
        if user is None:
            raise HTTPException(status_code=403,
                                detail="Kein Benutzer — nur Admin darf speichern")
        baseline = _load_config()
        _preserve_masked_keys(baseline, new_cfg)
        overlay = _overlay_from_submission(baseline, new_cfg)
        um = _users_module()
        if um is None:
            raise HTTPException(status_code=503, detail="Benutzer-Store nicht verfuegbar")
        try:
            um.get_store().set_settings(user.id, overlay)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Overlay-Speichern fehlgeschlagen: {e}")
        return JSONResponse(content={
            "status": "ok", "scope": "user",
            "message": "Persoenliche Einstellungen gespeichert"})

    def _preserve_masked_keys(current: Dict[str, Any], new_cfg: Dict[str, Any]) -> None:
        """Maskierte (bullet) API-Keys durch die echten Werte ersetzen."""
        for key in ("local", "coworker", "light", "strong", "vision"):
            nc = new_cfg.get("model_categories", {}).get(key)
            cc = current.get("model_categories", {}).get(key)
            if nc is None or cc is None:
                continue
            if isinstance(nc, list) and isinstance(cc, list):
                for i in range(min(len(nc), len(cc))):
                    nd = nc[i] if isinstance(nc[i], dict) else {}
                    cd = cc[i] if isinstance(cc[i], dict) else {}
                    if nd and cd and "\u2022" in str(nd.get("api_key", "")):
                        nd["api_key"] = cd.get("api_key", "")
            elif isinstance(nc, dict) and isinstance(cc, dict):
                if "\u2022" in str(nc.get("api_key", "")):
                    nc["api_key"] = cc.get("api_key", "")

    @webapp.post("/api/restart")
    async def api_restart():
        _trigger_restart()
        return JSONResponse(content={"status": "ok", "message": "Neustart eingeleitet"})

    @webapp.get("/api/me")
    async def api_me(request: Request):
        user = _current_user_from_request(request)
        return JSONResponse(content={
            "username": user.username if user else None,
            "is_admin": bool(user and user.is_admin),
            "authenticated": user is not None,
        })

    @webapp.post("/api/me/rotate")
    async def api_rotate_own_token(request: Request):
        """Erneuert den Bearer-Token des angemeldeten Benutzers selbst."""
        user = _current_user_from_request(request)
        if user is None:
            raise HTTPException(status_code=403, detail="Kein Benutzer angemeldet")
        um = _users_module()
        if um is None:
            raise HTTPException(status_code=503, detail="Benutzer-Store nicht verfuegbar")
        new_token = um.get_store().rotate_token(user.id)
        if new_token is None:
            raise HTTPException(status_code=404, detail="Benutzer nicht gefunden")
        return JSONResponse(content={"status": "ok", "token": new_token})

    # ── Benutzer-Verwaltung (nur Admin) ────────────────────────────────────
    def _require_admin(request: Request):
        if not _is_admin_session(request.cookies.get(COOKIE_NAME, "")):
            raise HTTPException(status_code=403, detail="Nur Admin")
        um = _users_module()
        if um is None:
            raise HTTPException(status_code=503, detail="Benutzer-Store nicht verfuegbar")
        return um

    @webapp.get("/api/users")
    async def api_list_users(request: Request):
        um = _require_admin(request)
        users_list = [{
            "id": u.id,
            "username": u.username,
            "is_admin": bool(u.is_admin),
            "has_settings": bool(u.settings),
        } for u in um.get_store().list_users()]
        return JSONResponse(content={"users": users_list})

    @webapp.post("/api/users")
    async def api_create_user(request: Request):
        um = _require_admin(request)
        try:
            data = await request.json()
        except Exception:
            raise HTTPException(status_code=400)
        username = str(data.get("username", "")).strip()
        if not username:
            raise HTTPException(status_code=400, detail="username erforderlich")
        try:
            u = um.get_store().create_user(username)
        except Exception as e:
            raise HTTPException(status_code=409, detail=f"Benutzer konnte nicht angelegt werden: {e}")
        return JSONResponse(content={
            "id": u.id, "username": u.username, "token": u._token,
            "is_admin": bool(u.is_admin)})

    @webapp.post("/api/users/{user_id}/rotate")
    async def api_rotate_token(request: Request, user_id: int):
        um = _require_admin(request)
        new_token = um.get_store().rotate_token(user_id)
        if new_token is None:
            raise HTTPException(status_code=404, detail="Benutzer nicht gefunden")
        return JSONResponse(content={"id": user_id, "token": new_token})

    @webapp.delete("/api/users/{user_id}")
    async def api_delete_user(request: Request, user_id: int):
        um = _require_admin(request)
        me = _current_user_from_request(request)
        if me is not None and me.id == user_id:
            raise HTTPException(status_code=400, detail="Sich selbst kann man nicht loeschen")
        ok = um.get_store().delete_user(user_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Benutzer nicht gefunden")
        return JSONResponse(content={"status": "ok"})

    @webapp.post("/api/test-endpoint")
    async def api_test_endpoint(request: Request):
        try:
            data = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Ungueltiges JSON")

        api_url = str(data.get("api_url", "")).strip()
        api_key = str(data.get("api_key", "")).strip()
        model_name = str(data.get("model_name", "")).strip()

        if not api_url or not model_name:
            return JSONResponse(content={"ok": False, "error": "api_url und model_name erforderlich"})

        # Maskierten Key erkennen: wenn Bullets (U+2022) enthalten sind,
        # wurde der Key nicht geaendert → echten Key aus Config nachladen
        if "\u2022" in api_key and len(api_key) > 8:
            cfg = _load_config()
            for cat_key in ("local", "coworker", "light", "strong", "vision"):
                cat = cfg.get("model_categories", {}).get(cat_key)
                if isinstance(cat, list):
                    for d in cat:
                        if isinstance(d, dict) and d.get("api_url", "").strip() == api_url:
                            api_key = d.get("api_key", "")
                            break
                elif isinstance(cat, dict) and cat.get("api_url", "").strip() == api_url:
                    api_key = cat.get("api_key", "")
                    break

        # Key fuer Logging trunktieren — NUR ASCII-Safe
        try:
            _trunc = api_key[:8] + "..."
            _trunc.encode("ascii")
        except (UnicodeEncodeError, UnicodeDecodeError):
            _trunc = "sk-****..."

        _log(f"Test-Endpoint: model={model_name} api_key={_trunc} url={api_url}")

        # Auto-Erkennung ob Model max_completion_tokens braucht (o1-, o3-, o4-, gpt-4.1, gpt-4.5, etc.)
        _needs_mct = bool(re.match(r'^(o[1349]|o[1349]-|o-series|gpt-4\.(?:1|5|o|.5)|gpt-5)', model_name, re.IGNORECASE))

        import httpx
        started = time.perf_counter()
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            # Versuche zuerst den korrekten Parameter
            payload: Dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": "ping"}],
            }
            if _needs_mct:
                payload["max_completion_tokens"] = 1
            else:
                payload["max_tokens"] = 1

            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0)) as hc:
                r = await hc.post(api_url, json=payload, headers=headers)
            duration = f"{time.perf_counter() - started:.1f}s"

            # Bei 400: ggf. mit alternativem Parameter wiederholen
            if r.status_code == 400:
                err_body_text = ""
                try:
                    err_body = r.json()
                    if isinstance(err_body.get("error"), dict):
                        err_body_text = str(err_body["error"].get("message", ""))
                    elif isinstance(err_body.get("error"), str):
                        err_body_text = str(err_body["error"])
                except Exception:
                    pass
                # Wenn Fehler auf max_tokens hindeutet, mit max_completion_tokens versuchen
                if "max_completion_tokens" in err_body_text.lower() or "max_tokens" in err_body_text.lower():
                    _log(f"Test-Endpoint 400: {err_body_text[:200]}, retry mit max_completion_tokens")
                    payload2: Dict[str, Any] = {
                        "model": model_name,
                        "messages": [{"role": "user", "content": "ping"}],
                        "max_completion_tokens": 1,
                    }
                    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0)) as hc2:
                        r2 = await hc2.post(api_url, json=payload2, headers=headers)
                    if r2.status_code in (200, 201):
                        duration2 = f"{time.perf_counter() - started:.1f}s"
                        return JSONResponse(content={"ok": True, "duration": duration2,
                                                       "note": "max_completion_tokens statt max_tokens"})
                    else:
                        try:
                            err_body2 = r2.json()
                            if isinstance(err_body2.get("error"), dict):
                                err = _safe_str(err_body2["error"].get("message", ""))
                            elif isinstance(err_body2.get("error"), str):
                                err = _safe_str(err_body2["error"])
                            else:
                                err = f"HTTP {r2.status_code}"
                        except Exception:
                            err = f"HTTP {r2.status_code}"
                        return JSONResponse(content={"ok": False, "duration": f"{time.perf_counter() - started:.1f}s",
                                                       "error": err or f"HTTP {r2.status_code}"})

            if r.status_code in (200, 201):
                return JSONResponse(content={"ok": True, "duration": duration})
            err = ""
            try:
                body = r.json()
                if isinstance(body.get("error"), dict):
                    err = _safe_str(body["error"].get("message", ""))
                elif isinstance(body.get("error"), str):
                    err = _safe_str(body["error"])
            except Exception:
                err = f"HTTP {r.status_code}"
            return JSONResponse(content={"ok": False, "duration": duration, "error": err or f"HTTP {r.status_code}"})
        except Exception as exc:
            duration = f"{time.perf_counter() - started:.1f}s"
            return JSONResponse(content={"ok": False, "duration": duration, "error": _safe_str(exc)})

    @webapp.get("/api/logs")
    async def api_logs(request: Request, lines: int = 200, search: str = ""):
        """Gibt die letzten N Zeilen aus der Logdatei zurueck.

        Benutzer-Trennung: jeder Log-Eintrag traegt einen '[user=NAME]'-Tag
        (proxy.py). Regulare Benutzer sehen ausschliesslich ihre eigenen
        Eintraege; der Admin sieht alle — einschliesslich System-Zeilen ohne
        Benutzer-Tag. Das User-Fenster zeigt zusaetzlich die Aufloesung der
        Benutzer-IDs (id -> Name).

        Optional: search filtert Zeilen (case-insensitive substring).
        """
        max_lines = min(max(lines, 10), 5000)
        user = _current_user_from_request(request)
        is_admin = bool(user and getattr(user, "is_admin", False))
        own_name = str(getattr(user, "username", "")) if user is not None else ""
        try:
            log_path = Path(LOG_FILE)
            if not log_path.exists():
                return JSONResponse(content={"lines": [], "total": 0, "file": str(log_path), "error": "Logdatei nicht gefunden"})

            # Dateigroesse checken, nur das Ende lesen. Fuer Nicht-Admins
            # groeueer lesen, damit nach dem User-Filter genuegend Zeilen
            # uebrig bleiben.
            file_size = log_path.stat().st_size
            fetch_lines = max_lines if is_admin else max_lines * 10
            # Rough estimate: ~200 bytes per line, read enough to cover fetch_lines * 2
            read_size = min(file_size, fetch_lines * 400 + 8192)
            with open(log_path, "rb") as f:
                if file_size > read_size:
                    f.seek(file_size - read_size)
                raw = f.read()

            # Decode mit UTF-8 Fallback
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("utf-8", errors="replace")

            all_lines = text.splitlines()

            # Benutzer-Trennung: User sehen nur ihre eigenen Eintraege.
            if not is_admin:
                if own_name:
                    all_lines = [l for l in all_lines
                                 if _log_user_of_line(l) == own_name]
                else:
                    all_lines = []
            # Admin sieht alles (eigene + fremde + System-Zeilen).
            # Nur die letzten max_lines behalten
            if len(all_lines) > max_lines:
                all_lines = all_lines[-max_lines:]

            # Optional: Suche/Filter
            if search:
                search_lower = search.lower()
                all_lines = [l for l in all_lines if search_lower in l.lower()]

            # Admin: Namensauflösung der im Log sichtbaren Benutzer.
            users_seen: Dict[str, Any] = {}
            if is_admin:
                try:
                    um = _users_module()
                    store = um.get_store() if um is not None else None
                    by_name = {}
                    if store is not None:
                        for u in store.list_users():
                            by_name.setdefault(u.username, u)
                    for l in all_lines:
                        name = _log_user_of_line(l)
                        if name and name not in users_seen:
                            u = by_name.get(name)
                            users_seen[name] = {
                                "id": int(getattr(u, "id", 0)) if u is not None else None,
                                "is_admin": bool(getattr(u, "is_admin", False)) if u is not None else (name == "admin"),
                            }
                except Exception:
                    users_seen = {}

            return JSONResponse(content={
                "lines": all_lines,
                "total": len(all_lines),
                "file": str(log_path),
                "scope": "all" if is_admin else "own",
                "users": users_seen,
            })
        except Exception as e:
            return JSONResponse(content={"lines": [], "total": 0, "file": str(LOG_FILE), "error": _safe_str(e)})

    return webapp


def mount_webui(parent_app: FastAPI) -> None:
    webapp = create_webui_app()
    parent_app.mount("/webui", webapp)
