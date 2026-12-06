"""Tests fuer benutzergetrennte Log-Ansicht im WebUI.

- Regulare Benutzer sehen ausschliesslich ihre eigenen Log-Zeilen.
- Der Admin sieht alle Zeilen (eigene, fremde, System-Zeilen ohne Tag).
- Admin-Antwort enthaelt eine Namensauflösung (users-Feld).
"""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import proxy
import users
import webui

ADMIN_TOKEN = "localfox-admin-token-for-tests"
USER_TOKEN = "localfox-user-token-for-tests"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    users.reset_store_for_tests(tmp_path / "users.db")
    cfg = tmp_path / "config.json"
    cfg.write_text('{"model_categories": {}, "default_category": "light"}',
                   encoding="utf-8")
    monkeypatch.setattr(webui, "CONFIG_PATH", cfg)
    monkeypatch.setattr(webui, "WEBUI_USERNAME", "admin")
    monkeypatch.setattr(webui, "_active_tokens", set())
    monkeypatch.setattr(webui, "_session_users", {})
    monkeypatch.setattr(webui, "_reload_proxy_config", lambda: None)
    # Logdatei isolieren.
    log_file = tmp_path / "proxy.log"
    monkeypatch.setattr(webui, "LOG_FILE", str(log_file))
    users.get_store().create_user("admin", token=ADMIN_TOKEN, is_admin=True)
    users.get_store().create_user("User1", token=USER_TOKEN, is_admin=False)
    yield


def _client():
    parent = FastAPI()
    webui.mount_webui(parent)
    return TestClient(parent)


def _login(client, username, token):
    r = client.post("/webui/api/login",
                    json={"username": username, "password": token})
    assert r.status_code == 200
    client.cookies.set(webui.COOKIE_NAME, r.json()["token"], path="/webui")
    return r.json()["token"]


def _write_log(tmp_path, monkeypatch):
    """Logzeilen uber proxy._write_log_line schreiben (mit user-Tags)."""
    lines = [
        ("startup", None),
        ("REQ-IN POST /v1/chat/completions auth=proxy-key [user=User1]", "User1"),
        ("Model OK cat=light [user=User1]", "User1"),
        ("REQ-IN POST /v1/chat/completions auth=proxy-key [user=admin]", "admin"),
        ("Model OK cat=local [user=admin]", "admin"),
    ]
    log_file = tmp_path / "proxy.log"
    with open(log_file, "w", encoding="utf-8") as f:
        for text, _user in lines:
            f.write(f"[2026-11-06 12:00:00] {text}\n")
    return log_file


def test_user_sees_only_own_lines(monkeypatch, tmp_path):
    _write_log(tmp_path, monkeypatch)
    client = _client()
    _login(client, "User1", USER_TOKEN)
    r = client.get("/webui/api/logs?lines=200")
    assert r.status_code == 200
    data = r.json()
    assert data["scope"] == "own"
    assert all("User1" in l for l in data["lines"])
    assert not any("admin]" in l or "user=admin" in l for l in data["lines"])
    # 2 User1-Zeilen, keine System-Zeile.
    assert len(data["lines"]) == 2


def test_admin_sees_all_lines_with_resolution(monkeypatch, tmp_path):
    _write_log(tmp_path, monkeypatch)
    client = _client()
    _login(client, "admin", ADMIN_TOKEN)
    r = client.get("/webui/api/logs?lines=200")
    assert r.status_code == 200
    data = r.json()
    assert data["scope"] == "all"
    # Admin sieht alle 5 Zeilen (inkl. System-Zeile ohne Tag).
    assert len(data["lines"]) == 5
    # Namensauflösung enthaelt beide Benutzer.
    assert "User1" in data["users"]
    assert "admin" in data["users"]
    assert data["users"]["User1"]["is_admin"] is False
    assert data["users"]["admin"]["is_admin"] is True


def test_log_user_tag_helper():
    assert webui._log_user_of_line("[x] REQ-IN [user=User1]") == "User1"
    assert webui._log_user_of_line("[x] startup banner") == ""
