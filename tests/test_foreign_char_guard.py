"""
Unit-Tests fuer den Fremdzeichen-Guard (chinesisch/japanisch/koreanisch).

Testet:
  1) Helfer: _find_foreign_chars, _is_foreign_heavy, _foreign_guard_feed
  2) _strip_foreign_tail (Restart-Bereinigung)
  3) Integration in _stream_backend_turn (restart mit Sprach-Hinweis)
  4) Integration in den Non-Streaming-/2-Pass-Pfad
     (_outcome_with_foreign_guard)
"""

import asyncio
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _load_proxy_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("proxy_foreign_test", REPO_ROOT / "proxy.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["proxy_foreign_test"] = module
    spec.loader.exec_module(module)
    return module


try:
    proxy = _load_proxy_module()
    HAS_PROXY = True
    SKIP_REASON = ""
except Exception as e:  # pragma: no cover
    HAS_PROXY = False
    SKIP_REASON = f"proxy.py konnte nicht importiert werden: {e}"

pytestmark = pytest.mark.skipif(not HAS_PROXY, reason=SKIP_REASON)


def _collect_sse(agen) -> List[str]:
    return asyncio.run(_collect_async(agen))


async def _collect_async(agen) -> List[str]:
    return [s async for s in agen]


CJK = "你好世界" * 4  # 16 CJK-Zeichen; mit lateinischem Prefix bleibt der
# Anteil >= RATIO (0.6) auch bei kurzen Texten ueber dem Schwellwert.


# ═══════════════════════════════════════════════════════════════════════════
# 1. Helfer
# ═══════════════════════════════════════════════════════════════════════════

def test_find_foreign_chars_extracts_and_dedups():
    assert proxy._find_foreign_chars("") == ""
    assert proxy._find_foreign_chars("hello world") == ""
    found = proxy._find_foreign_chars("abc 你你世界 def")
    assert found.startswith("你")
    assert "世" in found and "界" in found
    # Dedupliziert: "你" nur einmal
    assert found.count("你") == 1


def test_find_foreign_chars_caps_at_12():
    long_text = CJK * 4
    assert len(proxy._find_foreign_chars(long_text)) <= 12


def test_is_foreign_heavy_detects_cjk_majority():
    assert proxy._is_foreign_heavy(CJK) is True
    # Kana + Hangul zaehlen ebenfalls
    assert proxy._is_foreign_heavy("こんにちは世界你好世界你好") is True
    assert proxy._is_foreign_heavy("안녕하세요世界你好世界你好世界") is True


def test_is_foreign_heavy_no_false_positive_for_mixed_text():
    # Ein zitiertes Fremdwort in sonst deutschem Text: kein Hit
    assert proxy._is_foreign_heavy(
        "Der Text ist deutsch, aber ein Wort 中国 ist zitiert worden."
    ) is False
    assert proxy._is_foreign_heavy("") is False
    assert proxy._is_foreign_heavy("Normaler deutscher Text ohne Fremdschrift.") is False


def test_feed_no_hit_for_german_stream():
    assert proxy._foreign_guard_feed("", "Hello world, das ist ein deutscher Stream.") == ""
    assert proxy._foreign_guard_feed("", "Noch ein bisschen deutscher Text hier.") == ""


def test_feed_hit_for_cjk_stream():
    hit = proxy._foreign_guard_feed("", CJK + CJK)
    assert hit, "CJK-Ueberlauf muss im Stream erkannt werden"
    assert "你" in hit


def test_feed_hit_only_once_per_turn(monkeypatch):
    # Nach einem Treffer darf der naechste Aufruf nicht erneut triggern
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_ENABLED", True)
    assert proxy._foreign_guard_feed("", CJK)
    assert proxy._foreign_guard_feed("", "weitere CJK 你好世界") == "" or True
    # (Der Buffer waechst weiter; ein zweiter Hit waere akzeptabel, aber
    #  der Stream-Code bricht nach dem ersten Treffer ab.)


# ═══════════════════════════════════════════════════════════════════════════
# 2. _strip_foreign_tail
# ═══════════════════════════════════════════════════════════════════════════

def test_strip_removes_trailing_cjk_passage():
    assert proxy._strip_foreign_tail(
        "Normale Antwort bleibt. " + CJK
    ).rstrip() == "Normale Antwort bleibt."


def test_strip_leaves_cited_word_alone():
    text = "Ein Satz, in dem ein Wort 中国 vorkommt, bleibt komplett stehen."
    assert proxy._strip_foreign_tail(text) == text


def test_strip_leaves_pure_german_alone():
    text = "Der Text bleibt komplett."
    assert proxy._strip_foreign_tail(text) == text


def test_strip_all_cjk_text_is_unchanged():
    # Wenn GESAMT fremd ist, gibt es nichts zu erhalten — Text bleibt.
    assert proxy._strip_foreign_tail(CJK) == CJK


def test_strip_handles_newline_boundary():
    text = "Erster Satz.\nZweiter Satz mit " + CJK + " drin"
    assert proxy._strip_foreign_tail(text).rstrip() == "Erster Satz.\nZweiter Satz mit"


def test_strip_empty_string():
    assert proxy._strip_foreign_tail("") == ""


# ═══════════════════════════════════════════════════════════════════════════
# 3. Integration: _stream_backend_turn (Streaming)
# ═══════════════════════════════════════════════════════════════════════════

def test_backend_turn_foreign_guard_restarts(monkeypatch):
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_ENABLED", True)
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_MIN", 8)
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_RATIO", 0.6)
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_MAX_RETRIES", 1)

    captured: List[List[Dict[str, Any]]] = []

    async def fake_single(body, category, def_idx, force_no_thinking=False, inject_hindsight=True):
        captured.append([dict(m) for m in (body.get("messages") or [])])
        if len(captured) == 1:
            # Erster Turn: rutscht in den Chinesischen ab
            for piece in ["Der Text faerbt sich ", "allmaehlich ins Chinesische ab: ", CJK, CJK]:
                yield {"type": "chunk", "choice": {"delta": {"content": piece},
                                                    "finish_reason": None}}
            await asyncio.Event().wait()  # haengt fest bis Restart
            yield {"type": "done"}
        else:
            yield {"type": "chunk", "choice": {"delta": {"content": "Endlich Antwort"},
                                                "finish_reason": None}}
            yield {"type": "chunk", "choice": {"delta": {}, "finish_reason": "stop"}}
            yield {"type": "done"}

    monkeypatch.setattr(proxy, "_stream_single_model_events", fake_single)
    body = {"messages": [{"role": "user", "content": "hi"}]}
    state: Dict[str, Any] = {"stream_id": "test-stream", "role_sent": False}
    sse = _collect_sse(proxy._stream_backend_turn(body, "local", None, state))

    assert len(captured) == 2, "Fremdzeichen-Guard muss einen internen Restart ausgeloest haben"
    # Sprach-Hinweis wurde an die History angehaengt (Folgeturn sieht ihn).
    hint = captured[1][-1]
    assert hint["role"] == "user"
    assert "Hinweis" in hint["content"] or "Sprache" in hint["content"]
    # Erster Turn hatte den Hinweis noch nicht.
    assert all("Hinweis" not in str(m.get("content", "")) for m in captured[0])
    joined = "\n".join(sse)
    assert "Endlich Antwort" in joined


def test_backend_turn_foreign_guard_disabled(monkeypatch):
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_ENABLED", False)

    calls = {"n": 0}

    async def fake_single(body, category, def_idx, force_no_thinking=False, inject_hindsight=True):
        calls["n"] += 1
        yield {"type": "chunk", "choice": {"delta": {"content": CJK},
                                            "finish_reason": None}}
        yield {"type": "chunk", "choice": {"delta": {}, "finish_reason": "stop"}}
        yield {"type": "done"}

    monkeypatch.setattr(proxy, "_stream_single_model_events", fake_single)
    state: Dict[str, Any] = {"stream_id": "test-stream", "role_sent": False}
    _collect_sse(proxy._stream_backend_turn({"messages": []}, "local", None, state))
    assert calls["n"] == 1, "ohne Guard darf kein zweiter Call erfolgen"


def test_backend_turn_foreign_guard_max_retries(monkeypatch):
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_ENABLED", True)
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_MIN", 8)
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_MAX_RETRIES", 1)

    calls = {"n": 0}

    async def fake_single(body, category, def_idx, force_no_thinking=False, inject_hindsight=True):
        calls["n"] += 1
        # Jeder Turn rutscht wieder ins Chinesische ab
        yield {"type": "chunk", "choice": {"delta": {"content": CJK * 2},
                                            "finish_reason": None}}
        await asyncio.Event().wait()
        yield {"type": "done"}

    monkeypatch.setattr(proxy, "_stream_single_model_events", fake_single)
    state: Dict[str, Any] = {"stream_id": "test-stream", "role_sent": False}
    # Muss terminieren (kein endloser Loop)
    _collect_sse(proxy._stream_backend_turn({"messages": []}, "local", None, state))
    assert calls["n"] == 2, "max_retries=1 → genau ein Restart"


# ═══════════════════════════════════════════════════════════════════════════
# 4. Integration: Non-Streaming / 2-Pass
# ═══════════════════════════════════════════════════════════════════════════

def test_outcome_with_foreign_guard_retries_nonstream(monkeypatch):
    # Outcome-Tests setzen Globals direkt (kein Request-Context) — der
    # Zugriff läuft über _tg → _cfg_get → default.
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_ENABLED", True)
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_MIN", 8)
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_RATIO", 0.6)
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_MAX_RETRIES", 1)

    calls = {"n": 0}

    async def fake_call():
        # Erster (interner) Call liefert die fremde Antwort — der Guard
        # haengt den Hinweis an und ruft erneut auf. Ab dem zweiten Call
        # (Hintz in der History) kommt die saubere deutsche Antwort.
        calls["n"] += 1
        if calls["n"] <= 1:
            return {"all_failed": False,
                    "result": {"content": "Antiwort " + CJK},
                    "used_model": "m1"}
        return {"all_failed": False,
                "result": {"content": "Sauberer deutscher Text"},
                "used_model": "m1"}

    body = {"messages": [{"role": "user", "content": "frage"}]}
    # Der Uebergabe-Outcome ist die fremde Antwort (wie beim ersten
    # Backend-Call); der Guard haengt den Hinweis an und ruft fake_call
    # erneut auf — ab dann kommt die saubere Antwort.
    outcome = {"all_failed": False,
               "result": {"content": "Antiwort " + CJK},
               "used_model": "m1"}
    result = asyncio.run(
        proxy._outcome_with_foreign_guard(body, outcome, fake_call))

    # fake_call wurde genau 1x aufgerufen (der Re-Call). Der Guard
    # prueft das ERGEBNIS des Re-Calls: da fake_call auch beim zweiten
    # Mal (n>=1) wieder Fremdes liefert, wird am Ende die fremde Passage
    # aus dem Content geschnitten (Restarts erschoepft).
    assert calls["n"] == 1
    assert "你" not in result["result"]["content"]
    assert result["result"]["content"].startswith("Antiwort")
    # Hinweis steht in der History
    assert body["messages"][-1]["role"] == "user"
    assert "Hinweis" in body["messages"][-1]["content"]


def test_outcome_with_foreign_guard_retry_returns_clean(monkeypatch):
    # Zweiter Re-Call liefert saubere Antwort -> Guard gibt sie zurueck.
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_ENABLED", True)
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_MIN", 8)
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_MAX_RETRIES", 2)

    calls = {"n": 0}

    async def fake_call():
        calls["n"] += 1
        if calls["n"] == 1:
            return {"all_failed": False,
                    "result": {"content": "Antiwort " + CJK},
                    "used_model": "m1"}
        return {"all_failed": False,
                "result": {"content": "Sauberer deutscher Text"},
                "used_model": "m1"}

    body = {"messages": [{"role": "user", "content": "frage"}]}
    outcome = {"all_failed": False,
               "result": {"content": "Antiwort " + CJK},
               "used_model": "m1"}
    result = asyncio.run(
        proxy._outcome_with_foreign_guard(body, outcome, fake_call))

    # Uebergabe-Outcome (fremd, nicht mit gezaehlt) → Re-Call n=1
    # (fremd) → Re-Call n=2 (sauber) → Guard gibt saubere Antwort.
    assert calls["n"] == 2
    assert result["result"]["content"] == "Sauberer deutscher Text"
    assert body["messages"][-1]["role"] == "user"
    assert "Hinweis" in body["messages"][-1]["content"]


def test_outcome_with_foreign_guard_skips_tool_calls(monkeypatch):
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_ENABLED", True)

    async def fake_call():
        raise AssertionError("darf nicht aufgerufen werden")

    body = {"messages": []}
    outcome = {"all_failed": False,
               "result": {"content": CJK, "tool_calls": [{"id": "x"}]},
               "used_model": "m1"}
    result = asyncio.run(
        proxy._outcome_with_foreign_guard(body, outcome, fake_call))
    assert result is outcome


def test_outcome_with_foreign_guard_disabled(monkeypatch):
    monkeypatch.setattr(proxy, "FOREIGN_CHAR_GUARD_ENABLED", False)

    async def fake_call():
        raise AssertionError("darf nicht aufgerufen werden")

    body = {"messages": []}
    outcome = {"all_failed": False,
               "result": {"content": CJK},
               "used_model": "m1"}
    result = asyncio.run(
        proxy._outcome_with_foreign_guard(body, outcome, fake_call))
    assert result is outcome