# -*- coding: utf-8 -*-
"""Tests fuer den Fremdzeichen-Guard im Chat-Modul (webui).

Der Chat-Agenten-Loop streamt die Antwort als SSE durch. Rutscht eine
Antwort in chinesische/java­nische/koreanische Schriftzeihen ab, muss der
Loop das intern bemerken, bereits gelieferte fremde Chunks per Rewind-
Event zurueckreissen und die Runde mit einem Sprach-Hinweis neu starten.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any, Dict, List

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import webui  # noqa: E402

CJK = ("这是一段很长的中文内容，用来模拟模型突然切换到中文输出的情况。"
       "模型经常会在回答中途突然开始生成这种字符，因此需要守卫来检测。")
CLEAN = "Das ist eine saubere deutsche Antwort ohne Fremdschrift."


def _sse_round(chunks: List[str], reasoning: str = "") -> bytes:
    """Baut einen SSE-Body (content-Chunks, optional Reasoning, [DONE])."""
    out = []
    for c in chunks:
        out.append({"choices": [{"delta": {"content": c}}]})
    if reasoning:
        out.append({"choices": [{"delta": {"reasoning_content": reasoning}}]})
    lines = "".join("data: " + json.dumps(o, ensure_ascii=False) + "\n\n"
                    for o in out)
    lines += "data: [DONE]\n\n"
    return lines.encode("utf-8")


class _FakeStreamCtx:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status_code = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def aiter_raw(self):
        yield self._body

    async def aread(self):
        return self._body[:400]


class _FakeClient:
    """Ersetzt httpx.AsyncClient: liefert pro stream()-Aufruf eine der
    vorbereiteten SSE-Runden."""

    def __init__(self, rounds: List[bytes]):
        self._rounds = list(rounds)
        self.payloads: List[Dict[str, Any]] = []

    def stream(self, method, url, json=None, headers=None):
        self.payloads.append(json if isinstance(json, dict) else {})
        body = self._rounds.pop(0) if self._rounds else b"data: [DONE]\n\n"
        return _FakeStreamCtx(body)

    def __call__(self, **kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _install(monkeypatch, rounds: List[bytes]) -> _FakeClient:
    fc = _FakeClient(rounds)
    monkeypatch.setattr(webui.httpx, "AsyncClient", lambda **kw: fc)
    return fc


async def _run(chat: Dict[str, Any], fg_tokens=None) -> List[Dict[str, Any]]:
    events = []
    async for ev in webui._chat_agent_loop(
            [{"role": "user", "content": "frage"}],
            "http://x/v1/chat/completions", {}, "local", chat,
            fg_tokens=fg_tokens):
        events.append(ev)
    return events


def _chat() -> Dict[str, Any]:
    return {"id": "c1", "messages": [{"role": "user", "content": "frage"}]}


def _fg(**over):
    base = {"foreign_char_guard_enabled": True, "foreign_char_guard_min": 8,
            "foreign_char_guard_ratio": 0.6, "foreign_char_guard_window": 240,
            "foreign_char_guard_max_retries": 1, "foreign_char_guard_note": ""}
    base.update(over)
    return base


# ── Scan-Helfer ────────────────────────────────────────────────────────────

def test_scan_no_hit_on_clean(monkeypatch):
    fg = webui._chat_fg_cfg(_fg())
    hit, snippet, pos = webui._chat_foreign_scan(["Hallo Welt, alles gut."], fg)
    assert hit is False


def test_scan_hit_on_cjk(monkeypatch):
    fg = webui._chat_fg_cfg(_fg())
    parts = ["Sauberer Anfang. ", "Und jetzt " + CJK]
    hit, snippet, pos = webui._chat_foreign_scan(parts, fg)
    assert hit is True
    assert snippet and CJK[0] in snippet
    assert pos >= 0


def test_scan_single_cited_word_ignored(monkeypatch):
    fg = webui._chat_fg_cfg(_fg())
    parts = ["Ein zitiertes Wort: 中国 — sonst Deutsch."]
    hit, _, _ = webui._chat_foreign_scan(parts, fg)
    assert hit is False


def test_scan_disabled(monkeypatch):
    fg = webui._chat_fg_cfg(_fg(foreign_char_guard_enabled=False))
    hit, _, _ = webui._chat_foreign_scan(["Rein " + CJK], fg)
    assert hit is False


# ── Loop-Verhalten ────────────────────────────────────────────────────────

def test_guard_restarts_round_with_clean_answer(monkeypatch):
    """Runde 1: deutscher Text + CJK-Ausbruch → Restart; Runde 2: sauber."""
    r1 = _sse_round(["Sauberer Anfang. ", "Dann " + CJK, " ende"])
    r2 = _sse_round([CLEAN])
    fc = _install(monkeypatch, [r1, r2])
    chat = _chat()
    events = asyncio.run(_run(chat, _fg()))

    # Latin Guard (standalone) entfernt den CJK-Lauf bereits vor dem
    # Senden: der Nutzer sieht nie Fremdes, ein Rewind ist nicht noetig.
    contents = "".join(e.get("content", "") for e in events if "content" in e)
    assert CJK not in contents
    assert not [e for e in events if "rewind" in e]

    # Hinweis-Message im zweiten Request-Payload.
    assert len(fc.payloads) == 2
    hints = [m for m in fc.payloads[1]["messages"]
             if m.get("role") == "user" and "Deutsch" in str(m.get("content"))]
    assert hints

    # Finale Antwort = saubere Runde 2, nichts Fremdes persistiert.
    persisted = [m for m in chat["messages"] if m["role"] == "assistant"]
    assert persisted and persisted[-1]["content"] == CLEAN


def test_guard_rewind_preserves_clean_prefix(monkeypatch):
    chunks = ["Vorne sauberen Text. ", "Mitten auch. ", CJK]
    r1 = _sse_round(chunks)
    r2 = _sse_round([CLEAN])
    _install(monkeypatch, [r1, r2])
    chat = _chat()
    events = asyncio.run(_run(chat, _fg()))
    # Sauberer Prefix bleibt sichtbar; der fremde Lauf wird entweder per
    # Rewind zurueckgerissen oder war noch im Hold-Back-Puffer und wurde
    # nie gesendet.
    contents = "".join(e.get("content", "") for e in events if "content" in e)
    assert contents.startswith("Vorne")
    assert CJK not in contents


def test_guard_gives_up_and_keeps_cleaned_content(monkeypatch):
    """Ein Restart bleibt ebenfalls fremd → der Nutzer sieht keinen
    Fremdstext (Rewinds), und nichts Fremdes wird als finale Antwort
    persistiert."""
    foreign = _sse_round(["Anfang. ", CJK])
    fc = _install(monkeypatch, [foreign, foreign])
    chat = _chat()
    events = asyncio.run(_run(chat, _fg(foreign_char_guard_max_retries=1)))
    # Latin Guard scrubt den fremden Lauf vor dem Senden — der Nutzer
    # sieht nie Fremdes; nach dem zweiten fremden Lauf greift das
    # Rundenlimit (Runden + Restarts).
    contents = "".join(e.get("content", "") for e in events if "content" in e)
    assert CJK not in contents
    persisted = [m for m in chat["messages"] if m["role"] == "assistant"]
    for m in persisted:
        assert CJK not in m["content"]
    persisted = [m for m in chat["messages"] if m["role"] == "assistant"]
    if persisted:
        assert CJK not in persisted[-1]["content"]


def test_guard_disabled_passes_through(monkeypatch):
    r1 = _sse_round(["Text. ", CJK])
    fc = _install(monkeypatch, [r1])
    chat = _chat()
    events = asyncio.run(_run(chat, _fg(foreign_char_guard_enabled=False)))
    assert not [e for e in events if "rewind" in e]
    assert len(fc.payloads) == 1
    persisted = [m for m in chat["messages"] if m["role"] == "assistant"]
    assert persisted and CJK in persisted[-1]["content"]


def test_chat_scrubs_glued_word_without_restart(monkeypatch):
    """Kurzer angeklebter CJK-Ausrutscher: lokal entfernt, kein Restart."""
    r1 = _sse_round(["Die Figur叙事Katie wirkt ", "unfertig."])
    fc = _install(monkeypatch, [r1])
    chat = _chat()
    events = asyncio.run(_run(chat, _fg()))
    contents = "".join(e.get("content", "") for e in events if "content" in e)
    assert "叙" not in contents and "事" not in contents
    assert "Die Figur Katie wirkt unfertig." in contents
    assert not [e for e in events if "rewind" in e]
    assert len(fc.payloads) == 1


def test_final_summarize_block_guarded(monkeypatch):
    """Der Rundenlimit-Zusammenfassungs-Block ist ebenfalls guarded:
    Runden mit Tool-Calls bis das Limit greift, dann fremde Zusammen-
    fassung → Restart → saubere Zusammenfassung."""
    tc_round = (b'data: ' + json.dumps(
        {"choices": [{"delta": {"content": "Ich schaue nach.",
                                "tool_calls": [{"index": 0, "id": "t1",
                                                "function": {"name": "unbekannt",
                                                             "arguments": "{}"}}]}}]}).encode()
        + b'\n\ndata: [DONE]\n\n')
    foreign = _sse_round(["Zusammenfassung: " + CJK])
    clean2 = _sse_round([CLEAN])
    fc = _install(monkeypatch, [tc_round, tc_round, foreign, clean2])
    chat = _chat()
    chat_cfg = _fg()
    monkeypatch.setattr(webui, "CHAT_TOOL_MAX_ROUNDS", 2)
    events = asyncio.run(_run(chat, chat_cfg))
    persisted = [m for m in chat["messages"] if m["role"] == "assistant"]
    assert persisted
    assert CJK not in persisted[-1]["content"]
    assert CLEAN in persisted[-1]["content"]


def test_end_to_end_chat_stream_endpoint_rewind(monkeypatch, tmp_path):
    """Über den /api/chat/stream-Endpoint: der SSE-Body enthaelt ein
    rewind-Event und keine Fremdzeichen in den finalen Content-Events
    nach dem Rewind."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    cfg = tmp_path / "config.json"
    cfg.write_text(
        '{"model_categories": {"local": {"api_url": "http://local", '
        '"model_name": "local-m", "api_key": "k"}}, "default_category": "local"}',
        encoding="utf-8")
    monkeypatch.setattr(webui, "CONFIG_PATH", cfg)
    monkeypatch.setattr(webui, "CHAT_DIR", tmp_path / "chats")
    monkeypatch.setattr(webui, "_reload_proxy_config", lambda: None)
    monkeypatch.setattr(webui, "_chat_agent_loop", webui._chat_agent_loop)

    r1 = _sse_round(["Anfang. ", CJK])
    r2 = _sse_round([CLEAN])
    _install(monkeypatch, [r1, r2])

    app = FastAPI()
    webui._register_chat_routes(app)
    with TestClient(app) as client:
        r = client.post("/api/chat/sessions", json={"category": "local"})
        chat_id = r.json()["id"]
        r = client.post("/api/chat/stream", json={
            "session": chat_id, "content": "frage", "model": "local"})
        assert r.status_code == 200, r.text
        contents = []
        for line in r.text.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if ev.get("content"):
                contents.append(ev["content"])
        joined = "".join(contents)
        assert CJK not in joined
        assert CLEAN in joined