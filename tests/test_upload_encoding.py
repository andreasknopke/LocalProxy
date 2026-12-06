"""Tests fuer die Encodings-Erkennung beim Chat-Datei-Upload.
Hintergrund: Windows-Dateien liegen oft in cp1252/iso-8859-1 vor; ein
reines UTF-8-Decode mit errors='replace' liefert dann Buchstabensalat
statt Umlauten. Prueft sowohl die Decoder-Helfer als auch, dass der
Chat-Upload-Endpunkt cp1252-Inhalt unveraendert an den Agenten weiterleitet."""
import base64
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import webui


def _cp1252(text: str) -> bytes:
    return text.encode("cp1252")


def test_cp1252_file_keeps_umlauts():
    raw = _cp1252("Grüße aus Köln – Straße, Damm, Ärger\n")
    text, enc = webui._decode_text_bytes(raw)
    assert enc in ("cp1252", "iso-8859-1", "Windows-1252")
    assert "Grüße" in text and "Straße" in text and "Ärger" in text


def test_plain_utf8_still_detected():
    raw = "Grüße über UTF-8 ✓\n".encode("utf-8")
    text, enc = webui._decode_text_bytes(raw)
    assert enc == "utf-8"
    assert text.startswith("Grüße")


def test_utf8_bom_is_stripped():
    raw = "\ufeffGrüße\n".encode("utf-8")
    text, enc = webui._decode_text_bytes(raw)
    assert enc == "utf-8-sig"
    assert text == "Grüße\n"


def test_ascii_unaffected():
    raw = b"log line: value=42 ok\n"
    text, enc = webui._decode_text_bytes(raw)
    assert text.strip() == "log line: value=42 ok"
    assert enc in ("utf-8", "ascii")


def test_latin1_file_keeps_umlauts():
    raw = "Maßgabe für Paris café".encode("iso-8859-1")
    text, enc = webui._decode_text_bytes(raw)
    assert enc in ("cp1252", "iso-8859-1")
    assert "Maßgabe" in text and "café" in text


def test_misdecoded_utf8_is_not_returned_as_is():
    # cp1252-Bytes, die als UTF-8 mit replacement gelesen wuerden.
    raw = _cp1252("schön")
    text, _ = webui._decode_text_bytes(raw)
    assert text == "schön"


def test_binary_garbage_falls_back_without_crash():
    raw = bytes(range(256)) * 4
    text, enc = webui._decode_text_bytes(raw)
    assert isinstance(text, str)
    assert isinstance(enc, str) and enc

# ── Ende-zu-Ende ueber /api/chat/stream: cp1252-Inhalt muss als
#    Text-Part im Chat-Verlauf landen, nicht als UTF-8-Ersatzzeichen. ──

@pytest.fixture
def _chat_env(monkeypatch, tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(
        '{"model_categories": {"local": {"api_url": "http://local", '
        '"model_name": "local-m", "api_key": "k"}}, "default_category": "local"}',
        encoding="utf-8")
    monkeypatch.setattr(webui, "CONFIG_PATH", cfg)
    monkeypatch.setattr(webui, "CHAT_DIR", tmp_path / "chats")
    monkeypatch.setattr(webui, "_reload_proxy_config", lambda: None)
    seen = {}

    async def _fake_loop(messages, url, headers, identifier, chat,
                         fg_tokens=None):
        seen["messages"] = messages
        yield {"result": "ok"}

    monkeypatch.setattr(webui, "_chat_agent_loop", _fake_loop)
    app = FastAPI()
    webui._register_chat_routes(app)
    with TestClient(app) as client:
        yield client, seen


def test_upload_cp1252_preserves_umlauts(_chat_env):
    client, seen = _chat_env
    r = client.post("/api/chat/sessions", json={"category": "local"})
    assert r.status_code == 200
    chat_id = r.json()["id"]

    raw = "Grüße aus Köln – Straße".encode("cp1252")
    r = client.post("/api/chat/stream", json={
        "session": chat_id,
        "content": "Was steht in der Datei?",
        "model": "local",
        "files": [{"name": "notiz.txt", "mime": "text/plain",
                   "data": base64.b64encode(raw).decode("ascii")}],
    })
    assert r.status_code == 200, r.text
    body = "".join(line[len("data: "):] for line in r.text.splitlines()
                   if line.startswith("data: ") and line != "data: [DONE]")
    assert "ok" in body

    prompt = " ".join(json.dumps(m, ensure_ascii=False) for m in seen["messages"])
    assert "Grüße aus Köln – Straße" in prompt
    assert "Ã¤" not in prompt
    assert "(cp1252 dekodiert)" in prompt
