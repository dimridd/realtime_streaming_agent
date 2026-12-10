"""End-to-end through the unchanged production entry point: src/apps/routes.py WebSocket."""
import time

import pytest
from fastapi.testclient import TestClient

import main
from src.config import confy
from src.core.demo_script import payload

WS = "/api/miki/v2/ws/summarizer"


@pytest.fixture()
def client():
    with TestClient(main.app) as c:
        yield c


def recv_until(ws, kind, limit=60):
    seen = []
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == "ping":
            continue
        seen.append(msg)
        if msg["type"] == kind:
            return seen
    raise AssertionError(f"no {kind!r} in {seen}")


def say(ws, speaker, text, meeting, interrupted=False):
    ws.send_json(payload(speaker, text, interrupted=interrupted, meeting_id=meeting))


def wait_for_kb(client, url_part, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if any(url_part in d["url"] for d in client.get("/debug/knowledge").json()["documents"]):
            return
        time.sleep(0.05)
    raise AssertionError(f"{url_part} never ingested")


PRODUCTION_ROUTES_SHA256 = "b33effb5e1282e489dd1dc659cc0a1c46ebe342909f70b8561effc2b436106aa"


def test_routes_py_is_byte_identical_to_production():
    import hashlib
    from src.config import BASE_DIR
    assert hashlib.sha256((BASE_DIR / "src/apps/routes.py").read_bytes()).hexdigest() == PRODUCTION_ROUTES_SHA256


def test_health_route_unchanged(client):
    assert client.get("/").json() == {"status": "Healthy"}


def test_full_meeting_flow(client):
    m = "ws-flow"
    with client.websocket_connect(WS) as ws:
        say(ws, "Raj", "Our NRR last year was 118 percent and the budget for the pilot is 50k.", m)
        msgs = recv_until(ws, "miki_result")
        assert msgs[-1]["data"]["contains_miki"] is False

        # Phase I runs in the background: KeyBERT stand-in -> Tavily -> CVA -> Astra
        wait_for_kb(client, "net-revenue-retention")

        say(ws, "Priya", "Hey Miki, what is the budget for the pilot?", m)
        msgs = recv_until(ws, "idle")
        answer = " ".join(x["data"] for x in msgs if x["type"] == "active")
        assert "50k" in answer
        traces = [x["data"] for x in msgs if x["type"] == "agent_trace"]
        assert traces[0]["node"] == "route_query"
        assert any(t.get("mode") == "fast-path" for t in traces)

        say(ws, "Raj", "Hey Miki, what does NRR mean?", m)
        msgs = recv_until(ws, "idle")
        assert "Net Revenue Retention" in " ".join(x["data"] for x in msgs if x["type"] == "active")

    verdicts = client.get("/debug/knowledge").json()["verdicts"]
    assert any(v["url"].endswith("nrr-hacks") and v["ingestion_decision"] == "skip" for v in verdicts)


def test_mention_without_request_is_not_answered(client):
    with client.websocket_connect(WS) as ws:
        say(ws, "Priya", "I told Mickey about the rollout yesterday.", "ws-mention")
        msg = recv_until(ws, "miki_result")[-1]["data"]
        assert msg["contains_miki"] is True and msg["miki_answerable"] == 0


def test_pause_command(client):
    with client.websocket_connect(WS) as ws:
        say(ws, "Raj", "Miki, pause.", "ws-pause")
        assert recv_until(ws, "pause")[-1]["type"] == "pause"


def test_question_containing_command_word_is_not_a_command(client):
    with client.websocket_connect(WS) as ws:
        say(ws, "Raj", "Our NRR last year was 118 percent.", "ws-close")
        recv_until(ws, "miki_result")
        say(ws, "Raj", "Hey Miki, when did we close the NRR review?", "ws-close")
        types = [x["type"] for x in recv_until(ws, "idle")]
        assert "pause" not in types and "active" in types


def test_barge_in_stops_answer_mid_stream(client, monkeypatch):
    monkeypatch.setattr(confy, "OFFLINE_SENTENCE_DELAY", 0.3)
    m = "ws-barge"
    with client.websocket_connect(WS) as ws:
        for text in ["Thanks for joining everyone.", "The budget for the pilot is 50k.",
                     "Security needs the SOC 2 report.", "Legal reviews the contract on Friday."]:
            say(ws, "Raj", text, m)
            recv_until(ws, "miki_result")
        say(ws, "Priya", "Miki, summarize the meeting so far.", m)
        recv_until(ws, "active")                                   # Miki has started speaking
        say(ws, "Raj", "Sorry to cut in.", m, interrupted=True)    # human talks over Miki
        msgs = recv_until(ws, "interrupted")
        assert "idle" not in [x["type"] for x in msgs]
    time.sleep(0.5)
    assert client.get(f"/debug/meetings/{m}").json()["answers"] == []   # interrupted answers are not persisted


def test_invalid_tenant_rejected(client):
    with client.websocket_connect(WS) as ws:
        ws.send_json(payload("Raj", "Hello.", tenant="unknown-co", meeting_id="ws-bad"))
        assert recv_until(ws, "error")[-1]["data"] == "Invalid tenant"
