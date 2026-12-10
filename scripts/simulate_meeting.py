"""
Replays the demo meeting through the production WebSocket protocol and prints what Miki does.

    python scripts/simulate_meeting.py                         # in-process (no server needed)
    python scripts/simulate_meeting.py --url ws://localhost:8000/api/miki/v2/ws/summarizer
"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.demo_script import DEMO_MEETING, DEMO_SCRIPT, payload  # noqa: E402

ANSWER_END = {"idle", "interrupted", "pause", "drop", "error"}


def show(msg):
    t, d = msg["type"], msg.get("data")
    if t == "miki_result":
        if d["contains_miki"]:
            print(f"   [gate] contains_miki=True answerable={d['miki_answerable']}")
    elif t == "agent_trace":
        print("   [graph] " + ", ".join(f"{k}={v}" for k, v in d.items()))
    elif t == "active":
        print(f"   MIKI: {d}")
    elif t != "ping":
        print(f"   [{t}] {d or ''}")


def expects_answer(text):
    low = text.lower()
    return "miki" in low and not low.startswith("i told")


def run_inprocess(meeting):
    from fastapi.testclient import TestClient
    import main

    with TestClient(main.app) as client, client.websocket_connect("/api/miki/v2/ws/summarizer") as ws:
        for speaker, text in DEMO_SCRIPT:
            print(f"\n{speaker}: {text}")
            ws.send_json(payload(speaker, text, meeting_id=meeting))
            sentences_left = len(re.findall(r"[.!?]", text))
            while True:
                msg = ws.receive_json()
                if msg["type"] == "ping":
                    ws.send_json({"type": "pong"})
                    continue
                show(msg)
                sentences_left -= msg["type"] == "miki_result"
                if (expects_answer(text) and msg["type"] in ANSWER_END) or \
                   (not expects_answer(text) and sentences_left == 0):
                    break
            if not expects_answer(text):
                time.sleep(0.3)          # let Phase I (background) finish before the next line
        kb = client.get("/debug/knowledge").json()
        print("\n=== Phase I: Context Verification Agent verdicts ===")
        for v in reversed(kb["verdicts"]):
            print(f"  round {v['round']} | {v['ingestion_decision']:6} | {v['evidence_type']:18} | {v['url']}")
        print(f"\nKnowledge base now holds {len(kb['documents'])} chunk(s).")


async def run_live(url, meeting):
    import websockets  # type: ignore

    async with websockets.connect(url) as ws:
        for speaker, text in DEMO_SCRIPT:
            print(f"\n{speaker}: {text}")
            await ws.send(json.dumps(payload(speaker, text, meeting_id=meeting)))
            deadline = time.time() + (20 if expects_answer(text) else 1.0)
            while time.time() < deadline:
                try:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=deadline - time.time()))
                except asyncio.TimeoutError:
                    break
                if msg["type"] == "ping":
                    await ws.send(json.dumps({"type": "pong"}))
                    continue
                show(msg)
                if expects_answer(text) and msg["type"] in ANSWER_END:
                    break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--meeting", default=f"{DEMO_MEETING}-{int(time.time())}")
    args = ap.parse_args()
    if args.url:
        asyncio.run(run_live(args.url, args.meeting))
    else:
        run_inprocess(args.meeting)
