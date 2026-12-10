"""The offline demo (docs/demo/index.html) must be a self-contained replay of a complete recorded run."""
import json

from scripts.build_static_demo import ROOT, build


def test_recording_covers_the_whole_walkthrough():
    rec = json.loads((ROOT / "docs" / "demo" / "recording.json").read_text(encoding="utf-8"))
    sends = [e for e in rec["events"] if e["kind"] == "send"]
    types = {e["msg"]["type"] for e in rec["events"] if e["kind"] == "recv"}
    assert len(sends) == 14                                   # 12 steps + 2 interruptions
    assert {"miki_result", "agent_trace", "active", "idle", "interrupted", "pause"} <= types
    assert any(f["path"] == "/debug/knowledge" and f["data"]["runs"] for f in rec["fetches"])


def test_static_page_embeds_recording(tmp_path):
    out = tmp_path / "index.html"
    build(ROOT / "docs" / "demo" / "recording.json", out)
    html = out.read_text(encoding="utf-8")
    assert "window.MIKI_RECORDING = {" in html
    assert "</script>" not in html.split("window.MIKI_RECORDING = ", 1)[1].split(";</script>", 1)[0]
    assert html == (ROOT / "docs" / "demo" / "index.html").read_text(encoding="utf-8")   # committed copy is up to date
