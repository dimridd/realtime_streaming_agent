"""
Builds docs/demo/index.html: the guided demo as ONE self-contained file that replays a recorded run.
No server is needed. It opens straight from disk or from GitHub Pages.

Re-recording (only needed after changing the pipeline):
  1. uvicorn main:app --port 8000
  2. open http://localhost:8000/demo?record=1&autoplay=1 and wait for the walkthrough to finish;
     the browser downloads recording.json
  3. move it to docs/demo/recording.json
  4. python scripts/build_static_demo.py
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build(recording: Path, out: Path) -> None:
    page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    data = json.dumps(json.loads(recording.read_text(encoding="utf-8")), separators=(",", ":"))
    data = data.replace("</", "<\\/")                      # never close the <script> tag early
    marker = "<script>\nconst TENANT"
    if marker not in page:
        raise SystemExit("static/index.html changed: cannot find the main <script> block")
    page = page.replace(marker, f"<script>window.MIKI_RECORDING = {data};</script>\n{marker}", 1)
    page = page.replace("<title>Miki · Guided demo</title>", "<title>Miki · Guided demo (recorded run)</title>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", default=str(ROOT / "docs" / "demo" / "recording.json"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "demo" / "index.html"))
    args = ap.parse_args()
    build(Path(args.recording), Path(args.out))
