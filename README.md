# Miki – Real-Time Meeting Assistant

> **Note:** This repository is a demo that walks through the architecture and agent flow end to end.
> It is not the production system. Storage, search and classifiers default to lightweight local stand-ins,
> and the sample data is synthetic.

Miki joins live meetings over a WebSocket, follows the conversation and answers questions addressed to it
("Hey Miki, what does NRR mean?") in real time. Answers stream back sentence by sentence and stop immediately
if a participant interrupts.

The per-token path (sentence building, wake word, answerability classifier, interruption handling) is plain
Python so it stays within milliseconds. LangGraph orchestrates the two parts that need decisions:
background knowledge building and answer generation.

## Demo

![Guided demo](docs/demo.gif)

**Run it without any setup:** open [`docs/demo/index.html`](docs/demo/index.html) in a browser (download the
repo and double-click the file). It's a self-contained replay of a real run of the pipeline and needs no
server. If GitHub Pages is enabled for this repo (Settings → Pages → branch `main`, folder `/docs`), it's
also served at `https://<username>.github.io/<repo>/demo/`.

Click **▶ Play all** to run the whole walkthrough, or **⏭ Next step** to go one line at a time. The demo plays a
12-step sales call and shows how each line moves through Miki:

- **Flow diagram (top):** the Phase I and Phase II pipelines. Components light up as events arrive: blue while
  running, green when passed, red when rejected or failed, faded when skipped.
- **Narration:** what to watch for at each step, then a summary of what actually happened.
- **Answer graph runs:** one card per question, showing the route, each source tried with its grade,
  any fallbacks, and where the answer came from.
- **Context Verification Agent:** every ingest / skip decision, with its reason.

| Steps | What they show |
|---|---|
| 1–4 | Phase I: domain terms are researched, the verification agent filters out spam and generic claims, and a query is rewritten when every result is rejected |
| 5 | A mention of Miki that isn't a request is filtered out by the classifier |
| 6–10 | Phase II routes: intro, transcript (fast path), knowledge base, a fallback chain (AstraDB ✗ → transcript ✗ → Tavily ✓), and a recap |
| 11–12 | Interruptions: the "Miki, stop" voice command, and a participant talking over Miki |

## Architecture

![Miki architecture](docs/architecture.png)

### Agentic components

| Component | Graph | Type | Role |
|---|---|---|---|
| Context Verification Agent | Knowledge graph | LLM agent | Checks each retrieved web page for relevance, usefulness and evidence quality before it is stored in AstraDB. Runs once per page, in parallel. |
| Query Rewrite Agent | Knowledge graph | LLM agent | If every page for a query is rejected, writes a better query and retries once. |
| Grader Agent | Answer graph | LLM agent | Scores the retrieved context (0–10) before Miki answers. Clear keyword matches take a fast path with no LLM call. |
| Fallback | Answer graph | Conditional edge | Tries the next source (transcript → AstraDB → Tavily), then answers honestly that nothing was found. |
| Router, classifier, interruption handling | – | Deterministic | Latency-critical steps that run on every token. |

Each agent falls back to a rule-based heuristic if the LLM is unavailable, so a failed call never stops the meeting.

### Request flow

```
WebSocket  /api/miki/v2/ws/summarizer                         src/apps/routes.py
  └─ process_tokens_and_summarize                             src/core/utils.py
       ├─ sentence complete → wake word → FastText | RoBERTa
       ├─ "Miki, pause / leave" or is_interrupted → Redis STOP
       └─ answerable → handle_new_request → answer graph        src/agents/answer_graph.py
  └─ process_sentence_to_kb_pipeline (background task)        src/core/database.py
       └─ knowledge graph                                       src/agents/knowledge_graph.py
```

**Answer graph:** `route_query → retrieve → grade_context → (retrieve next source | generate) → persist`

**Knowledge graph:** `extract_keyphrases → check_kb_relevancy → search_web → verify_document ×N → decide → (ingest | rewrite_query → search_web)`

Answers are sent back as `active` messages, followed by `idle`. If Miki is interrupted, the client gets `interrupted` instead.

## Project structure

```
main.py                     FastAPI app
src/
  apps/routes.py            WebSocket endpoint, heartbeat, request loop
  apps/debug_routes.py      demo page and inspection endpoints
  core/utils.py             token processing, wake word, classifier ensemble, commands
  core/database.py          tenants, AstraDB index, Mongo, background pipeline
  core/models.py            FastText / RoBERTa loading and prediction
  core/search_engine.py     Tavily search
  agents/state.py           graph state and reducers
  agents/answer_graph.py    Phase II graph
  agents/knowledge_graph.py Phase I graph
  agents/context_verification.py
  agents/llm.py             LLM client and agent runner
  prompts/summarizer.yaml   prompt templates
static/index.html           demo console
scripts/simulate_meeting.py replays a sample meeting
tests/
```

## Getting started

Requires Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

uvicorn main:app --port 8000
```

With the server running, open `http://localhost:8000/demo`. This is the same guided demo, but connected to the
live backend, so you can also type your own lines in the meeting panel (for example, "Hey Miki, what is ARR?").

To replay the sample meeting in the terminal instead:

```powershell
python scripts\simulate_meeting.py
```

To run the tests:

```powershell
pytest -q
```

To re-record the offline demo after changing the pipeline:
1. Open `http://localhost:8000/demo?record=1&autoplay=1` and let the walkthrough finish. The browser downloads `recording.json`.
2. Move that file to `docs/demo/recording.json`.
3. Run `python scripts\build_static_demo.py`.

Without API keys the app runs locally, using rule-based classifiers, in-memory Redis, AstraDB and Mongo stores, and a small local web corpus.
To use the real services, copy `.env.example` to `.env` and set `OPENAI_API_KEY` and `TAVILY_API_KEY`.
The other services are configured there too (`REDIS_HOST` for Redis, `MODEL_ID` for the classifier model).

## Endpoints

| Endpoint | Description |
|---|---|
| `WS /api/miki/v2/ws/summarizer` | Meeting stream |
| `GET /` | Health check |
| `GET /demo` | Demo console |
| `GET /debug/status` | Which backends are active |
| `GET /debug/knowledge` | Knowledge-base contents and verification decisions |
| `GET /debug/graphs/{answer\|knowledge}` | Graph structure, generated by LangGraph |

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` / `OPENAI_MODEL` | – / `gpt-4o` | Agents and answer generation |
| `TAVILY_API_KEY` | – | Web search |
| `REDIS_HOST` | – | STOP signal store |
| `MODEL_ID`, `HF_TOKEN` | – | RoBERTa answerability classifier |
| `MIKI_GRADE_THRESHOLD` | `5` | Minimum grade to answer from a source |
| `MIKI_FAST_PATH_COVERAGE` | `0.8` | Keyword coverage that skips the grader LLM |
| `MIKI_MAX_QUERY_REWRITES` | `1` | Retry budget for the Query Rewrite Agent |
| `MIKI_KB_MIN_SIMILARITY` | `0.67` | AstraDB similarity treated as "already known" |
| `MIKI_EMIT_AGENT_TRACE` | `true` | Send graph decisions to the client |

The monitoring and drift-detection layers at the bottom of the diagram are a separate project and are not included in this repository.
