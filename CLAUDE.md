# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

TripMate AI is a LangGraph multi-agent travel planner served by FastAPI. Details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (graph, state, known limitations) and [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) (settings, CI/CD, deployment, troubleshooting).

## Commands

```powershell
pip install -r requirements-dev.txt
python app.py                      # http://127.0.0.1:8000; needs .env (see .env.example)

python -m pytest tests             # no keys, database or network needed
python -m pytest tests/test_workflow.py::test_approval_runs_only_the_final_agent
python -m pytest tests -k feedback

python -m compileall -q app.py tripmate evals tests   # same check as CI; no linter is configured
```

Always pass `tests` to pytest. A bare `pytest` also collects `evals/`.

Evals call the real Groq model. They need Python 3.12+ and are best installed in a separate virtual environment:

```powershell
pip install -r evals/requirements.txt
npx -y promptfoo@0.126.0 eval -c evals/promptfooconfig.yaml --max-concurrency 1   # Node 22.22+
python -m pytest evals/test_deepeval.py
python evals/giskard_checks.py
```

## Before using shared resources

- **A push to `main` can deploy to production.** The pipeline runs tests, then evals, then calls the Render deploy hook. For changes that don't affect the app, `[skip ci] [skip render]` in the commit message prevents this.
- **Groq quota is limited and may be shared.** Evals, local runs, CI and the live app can draw on one account, which has per-minute, per-request and per-day token limits. Use `tests/` first and run evals only when model behaviour matters.
- **The `DATABASE_URL` in `.env` may be the deployed Render database.** Running the app locally creates checkpoint tables and writes threads there.

## Architecture

`api.py` → `service.py` → `graph.py` → `agents/`, all under `tripmate/`. `app.py` at the root only exposes `app` for `uvicorn app:app`, which the Dockerfile uses.

**Control flow spans `graph.py`, `agents/supervisor.py` and `agents/review.py`:**

- The `supervisor` node does two model calls: the input guardrail, then routing. It picks specialists, which run in `AGENT_ORDER`; each conditional edge skips to the next selected one. The itinerary agent always runs for an allowed request.
- `human_approval` pauses with `interrupt()` (never wrap it in `try`). `service.resume_travel_agent` resumes it. Approval goes to `final_agent`; feedback goes **back to the supervisor**, so one request can pass through the graph many times.
- On review rounds, `feedback_history` is non-empty and changes behaviour: agents read `request_text(state)` (request plus feedback) instead of `user_query`, results from unselected specialists stay in state, and blocked feedback is removed and returns to `human_approval` with the old draft.
- Revision and final prompts are trimmed with `short_results` and `DRAFT_CHAR_LIMIT` to fit Groq's per-request limit. First drafts are not trimmed.
- The front end (`static/script.js`) depends on `requires_approval` to decide whether to show the review panel again.

**State** is checkpointed in PostgreSQL by `thread_id`. The web page reuses thread IDs, so `service.run_travel_agent` explicitly resets state fields. A new `TravelState` field must be reset there too. The full list of steps for adding an agent is in `docs/DEVELOPMENT.md`.

**Import behaviour:** `tripmate.llm` creates the model on import and raises without `GROQ_API_KEY` and `GROQ_MODEL`. `config.py` loads `.env` without overriding real environment variables. The database connection is made only by `service.get_graph()` (called at web startup), so agents and evals import without one.

**Test seams:** call the model as `llm.chat_model` and tools as `mcp_client.<function>`, through the module. `tests/conftest.py` and `evals/` rely on this; importing those names directly would bypass the fakes.

**Fallbacks:** if its model call or reply fails, the guardrail blocks the request (fail closed), while routing selects every agent. Evals must go through `evals/app_under_test.run_supervisor`, which raises on these fallbacks so that an outage can't pass. The hotel, weather and flight agents turn tool errors into fixed text.

**Keep error text on the server:** agent results and API responses reach the browser, so never put exception text in them. The MCP client must keep `handle_tool_errors=False`; the default returns error text as a tool result. In `static/script.js`, anything added as HTML must go through DOMPurify.

**MCP:** `integrations/mcp_client.py` uses Tavily over HTTP, AviationStack through `uvx` (not installed by the Dockerfile) and `integrations/weather_server.py` as a stdio subprocess. The weather server is launched by file path and must not import `tripmate`.

**Workflow diagram:** `docs/workflow.svg` is an animated diagram shown in the README. Update it and its alt text when graph routing changes.
