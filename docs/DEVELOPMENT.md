# Development and operations

## Settings

Settings come from environment variables or `.env` (see [.env.example](../.env.example)). Environment variables take priority. They are read in `tripmate/config.py`, except `DATABASE_URL`, which `persistence.py` reads when it connects. The weather MCP server runs as its own process and reads `OPENWEATHER_API_KEY` itself.

| Name | Required | Default |
|---|---|---|
| `GROQ_API_KEY`, `GROQ_MODEL` | Yes | |
| `DATABASE_URL` | To run the app | |
| `GROQ_BASE_URL` | No | `https://api.groq.com` (a trailing `/openai/v1` is removed) |
| `GROQ_TEMPERATURE` | No | `0` |
| `LLM_MAX_RETRIES` | No | `6` (evals use `8`) |
| `TAVILY_API_KEY`, `AVIATION_STACK_API_KEY`, `OPENWEATHER_API_KEY` | For live data | |

## Testing

### Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest tests
```

They use a fake model, fake hotel search and in-memory checkpoints, so they need no keys, database or network. Run them with `python -m pytest tests`, not plain `pytest`, which would also collect the evals.

### Evals

These call the real model and use Groq quota. They need `GROQ_API_KEY` and `GROQ_MODEL`, and Python 3.12 or newer. A separate virtual environment keeps their packages apart from the app.

| Tool | File | Checks |
|---|---|---|
| promptfoo | `evals/promptfooconfig.yaml` | Guardrail decisions and supervisor routing |
| DeepEval | `evals/test_deepeval.py` | Whether drafts follow the request |
| Giskard | `evals/giskard_checks.py` | Attack prompts are blocked; drafts do not claim bookings |

```powershell
pip install -r evals/requirements.txt
npx -y promptfoo@0.126.0 eval -c evals/promptfooconfig.yaml --max-concurrency 1   # Node 22.22+
python -m pytest evals/test_deepeval.py
python evals/giskard_checks.py
```

Model output varies, so a model-judged check can fail without a code change. Read the reason before rerunning.

## Adding a specialist agent

1. Add a module in `tripmate/agents/` with a function that takes `TravelState` and returns only the fields it changes. Call the model through `llm.chat_model` and tools through the `mcp_client` module, so tests can replace them. Use `request_text(state)` so review feedback is included.
2. Add its result field to `TravelState`, and reset it in `service.run_travel_agent`.
3. Add its name to `AGENT_ORDER`, before `itinerary_agent`.
4. In `graph.py`, add it to `ROUTE_MAP`, register the node and add its conditional edge.
5. Describe it in the supervisor prompt in `agents/supervisor.py`.
6. Include its result in the later agent prompts and `short_results`.
7. Add its label to `AGENT_LABELS` in `static/script.js`, and expose the result in `service._serialize_result` if the page needs it.
8. Add tests and a routing case in `evals/promptfooconfig.yaml`.

## Logging

The app logs to standard output at `INFO` level. Agent fallbacks are logged as warnings or errors, and API failures include a stack trace. Raw AviationStack data is logged only at `DEBUG` level.

## CI/CD

[`.github/workflows/ci-cd.yml`](../.github/workflows/ci-cd.yml) runs on pushes and pull requests to `main`, and manually.

```text
tests -> evals (promptfoo, DeepEval, Giskard) -> deploy to Render
```

Deployment runs only from `main`, after every earlier step passes, and requests the tested commit.

| GitHub setting | Kind | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Secret | Evals |
| `RENDER_DEPLOY_HOOK_URL` | Secret | Deployment. Anyone with this URL can deploy. |
| `GROQ_MODEL` | Variable, optional | Defaults to `openai/gpt-oss-120b` |

Adding `[skip ci]` to a commit message skips the pipeline. `[skip render]` stops Render's own auto-deploy. Use them only for changes that do not affect the app.

## Deployment (Render)

1. Set the settings above as environment variables in the service. `.env` is not committed or copied into the Docker image.
2. Use the same `GROQ_MODEL` as CI.
3. Set **Auto-Deploy** to **Off**, so only the pipeline deploys.
4. Start command, if not using the Dockerfile: `uvicorn app:app --host 0.0.0.0 --port $PORT`.

The deploy step only starts a deployment. Check in the Render dashboard that it becomes live, then try a request, send feedback and approve the new draft. To roll back, redeploy an earlier successful deploy from the dashboard.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `GROQ_API_KEY is missing` or `GROQ_MODEL is not set` | Set it in `.env` or the environment. |
| `DATABASE_URL is missing` | Set a PostgreSQL URL. For a local server without SSL, add `?sslmode=disable`. |
| Groq `429` mentioning tokens per minute | Wait; the client retries automatically. |
| Groq `429` mentioning tokens per day | The daily quota is used up. Wait for it to recover or upgrade the plan. The app, evals and local runs on one account share it. |
| Groq `413 Request too large` | One request exceeds the per-minute limit. Shorten tool results or use a plan with a higher limit. |
| `uvx was not found` | Install uv. |
| "The safety check could not be completed" | The guardrail's model call or reply failed, so the request was blocked. The log shows the cause, often a Groq quota error. |
| "Something went wrong while processing your request" | The API hides error details from clients. Check the application log. |
