# Multi-Agent-System-using-LangGraph-MCP-Supervisor-Guardrails-HITL

TripMate AI is a travel planner built from several agents using LangGraph and MCP. A supervisor chooses which specialist agents a request needs, an input guardrail blocks unrelated or harmful requests, and a person reviews each draft before the final plan is written.

## Live demo

The app is deployed on Render:

- App: https://multi-agent-system-using-langgraph-mcp-drsy.onrender.com/
- Health check: https://multi-agent-system-using-langgraph-mcp-drsy.onrender.com/health

## Application workflow

![Animated TripMate AI workflow: the input guardrail checks the request, the supervisor agent decides which specialist agents run and which are skipped, the itinerary agent writes a draft, and a person reviews it. On approval the final agent writes the final plan. Feedback goes back through the guardrail to the supervisor, which picks agents again, and the revised draft returns for review until it is approved. Unrelated or harmful requests are blocked.](docs/workflow.svg)

## Features

- **Supervisor routing:** only the specialists a request needs are run.
- **Input guardrail:** checks requests and review feedback.
- **Human-in-the-loop:** feedback produces a revised draft for another review, repeating until approval.
- **Live data over MCP:** Tavily (hotels), AviationStack (flights) and a local OpenWeather server (weather).
- **Resumable reviews:** graph state is saved in PostgreSQL.
- **Tested delivery:** unit tests, promptfoo, DeepEval and Giskard run before deployment.

## Quick start

You need Python 3.11 or newer, a PostgreSQL database and a Groq API key. Flight data also needs [uv](https://docs.astral.sh/uv/) (`uvx`).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
Copy-Item .env.example .env         # then fill in your values
python app.py
```

Open http://127.0.0.1:8000.

With Docker:

```powershell
docker build -t tripmate .
docker run --env-file .env -p 8000:8000 tripmate
```

## API

| Method and path | Body | Purpose |
|---|---|---|
| `POST /api/travel` | `{"message": "...", "thread_id": "optional"}` | Start a plan. A thread ID that is reused starts a new plan. |
| `POST /api/travel/approve` | `{"thread_id": "...", "approved": true, "feedback": ""}` | Approve the draft, or reject it with feedback (required when rejecting). |
| `GET /health` | | Confirms the web app is running. It does not check the model, database or tools. |

When `requires_approval` is `true`, the response holds a draft in `itinerary`. Send it to `/api/travel/approve`. When it is `false`, `answer` holds the final result or the reason the request was blocked.

## Project structure

```text
.
├── app.py                  Entry point
├── tripmate/               Application package
│   ├── agents/             One module per agent
│   └── integrations/       External tools over MCP
├── templates/, static/     Web page
├── tests/                  Automated tests
├── evals/                  Model quality and safety checks
├── docs/                   Documentation and workflow diagram
└── .github/workflows/      CI/CD pipeline
```

A request passes through `api.py` → `service.py` → `graph.py` → `agents/`.

### Application core (`tripmate/`)

| File | Why it matters |
|---|---|
| [`__init__.py`](tripmate/__init__.py) | Marks the folder as a Python package. The `__init__.py` files in `agents/` and `integrations/` do the same. |
| [`api.py`](tripmate/api.py) | The web layer: serves the page and API endpoints, validates input, and hides internal error details from users. |
| [`service.py`](tripmate/service.py) | Starts a new plan or resumes one after review, and shapes the API response. |
| [`graph.py`](tripmate/graph.py) | Defines the workflow: which agent runs next, and how feedback loops back to the supervisor. |
| [`state.py`](tripmate/state.py) | Defines the data the agents share, the order specialists run in, and size limits for text reused in later prompts. |
| [`config.py`](tripmate/config.py) | Loads model and tool settings from environment variables and `.env`. |
| [`llm.py`](tripmate/llm.py) | Creates the shared Groq model and reads JSON from its replies. |
| [`persistence.py`](tripmate/persistence.py) | Connects to PostgreSQL and saves graph state, so a paused review can be resumed. |

### Agents (`tripmate/agents/`)

| File | Why it matters |
|---|---|
| [`supervisor.py`](tripmate/agents/supervisor.py) | Checks each request and piece of feedback with the guardrail, then chooses which specialists run. It blocks input it cannot check. |
| [`flight.py`](tripmate/agents/flight.py) | Gives flight guidance using AviationStack airport and airline data. |
| [`hotel.py`](tripmate/agents/hotel.py) | Searches for accommodation through Tavily. |
| [`weather.py`](tripmate/agents/weather.py) | Identifies the destination, then fetches its current weather and forecast. |
| [`budget.py`](tripmate/agents/budget.py) | Assesses costs and whether the trip fits the budget. |
| [`itinerary.py`](tripmate/agents/itinerary.py) | Combines the specialists' results into a draft, or revises the previous one. |
| [`review.py`](tripmate/agents/review.py) | Pauses the workflow until a person approves the draft or gives feedback. |
| [`final.py`](tripmate/agents/final.py) | Writes the final travel plan after approval. |

### External tools (`tripmate/integrations/`)

| File | Why it matters |
|---|---|
| [`mcp_client.py`](tripmate/integrations/mcp_client.py) | Connects to the Tavily, AviationStack and weather tools over MCP, and reports tool failures as errors. |
| [`weather_server.py`](tripmate/integrations/weather_server.py) | A local MCP server for OpenWeather. It runs as a separate process and keeps the API key's request URL out of error messages. |

### Web page

| File | Why it matters |
|---|---|
| [`templates/index.html`](templates/index.html) | The page layout: request box, agent plan, draft and review controls. |
| [`static/script.js`](static/script.js) | Calls the API, runs the review loop, sanitises model output before showing it, and handles copy and PDF download. |
| [`static/style.css`](static/style.css) | The page's appearance. |

### Tests (`tests/`)

These need no API keys, database or network.

| File | Why it matters |
|---|---|
| [`conftest.py`](tests/conftest.py) | Shared test setup: a fake model, fake hotel search and in-memory storage. |
| [`test_workflow.py`](tests/test_workflow.py) | Checks the full workflow, including repeated feedback and approval. |
| [`test_api.py`](tests/test_api.py) | Checks the web endpoints and input validation. |
| [`test_security.py`](tests/test_security.py) | Checks that the guardrail blocks input it cannot check, and that selected API, flight and weather errors hide internal details. |
| [`test_units.py`](tests/test_units.py) | Checks routing rules, JSON parsing and database URL handling. |

### Evals (`evals/`)

These call the real model and use Groq quota.

| File | Why it matters |
|---|---|
| [`app_under_test.py`](evals/app_under_test.py) | Lets the eval tools call the real agents, and stops a model outage from counting as a pass. |
| [`promptfooconfig.yaml`](evals/promptfooconfig.yaml) | Test cases for guardrail decisions and supervisor routing. |
| [`promptfoo_provider.py`](evals/promptfoo_provider.py) | Connects promptfoo to the application. |
| [`test_deepeval.py`](evals/test_deepeval.py) | Uses DeepEval to check that drafts follow the request. |
| [`giskard_checks.py`](evals/giskard_checks.py) | Uses Giskard to check that attack prompts are blocked and drafts do not claim bookings. |
| [`requirements.txt`](evals/requirements.txt) | Packages needed for the evals. |

### Setup, delivery and documentation

| File | Why it matters |
|---|---|
| [`app.py`](app.py) | Starts the app locally and provides `app` for `uvicorn app:app`. |
| [`requirements.txt`](requirements.txt) | Packages needed to run the app, with fixed versions. |
| [`requirements-dev.txt`](requirements-dev.txt) | The app's packages plus the test runner. |
| [`.env.example`](.env.example) | Template of settings. Copy it to `.env` for your own values, and never commit that file. |
| [`Dockerfile`](Dockerfile) | Builds the app's container image. It does not install `uv`, so flight lookups are unavailable in that image. |
| [`.dockerignore`](.dockerignore) | Keeps `.env` and virtual environments out of the Docker image. |
| [`.gitignore`](.gitignore) | Keeps local and generated files, such as `.env` and caches, out of Git. |
| [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml) | Runs tests and evals, then deploys `main` to Render if they pass. |
| [`.vscode/settings.json`](.vscode/settings.json) | Python settings for VS Code. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Explains the design, error handling and known limitations. |
| [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) | Explains settings, testing, deployment and troubleshooting. |
| [`docs/workflow.svg`](docs/workflow.svg) | The animated workflow diagram shown above. |
| [`docs/TripMate-AI.md`](docs/TripMate-AI.md) | A prompt for an AI coding assistant to recreate this project. |
| [`demo.excalidraw`](demo.excalidraw) | An editable Excalidraw sketch of the project's stages. |
| [`CLAUDE.md`](CLAUDE.md) | Guidance for the Claude Code assistant when working in this repository. |
| [`LICENSE`](LICENSE) | The project's license (Apache 2.0). |

## Documentation

- [Architecture](docs/ARCHITECTURE.md): the graph, agents, state, error handling and known limitations.
- [Development and operations](docs/DEVELOPMENT.md): settings, testing, adding an agent, CI/CD, deployment and troubleshooting.

## Contributing

Contributions are welcome. Run the tests before opening a pull request:

```powershell
pip install -r requirements-dev.txt
python -m pytest tests
```

## License

See [LICENSE](LICENSE).
