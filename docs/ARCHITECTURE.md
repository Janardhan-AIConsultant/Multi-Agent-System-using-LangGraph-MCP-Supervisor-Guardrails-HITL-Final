# Architecture

See the [animated workflow](workflow.svg) for an overview.

## Layers

| Layer | Module | Responsibility |
|---|---|---|
| Web | `tripmate/api.py` | HTTP requests, input validation, page and static files |
| Service | `tripmate/service.py` | Start or resume a graph run and shape the response |
| Orchestration | `tripmate/graph.py` | Nodes, edges and routing rules |
| Agents | `tripmate/agents/` | One step of work each |
| Shared | `tripmate/state.py`, `llm.py`, `config.py` | State, model access, settings |
| Infrastructure | `tripmate/persistence.py`, `integrations/` | Database and external tools |

Dependencies point downward: the API calls the service, the service runs the graph, and the graph calls agents.

The database connection and compiled graph are created on first use (`service.get_graph()`). The web app does this at startup, so a bad database setting fails immediately. Importing the agents needs no database, which keeps tests and evals simple.

## Graph

```text
START -> supervisor
supervisor -> guardrail_blocked -> END          request not allowed
supervisor -> human_approval                    review feedback not allowed
supervisor -> first selected specialist
specialist -> next selected specialist -> ... -> itinerary_agent
itinerary_agent -> human_approval               graph pauses here
human_approval -> supervisor                    feedback
human_approval -> final_agent -> END            approval
```

Specialists always run in the order set by `AGENT_ORDER`: flight, hotel, weather, budget, itinerary. Unselected ones are skipped. The itinerary agent always runs for an allowed request.

## Agents

| Node | Module | Uses | On failure |
|---|---|---|---|
| `supervisor` | `agents/supervisor.py` | Model (guardrail, then routing) | Guardrail blocks the request and asks the user to try again; routing selects every agent |
| `flight_agent` | `agents/flight.py` | AviationStack MCP, model | Result says flight information is unavailable; details are logged |
| `hotel_agent` | `agents/hotel.py` | Tavily MCP | Asks later agents for general, clearly non-live advice |
| `weather_agent` | `agents/weather.py` | Model (destination), weather MCP | Tool errors give seasonal-guidance text; a failure to extract the destination ends the run with an error |
| `budget_agent` | `agents/budget.py` | Model | Run ends with an error |
| `itinerary_agent` | `agents/itinerary.py` | Model | Run ends with an error |
| `human_approval` | `agents/review.py` | `interrupt()` | |
| `final_agent` | `agents/final.py` | Model | Run ends with an error |

## Human review loop

1. `itinerary_agent` writes a draft, and `human_approval` pauses the graph.
2. Approval sends the graph to `final_agent`.
3. Feedback is added to `feedback_history` and the graph returns to `supervisor`.
4. The guardrail checks the original request together with all accepted feedback. Blocked feedback is removed, and the current draft is shown again with the reason.
5. The supervisor selects the specialists that must be refreshed. Results from the others stay in state.
6. The itinerary agent revises the previous draft, and the graph pauses again.

There is no limit on rounds. If a round fails partway, the next resume call finishes that round and pauses for review. It does not apply the approval to the unseen draft.

## State

`TravelState` in `tripmate/state.py` is saved after each step under the request's `thread_id`.

| Fields | Purpose |
|---|---|
| `user_query`, `messages` | Original request and message log |
| `guardrail_allowed`, `guardrail_reason` | Guardrail decision |
| `selected_agents`, `trip_constraints`, `supervisor_reasoning` | Supervisor decision for the current round |
| `flight_results`, `hotel_results`, `weather_results`, `budget_results` | Specialist results |
| `itinerary`, `approval_request` | Current draft and review message |
| `approved`, `human_feedback`, `feedback_history`, `feedback_rejected` | Review loop |
| `final_response`, `llm_calls` | Output and call counter |

`llm_calls` is an approximate counter, not a billing figure. It counts the hotel step, which calls no model, and leaves out destination extraction.

## Model token limits

Revision and final prompts include earlier output, so each specialist result is cut to `RESULT_CHAR_LIMIT` (2,000 characters) and the draft to `DRAFT_CHAR_LIMIT` (7,000). Text past those limits is not sent. Revisions are asked to stay under 700 words. First drafts are not shortened, so very large tool results can still exceed a provider's request limit. The model client retries temporary errors, including per-minute limits, `LLM_MAX_RETRIES` times. Retrying does not help with an exhausted daily quota.

## Error handling and output safety

- **Guardrail:** it blocks when its model call fails or the reply has no true or false `allowed` value. Unchecked review feedback is not applied, and the draft is kept.
- **API errors:** clients get a generic message. The exception and stack trace are logged.
- **Tool errors:** the MCP client raises them (`handle_tool_errors=False`), so agents replace them with fixed text. The weather server leaves the request URL, which holds the API key, out of its errors.
- **Web page:** model output is converted from Markdown, then sanitised with DOMPurify. If either library does not load, it is shown as plain text.

## Known limitations

Address these before treating the service as production-grade:

| Area | Limitation | Suggested change |
|---|---|---|
| Security | There is no authentication or rate limiting. Anyone with the URL can use model quota, and anyone who knows a thread ID can resume it. | Add authentication, per-user limits and thread ownership. |
| Security | Sanitised output can still contain links and remote images. The `marked` script is not pinned to a version. | Restrict remote content with a Content Security Policy, and pin `marked` with an integrity hash. |
| Concurrency | Endpoints run blocking work on the event loop, using `nest_asyncio`, so one long request delays others. | Use synchronous endpoints in a thread pool, or make the graph async. |
| Reliability | One database connection is shared and not reconnected. | Use `psycopg_pool`. |
| Operations | `/health` does not check dependencies. | Add a readiness check. |
| Packaging | The Dockerfile does not install `uv`, so flight lookups are unavailable in that image. | Install `uv` in the image. |
