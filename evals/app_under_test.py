"""Shared entry points that let the eval tools call the real agents.

Needs GROQ_API_KEY and GROQ_MODEL. No database is used, and Tavily,
AviationStack and OpenWeather are not called.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# The evals make many calls in a row and can hit Groq's per-minute token limit,
# so allow more retries than the app does. Set before tripmate reads settings.
os.environ.setdefault("LLM_MAX_RETRIES", "8")

from tripmate.agents.itinerary import itinerary_agent  # noqa: E402
from tripmate.agents.supervisor import supervisor_agent  # noqa: E402


def run_supervisor(query: str) -> dict:
    """Run the guardrail and supervisor, failing if either used its fallback.

    Both swallow model errors, so without this an outage could look like a pass.
    """
    result = supervisor_agent({"user_query": query, "llm_calls": 0})

    # One successful call for a blocked request, two for an allowed one.
    expected_calls = 2 if result["guardrail_allowed"] else 1
    if result["llm_calls"] != expected_calls:
        raise RuntimeError(
            "Guardrail or supervisor used its error fallback. "
            "Check the log above for the model error."
        )

    return result


def draft_itinerary(query: str, **specialist_results: str) -> str:
    """Draft an itinerary from fixed specialist results."""
    state = {"user_query": query, **specialist_results}
    return str(itinerary_agent(state)["itinerary"])
