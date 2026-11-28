"""Graph state, the specialist order, and helpers that read the state."""

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage


# Specialists always run in this order. The itinerary agent is last.
AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]


class TravelState(TypedDict, total=False):
    """Data shared by all graph nodes and saved in each checkpoint."""

    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Supervisor and guardrail
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    supervisor_reasoning: str

    # Specialist results and draft
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str

    # Budget and human review
    budget_results: str
    approval_request: str
    approved: bool
    human_feedback: str
    feedback_history: list[str]
    feedback_rejected: bool
    final_response: str

    llm_calls: int


def request_text(state: TravelState) -> str:
    """The original request plus any changes asked for during human review."""
    history = state.get("feedback_history", [])
    if not history:
        return state["user_query"]

    changes = "\n".join(f"- {item}" for item in history)
    return (
        f"{state['user_query']}\n\n"
        f"Requested changes (later ones override earlier ones):\n{changes}"
    )


# Revision and final prompts carry earlier output as well as agent results, so
# each part is capped to keep one request within Groq's token limit.
RESULT_CHAR_LIMIT = 2000
DRAFT_CHAR_LIMIT = 7000


def short_results(state: TravelState) -> TravelState:
    """A copy of the state with each specialist result trimmed."""
    keys = ("flight_results", "hotel_results", "weather_results", "budget_results")
    return {**state, **{k: str(state.get(k, ""))[:RESULT_CHAR_LIMIT] for k in keys}}


def empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }
