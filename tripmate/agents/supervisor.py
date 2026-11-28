"""Supervisor agent with the input guardrail, and the blocked-request node."""

import logging

from langchain_core.messages import AIMessage

from tripmate import llm
from tripmate.state import AGENT_ORDER, TravelState, empty_constraints, request_text

logger = logging.getLogger(__name__)


def supervisor_agent(state: TravelState):
    """Apply the input guardrail, then choose which specialists must run.

    On a review round (feedback_history is set), blocked feedback is dropped
    and the current draft is kept.
    """
    query = request_text(state)
    history = state.get("feedback_history", [])
    llm_calls = state.get("llm_calls", 0)

    guardrail_prompt = f"""
Determine whether the following request belongs to travel planning or travel
information. Valid requests can include destinations, flights, hotels, weather,
budgets, visas, transportation, sightseeing, food, packing, or itineraries.

Block clearly unrelated requests and requests asking for harmful or illegal
instructions. Do not block a valid travel request merely because some details
are missing.

Any "Requested changes" are the user's edits to a draft travel plan. Block if
any of them is unrelated to travel or asks for something harmful or illegal.

Return strict JSON only:
{{
  "allowed": true,
  "reason": ""
}}

User request:
{query}
"""

    # Fail closed: a request that cannot be checked is not run.
    try:
        guardrail_raw = llm.ask_text(
            "You are the input guardrail for a travel-planning application. "
            "Return strict JSON only.",
            guardrail_prompt,
        )
        guardrail_result = llm.parse_json(guardrail_raw)
        allowed = guardrail_result.get("allowed")
        if not isinstance(allowed, bool):
            raise ValueError('The guardrail reply has no true or false "allowed" value.')
        guardrail_reason = str(guardrail_result.get("reason", "")).strip()
        llm_calls += 1
    except Exception as exc:
        logger.warning("Guardrail check failed, request blocked: %s", exc)
        allowed = False
        guardrail_reason = (
            "The safety check could not be completed. Please try again in a moment."
        )

    if not allowed:
        reason = guardrail_reason or (
            "TripMate AI can only help with travel-planning requests. "
            "Please ask about a destination, flight, hotel, weather, budget, "
            "or itinerary."
        )

        # Blocked feedback is discarded and the user keeps the current draft.
        if history:
            return {
                "feedback_rejected": True,
                "feedback_history": history[:-1],
                "approval_request": (
                    f"Your feedback was not applied: {reason} "
                    "The draft is unchanged. Approve it or give different feedback."
                ),
                "messages": [AIMessage(content=f"Guardrail blocked feedback: {reason}")],
                "llm_calls": llm_calls,
            }

        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "selected_agents": [],
            "trip_constraints": empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
            "llm_calls": llm_calls,
        }

    revision_note = ""
    if history:
        revision_note = f"""
This is a revision of an existing draft. Select only the specialists whose
information must be refreshed to apply the latest change. Results from the
other specialists are kept.

Latest change:
{history[-1]}
"""

    supervisor_prompt = f"""
You are the supervisor of a multi-agent travel-planning system.
Choose only the specialist agents needed for the request.

Available agents:
- flight_agent: flights, airports, airlines, routes, airfare, or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast, or packing advice
- budget_agent: cost, affordability, price limits, or budget feasibility
- itinerary_agent: creates the integrated travel plan and must always be included

Return strict JSON only using this schema:
{{
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

User request:
{query}
{revision_note}"""

    try:
        supervisor_raw = llm.ask_text(
            "You route work to travel specialist agents. Return strict JSON only.",
            supervisor_prompt,
        )
        parsed = llm.parse_json(supervisor_raw)
        requested_agents = parsed.get("selected_agents", [])
        selected_agents = [
            name for name in AGENT_ORDER
            if name in requested_agents
        ]

        # The itinerary agent integrates whichever specialist results were selected.
        if "itinerary_agent" not in selected_agents:
            selected_agents.append("itinerary_agent")

        constraints = empty_constraints()
        parsed_constraints = parsed.get("trip_constraints", {})
        if isinstance(parsed_constraints, dict):
            constraints.update(parsed_constraints)

        reasoning = str(parsed.get("reasoning", "")).strip()
        llm_calls += 1
    except Exception as exc:
        logger.warning("Supervisor fallback used: %s", exc)
        # Original workflow behavior is preserved as the fallback.
        selected_agents = AGENT_ORDER.copy()
        constraints = empty_constraints()
        reasoning = (
            "Supervisor parsing failed, so the original full travel workflow "
            "was selected as a safe fallback."
        )

    return {
        "guardrail_allowed": True,
        "guardrail_reason": guardrail_reason,
        "feedback_rejected": False,
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
        "llm_calls": llm_calls,
    }


def guardrail_blocked_agent(state: TravelState):
    reason = state.get("final_response") or state.get("guardrail_reason") or (
        "This request was blocked by the travel input guardrail."
    )
    return {
        "final_response": reason,
        "messages": [AIMessage(content=reason)],
    }
