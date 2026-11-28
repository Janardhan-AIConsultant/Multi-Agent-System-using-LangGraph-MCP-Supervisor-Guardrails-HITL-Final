"""Itinerary agent: combines specialist results into a draft."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from tripmate import llm
from tripmate.state import DRAFT_CHAR_LIMIT, TravelState, request_text, short_results


def itinerary_agent(state: TravelState):
    """Write the draft itinerary, or revise the previous one after feedback."""
    revising = bool(state.get("feedback_history"))
    if revising:
        state = short_results(state)

    prompt = f"""
Create a complete travel itinerary.

User Query:
{request_text(state)}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Results:
{state.get('flight_results', '')}

Hotel Results:
{state.get('hotel_results', '')}

Weather Results:
{state.get('weather_results', '')}

Budget Results:
{state.get('budget_results', '')}

Make the itinerary practical, budget-aware, and easy to follow.
Create a clear draft that is ready for human review.
"""

    if revising:
        prompt += f"""
Previous Draft:
{state.get('itinerary', '')[:DRAFT_CHAR_LIMIT]}

Revise the previous draft to apply the requested changes. Keep the parts the
changes do not affect. Return the complete revised draft in under 700 words.
"""

    response = llm.chat_model.invoke(
        [
            SystemMessage(content="You are an expert travel planner."),
            HumanMessage(content=prompt),
        ]
    )

    draft_label = "revised" if revising else "generated"
    approval_request = (
        f"Please review the {draft_label} draft itinerary. Approve it to create the "
        "final polished plan, or provide feedback for revision."
    )

    return {
        "itinerary": response.content,
        "approval_request": approval_request,
        "messages": [AIMessage(content="Draft itinerary created for human review.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }
