"""Budget specialist."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from tripmate import llm
from tripmate.state import TravelState, request_text


def budget_agent(state: TravelState):
    """Assess whether the trip fits the user's budget."""
    prompt = f"""
Analyze whether this trip is realistic for the user's budget.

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

Return:
1. Estimated cost categories
2. Budget risk areas
3. Money-saving suggestions
4. Overall feasibility

If exact live prices are unavailable, clearly label estimates as approximate.
"""

    response = llm.chat_model.invoke(
        [
            SystemMessage(content="You are a practical travel budget analyst."),
            HumanMessage(content=prompt),
        ]
    )

    return {
        "budget_results": response.content,
        "messages": [AIMessage(content="Budget assessment generated.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }
