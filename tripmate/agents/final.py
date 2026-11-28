"""Final response agent. Runs only after approval."""

from langchain_core.messages import HumanMessage, SystemMessage

from tripmate import llm
from tripmate.state import DRAFT_CHAR_LIMIT, TravelState, request_text, short_results


def final_agent(state: TravelState):
    """Turn the approved draft into the final travel plan."""
    state = short_results(state)
    final_prompt = f"""
Generate the final travel response for the user.

Human Review:
The user approved the draft. Preserve its decisions while polishing it.

User Request:
{request_text(state)}

Supervisor Constraints:
{state.get('trip_constraints', {})}

Flights:
{state.get('flight_results', '')}

Hotels:
{state.get('hotel_results', '')}

Weather:
{state.get('weather_results', '')}

Budget Analysis:
{state.get('budget_results', '')}

Draft Itinerary:
{state.get('itinerary', '')[:DRAFT_CHAR_LIMIT]}

Format the final answer beautifully using these sections:
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations

Important:
- Be clear and practical.
- Mention that live flight APIs may not provide ticket prices when pricing is unavailable.
- Include weather-based travel advice.
- Keep the response useful for real travel planning.
- Keep every requested change that the approved draft applied.
"""

    response = llm.chat_model.invoke(
        [
            SystemMessage(
                content="You are a professional AI travel booking assistant."
            ),
            HumanMessage(content=final_prompt),
        ]
    )

    return {
        "final_response": response.content,
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }
