"""Flight specialist."""

import asyncio
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from tripmate import llm
from tripmate.integrations import mcp_client
from tripmate.state import TravelState, request_text

logger = logging.getLogger(__name__)


FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Airport Information:
{airport_data}

Airline Information:
{airline_data}

Generate:
1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route
4. Typical flight duration
5. Estimated airfare range
6. Peak season pricing warning
7. Booking advice

Return concise travel guidance.
"""


def flight_agent(state: TravelState):
    """Give flight guidance from AviationStack airport and airline data."""
    logger.info("Running flight agent")
    query = request_text(state)

    try:
        airports = asyncio.run(mcp_client.aviation_mcp_call("list_airports"))
        airlines = asyncio.run(mcp_client.aviation_mcp_call("list_airlines"))

        logger.debug("Airports: %s", airports)
        logger.debug("Airlines: %s", airlines)

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            airport_data=str(airports)[:3000],
            airline_data=str(airlines)[:3000],
        )

        response = llm.chat_model.invoke(
            [
                SystemMessage(content="You are an expert travel flight planner."),
                HumanMessage(content=prompt),
            ]
        )
        flight_data = response.content
    except Exception as exc:
        logger.error("Flight agent error: %s: %s", type(exc).__name__, exc)
        flight_data = "Flight information is currently unavailable."

    return {
        "flight_results": flight_data,
        "messages": [AIMessage(content="Flight recommendations generated")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }
