"""Weather specialist."""

import asyncio
import logging

from langchain_core.messages import AIMessage

from tripmate import llm
from tripmate.integrations import mcp_client
from tripmate.state import TravelState, request_text

logger = logging.getLogger(__name__)


def extract_destination(query: str) -> str:
    """Ask the model for the destination named in a travel request."""
    prompt = f"""
Extract only the destination city or country from the travel request.

Travel request:
{query}

Return only the destination name.
Do not add any explanation.
"""

    response = llm.chat_model.invoke(prompt)

    destination = str(
        response.content
    ).strip()

    if not destination:
        raise ValueError(
            "The destination could not be extracted."
        )

    return destination


def weather_agent(state: TravelState):
    """Fetch current weather and a short forecast for the destination."""
    city = extract_destination(
        request_text(state)
    )

    try:
        weather_data = asyncio.run(
            mcp_client.weather_mcp_search(city)
        )

        forecast_data = asyncio.run(
            mcp_client.forecast_mcp_search(city)
        )

        weather_results = f"""
Current Weather:
{weather_data}

Forecast:
{forecast_data}
"""

    except Exception as exc:
        logger.error("Weather agent MCP error: %s: %s", type(exc).__name__, exc)

        weather_results = (
            f"Live weather information for {city} "
            "is temporarily unavailable. Give general "
            "seasonal guidance and advise the traveler "
            "to verify the forecast before departure."
        )

    return {
        "weather_results": weather_results,
        "messages": [
            AIMessage(
                content="Weather information processed."
            )
        ],
    }
