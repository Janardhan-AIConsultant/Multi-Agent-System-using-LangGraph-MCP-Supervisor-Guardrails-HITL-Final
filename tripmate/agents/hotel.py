"""Hotel specialist."""

import asyncio
import logging

from langchain_core.messages import AIMessage

from tripmate.integrations import mcp_client
from tripmate.state import TravelState, request_text

logger = logging.getLogger(__name__)


def hotel_agent(state: TravelState):
    """Search for hotels with Tavily; fall back to general advice if it fails."""
    query = (
        f"Best hotels for "
        f"{request_text(state)}"
    )

    try:
        hotel_results = asyncio.run(
            mcp_client.tavily_mcp_search(query)
        )

    except Exception as exc:
        logger.error("Hotel agent MCP error: %s: %s", type(exc).__name__, exc)

        hotel_results = (
            "Live hotel search is temporarily unavailable. "
            "Provide general accommodation and neighborhood "
            "guidance based on the destination and clearly "
            "label it as non-live advice."
        )

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(
                content="Hotel information processed."
            )
        ],
        "llm_calls": (
            state.get("llm_calls", 0) + 1
        ),
    }
