"""Graph wiring and routing.

supervisor -> selected specialists -> itinerary -> human review
    -> feedback: back to supervisor
    -> approval: final agent
"""

from langgraph.graph import END, START, StateGraph

from tripmate.agents.budget import budget_agent
from tripmate.agents.final import final_agent
from tripmate.agents.flight import flight_agent
from tripmate.agents.hotel import hotel_agent
from tripmate.agents.itinerary import itinerary_agent
from tripmate.agents.review import human_approval_agent
from tripmate.agents.supervisor import guardrail_blocked_agent, supervisor_agent
from tripmate.agents.weather import weather_agent
from tripmate.state import AGENT_ORDER, TravelState


ROUTE_MAP = {
    "guardrail_blocked": "guardrail_blocked",
    "flight_agent": "flight_agent",
    "hotel_agent": "hotel_agent",
    "weather_agent": "weather_agent",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
    "human_approval": "human_approval",
}


def _selected_agents(state: TravelState) -> list[str]:
    selected = state.get("selected_agents", [])
    return [agent for agent in AGENT_ORDER if agent in selected]


def route_from_supervisor(state: TravelState) -> str:
    if state.get("feedback_rejected"):
        return "human_approval"

    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"

    selected = _selected_agents(state)
    return selected[0] if selected else "itinerary_agent"


def route_after_approval(state: TravelState) -> str:
    # Feedback goes back to the supervisor until the user approves a draft.
    return "final_agent" if state.get("approved") else "supervisor"


def route_after_agent(current_agent: str):
    def route(state: TravelState) -> str:
        selected = _selected_agents(state)
        current_index = AGENT_ORDER.index(current_agent)

        for next_agent in AGENT_ORDER[current_index + 1 :]:
            if next_agent in selected:
                return next_agent

        return "itinerary_agent"

    return route


def build_graph() -> StateGraph:
    """Return the uncompiled travel-planning graph."""
    graph = StateGraph(TravelState)

    graph.add_node("supervisor", supervisor_agent)
    graph.add_node("guardrail_blocked", guardrail_blocked_agent)
    graph.add_node("flight_agent", flight_agent)
    graph.add_node("hotel_agent", hotel_agent)
    graph.add_node("weather_agent", weather_agent)
    graph.add_node("budget_agent", budget_agent)
    graph.add_node("itinerary_agent", itinerary_agent)
    graph.add_node("human_approval", human_approval_agent)
    graph.add_node("final_agent", final_agent)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)

    graph.add_conditional_edges(
        "flight_agent", route_after_agent("flight_agent"), ROUTE_MAP
    )
    graph.add_conditional_edges(
        "hotel_agent", route_after_agent("hotel_agent"), ROUTE_MAP
    )
    graph.add_conditional_edges(
        "weather_agent", route_after_agent("weather_agent"), ROUTE_MAP
    )
    graph.add_conditional_edges(
        "budget_agent", route_after_agent("budget_agent"), ROUTE_MAP
    )

    graph.add_edge("itinerary_agent", "human_approval")
    graph.add_conditional_edges(
        "human_approval", route_after_approval, ["final_agent", "supervisor"]
    )
    graph.add_edge("final_agent", END)
    graph.add_edge("guardrail_blocked", END)

    return graph
