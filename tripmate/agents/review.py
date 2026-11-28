"""Human-in-the-loop review step."""

from langchain_core.messages import AIMessage
from langgraph.types import interrupt

from tripmate.state import TravelState


def human_approval_agent(state: TravelState):
    """Pause until a person approves the draft or sends feedback."""
    # Do not wrap interrupt() in try/except. LangGraph uses it to pause execution.
    review = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional revision feedback",
            },
        }
    )

    approved = bool(review.get("approved", False))
    human_feedback = str(review.get("feedback", "")).strip()

    history = state.get("feedback_history", [])
    if not approved:
        history = history + [human_feedback or "Improve the draft."]

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "feedback_history": history,
        "messages": [AIMessage(content="Human approval step completed.")],
    }
