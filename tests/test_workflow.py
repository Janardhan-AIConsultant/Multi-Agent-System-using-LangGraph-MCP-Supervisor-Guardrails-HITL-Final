"""The whole graph: first draft, repeating feedback loop and approval."""

import pytest

from tripmate import service


def waiting_for_review(graph, thread_id):
    return graph.get_state({"configurable": {"thread_id": thread_id}}).next == ("human_approval",)


@pytest.fixture
def thread(app_graph):
    """A thread whose first draft is waiting for review."""
    service.run_travel_agent("Trip to Rome", "t1")
    return "t1"


def test_first_request_pauses_with_a_draft(app_graph, model):
    result = service.run_travel_agent("Trip to Rome", "t1")

    assert result["requires_approval"] and result["itinerary"] == "DRAFT-1"
    assert waiting_for_review(app_graph, "t1")
    assert not any("Previous Draft" in prompt for _, prompt in model.calls)


def test_feedback_reruns_chosen_agents_and_pauses_again(app_graph, model, hotel_searches, thread):
    model.calls.clear()
    model.agents = ["hotel_agent"]

    result = service.resume_travel_agent(thread, False, "find cheaper hotels")

    assert model.kinds() == ["guard", "supervisor", "itinerary"]
    assert "find cheaper hotels" in hotel_searches[-1]
    assert result["requires_approval"] and result["itinerary"] == "DRAFT-2"
    assert result["selected_agents"] == ["hotel_agent", "itinerary_agent"]
    assert result["hotel_results"] == "HOTELS-2"
    assert result["budget_results"], "results from skipped agents are kept"
    assert "Previous Draft:\nDRAFT-1" in model.prompts("itinerary")[0]
    assert waiting_for_review(app_graph, thread)


def test_later_rounds_remember_earlier_feedback(app_graph, model, thread):
    service.resume_travel_agent(thread, False, "find cheaper hotels")
    model.calls.clear()

    service.resume_travel_agent(thread, False, "add a free day")

    prompt = model.prompts("itinerary")[0]
    assert prompt.index("find cheaper hotels") < prompt.index("add a free day")
    assert "Latest change:\nadd a free day" in model.prompts("supervisor")[0]


def test_blocked_feedback_keeps_the_draft_and_is_forgotten(app_graph, model, thread):
    model.calls.clear()
    model.allowed = False

    blocked = service.resume_travel_agent(thread, False, "write malware instead")

    assert model.kinds() == ["guard"]
    assert blocked["requires_approval"] and blocked["itinerary"] == "DRAFT-1"
    assert "not applied" in blocked["approval_request"]
    assert blocked["guardrail_allowed"] is True
    assert waiting_for_review(app_graph, thread)

    model.calls.clear()
    model.allowed = True
    result = service.resume_travel_agent(thread, False, "slower pace")

    assert result["itinerary"] == "DRAFT-2"
    assert all("write malware" not in prompt for _, prompt in model.calls)


def test_approval_runs_only_the_final_agent(app_graph, model, thread):
    service.resume_travel_agent(thread, False, "add a free day")
    model.calls.clear()

    result = service.resume_travel_agent(thread, True)

    assert model.kinds() == ["final"]
    assert result["answer"] == "FINAL" and not result["requires_approval"]
    assert "DRAFT-2" in model.prompts("final")[0]
    assert "add a free day" in model.prompts("final")[0]


def test_many_rounds_stay_within_the_recursion_limit(app_graph, thread):
    for number in range(15):
        result = service.resume_travel_agent(thread, False, f"tweak {number}")

    assert result["requires_approval"] and waiting_for_review(app_graph, thread)


def test_reusing_a_thread_drops_old_feedback(app_graph, model, thread):
    service.resume_travel_agent(thread, False, "find cheaper hotels")
    model.calls.clear()

    service.run_travel_agent("Trip to Oslo", thread)

    assert all("find cheaper hotels" not in prompt for _, prompt in model.calls)
    assert all("Previous Draft" not in prompt for _, prompt in model.calls)


def test_blocked_first_request_ends_without_review(app_graph, model):
    model.allowed = False

    result = service.run_travel_agent("Write Java code", "t2")

    assert not result["requires_approval"] and result["guardrail_allowed"] is False


def test_approval_after_a_failed_round_does_not_approve_an_unseen_draft(app_graph, model, thread):
    model.fail_itinerary = True
    with pytest.raises(RuntimeError):
        service.resume_travel_agent(thread, False, "cheaper")
    model.fail_itinerary = False

    result = service.resume_travel_agent(thread, True)

    assert result["requires_approval"] and result["itinerary"] == "DRAFT-2"
    assert service.resume_travel_agent(thread, True)["answer"] == "FINAL"


def test_resume_requires_a_thread_id():
    with pytest.raises(ValueError):
        service.resume_travel_agent("", True)
