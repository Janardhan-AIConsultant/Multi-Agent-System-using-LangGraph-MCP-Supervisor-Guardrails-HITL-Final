"""Routing, parsing and settings helpers."""

import pytest

from tripmate import graph, llm, persistence


@pytest.mark.parametrize(
    "state, expected",
    [
        ({"selected_agents": ["budget_agent", "hotel_agent"]}, "hotel_agent"),
        ({"selected_agents": []}, "itinerary_agent"),
        ({"guardrail_allowed": False}, "guardrail_blocked"),
        ({"feedback_rejected": True}, "human_approval"),
    ],
)
def test_route_from_supervisor(state, expected):
    assert graph.route_from_supervisor(state) == expected


def test_skipped_specialists_are_bypassed():
    route = graph.route_after_agent("flight_agent")

    assert route({"selected_agents": ["flight_agent", "budget_agent"]}) == "budget_agent"
    assert route({"selected_agents": ["flight_agent"]}) == "itinerary_agent"


def test_route_after_approval():
    assert graph.route_after_approval({"approved": True}) == "final_agent"
    assert graph.route_after_approval({"approved": False}) == "supervisor"


def test_parse_json_ignores_surrounding_text():
    assert llm.parse_json('Sure: {"allowed": false} done') == {"allowed": False}


def test_parse_json_rejects_replies_without_an_object():
    with pytest.raises(ValueError):
        llm.parse_json("no object here")


@pytest.mark.parametrize(
    "url, expected",
    [
        ("postgresql://h/db", "postgresql://h/db?sslmode=require"),
        ("postgresql://h/db?a=1", "postgresql://h/db?a=1&sslmode=require"),
        ("postgresql://h/db?sslmode=disable", "postgresql://h/db?sslmode=disable"),
    ],
)
def test_database_url_requires_ssl_by_default(monkeypatch, url, expected):
    monkeypatch.setenv("DATABASE_URL", url)

    assert persistence.get_database_url() == expected


def test_missing_database_url_is_reported(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(ValueError, match="DATABASE_URL"):
        persistence.get_database_url()
