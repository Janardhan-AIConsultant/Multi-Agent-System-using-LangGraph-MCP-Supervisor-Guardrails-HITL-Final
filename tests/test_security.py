"""The guardrail fails closed and internal error text stays on the server."""

import pytest
import requests
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from tripmate import llm, service
from tripmate.agents.flight import flight_agent
from tripmate.agents.supervisor import supervisor_agent
from tripmate.api import app
from tripmate.integrations import mcp_client, weather_server

SECRET = "SECRET-DETAIL"


class ReplyModel:
    """Gives the same reply to every call, or raises it if it is an exception."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def invoke(self, _):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return AIMessage(content=self.reply)


@pytest.mark.parametrize(
    "reply",
    [
        RuntimeError(SECRET),
        "not JSON",
        "{broken}",
        '{"reason": "no decision"}',
        '{"allowed": "false"}',
        '{"allowed": null}',
    ],
)
def test_request_is_blocked_when_the_guardrail_cannot_decide(monkeypatch, reply):
    model = ReplyModel(reply)
    monkeypatch.setattr(llm, "chat_model", model)

    result = supervisor_agent({"user_query": "Trip to Rome"})

    assert result["guardrail_allowed"] is False
    assert result["selected_agents"] == []
    assert "safety check could not be completed" in result["final_response"]
    assert SECRET not in result["final_response"]
    assert model.calls == 1, "routing must not run"
    assert result["llm_calls"] == 0, "evals rely on this to detect an outage"


def test_unchecked_feedback_is_not_applied(app_graph, monkeypatch):
    service.run_travel_agent("Trip to Rome", "t1")
    monkeypatch.setattr(llm, "chat_model", ReplyModel(RuntimeError(SECRET)))

    result = service.resume_travel_agent("t1", False, "cheaper")

    assert result["requires_approval"] and result["itinerary"] == "DRAFT-1"
    assert "safety check could not be completed" in result["approval_request"]
    assert app_graph.get_state({"configurable": {"thread_id": "t1"}}).values["feedback_history"] == []


@pytest.mark.parametrize(
    "operation, path, body",
    [
        ("run_travel_agent", "/api/travel", {"message": "Trip"}),
        ("resume_travel_agent", "/api/travel/approve", {"thread_id": "t", "approved": True}),
    ],
)
def test_api_errors_hide_internal_details(monkeypatch, caplog, operation, path, body):
    def fail(**_):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(service, operation, fail)

    response = TestClient(app).post(path, json=body)

    assert response.status_code == 500
    assert response.json()["success"] is False and response.json()["error"]
    assert SECRET not in response.text
    assert SECRET in caplog.text, "the details are still logged"


def test_flight_errors_hide_internal_details(monkeypatch):
    async def fail(_):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(mcp_client, "aviation_mcp_call", fail)

    result = flight_agent({"user_query": "Flights to Rome"})

    assert "unavailable" in result["flight_results"]
    assert SECRET not in result["flight_results"]


def test_mcp_tool_errors_are_raised_not_returned_as_results():
    assert mcp_client.client.handle_tool_errors is False


def test_weather_errors_do_not_contain_the_request_url(monkeypatch):
    def rejected(url, params, timeout):
        response = requests.Response()
        response.status_code = 401
        response.url = f"{url}?appid={params['appid']}"
        response._content = b'{"message": "Invalid API key."}'
        return response

    monkeypatch.setattr(weather_server.requests, "get", rejected)

    with pytest.raises(RuntimeError) as error:
        weather_server._request_json("https://example.invalid", {"appid": SECRET})

    assert "401" in str(error.value)
    assert SECRET not in str(error.value)


def test_weather_connection_errors_do_not_contain_the_request_url(monkeypatch):
    def unreachable(url, params, timeout):
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}?appid={params['appid']}")

    monkeypatch.setattr(weather_server.requests, "get", unreachable)

    with pytest.raises(RuntimeError) as error:
        weather_server._request_json("https://example.invalid", {"appid": SECRET})

    assert SECRET not in str(error.value)
