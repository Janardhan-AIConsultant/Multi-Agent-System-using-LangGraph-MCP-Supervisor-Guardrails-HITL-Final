"""Shared fixtures. The tests need no API keys, database or network."""

import json
import os
import sys
from pathlib import Path

# Set before tripmate is imported. Real environment variables win over .env,
# so a developer's keys and tracing settings are not used here.
os.environ["GROQ_API_KEY"] = "test-key"
os.environ["GROQ_MODEL"] = "test-model"
os.environ["LANGSMITH_TRACING"] = "false"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from tripmate import graph, llm, service  # noqa: E402
from tripmate.integrations import mcp_client  # noqa: E402


class FakeModel:
    """Stands in for the chat model and records every prompt."""

    def __init__(self):
        self.allowed = True
        self.agents = ["hotel_agent", "budget_agent"]
        self.calls = []  # (kind, prompt)
        self.drafts = 0
        self.fail_itinerary = False

    def invoke(self, messages):
        prompt = messages if isinstance(messages, str) else messages[-1].content
        if "Determine whether" in prompt:
            kind, reply = "guard", json.dumps({"allowed": self.allowed, "reason": "Not travel."})
        elif "You are the supervisor" in prompt:
            kind, reply = "supervisor", json.dumps({"selected_agents": self.agents})
        elif "Create a complete travel itinerary" in prompt:
            if self.fail_itinerary:
                raise RuntimeError("model unavailable")
            self.drafts += 1
            kind, reply = "itinerary", f"DRAFT-{self.drafts}"
        elif "Generate the final travel response" in prompt:
            kind, reply = "final", "FINAL"
        else:
            kind, reply = "other", f"REPLY-{len(self.calls)}"
        self.calls.append((kind, prompt))
        return AIMessage(content=reply)

    def kinds(self):
        return [kind for kind, _ in self.calls]

    def prompts(self, kind):
        return [prompt for k, prompt in self.calls if k == kind]


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(llm, "chat_model", fake)
    return fake


@pytest.fixture
def hotel_searches(monkeypatch):
    queries = []

    async def search(query):
        queries.append(query)
        return f"HOTELS-{len(queries)}"

    monkeypatch.setattr(mcp_client, "tavily_mcp_search", search)
    return queries


@pytest.fixture
def app_graph(monkeypatch, model, hotel_searches):
    """The real graph with in-memory checkpoints in place of PostgreSQL."""
    compiled = graph.build_graph().compile(checkpointer=InMemorySaver())
    monkeypatch.setattr(service, "get_graph", lambda: compiled)
    return compiled
