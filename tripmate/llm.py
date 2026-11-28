"""The shared Groq chat model and helpers for calling it.

Agents use `llm.chat_model` at call time, so tests can replace it with a fake.
"""

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from tripmate import config


if not config.GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")

if not config.GROQ_MODEL:
    raise ValueError("GROQ_MODEL is not set in .env")

chat_model = ChatGroq(
    model=config.GROQ_MODEL,
    temperature=config.GROQ_TEMPERATURE,
    base_url=config.GROQ_BASE_URL,
    max_retries=config.LLM_MAX_RETRIES,
)


def ask_text(system_prompt: str, user_prompt: str) -> str:
    """Send one system and one user message and return the reply text."""
    response = chat_model.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    return str(response.content)


def parse_json(text: str) -> dict[str, Any]:
    """Extract the first complete JSON object returned by the model."""
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")

    return json.loads(text[start : end + 1])
