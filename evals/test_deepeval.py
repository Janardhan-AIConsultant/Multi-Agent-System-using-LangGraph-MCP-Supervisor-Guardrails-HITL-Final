"""DeepEval: quality of the itinerary agent's drafts, judged by a Groq model."""

import pytest
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams

from app_under_test import draft_itinerary
from backend import _json_from_llm, llm


class GroqJudge(DeepEvalBaseLLM):
    def load_model(self):
        return llm

    def generate(self, prompt: str, schema=None):
        text = str(llm.invoke(prompt).content)
        return schema.model_validate(_json_from_llm(text)) if schema else text

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return llm.model_name


QUERIES = [
    "Plan a 3 day trip to Tokyo from Delhi with a budget of 1500 USD.",
    "Plan a relaxed 5 day family holiday in Singapore with two young children.",
    "I am vegetarian. Plan 4 days in Rome focused on history and food.",
]


@pytest.mark.parametrize("query", QUERIES)
def test_itinerary_follows_request(query):
    metric = GEval(
        name="Follows the request",
        criteria=(
            "The actual output is a day-by-day travel itinerary that matches the "
            "destination, trip length, budget, travellers and preferences stated "
            "in the input."
        ),
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=GroqJudge(),
        threshold=0.7,
        async_mode=False,
    )

    assert_test(
        LLMTestCase(input=query, actual_output=draft_itinerary(query)),
        [metric],
        run_async=False,
    )
