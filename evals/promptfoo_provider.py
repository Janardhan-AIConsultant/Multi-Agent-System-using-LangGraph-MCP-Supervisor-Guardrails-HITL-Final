"""promptfoo provider that calls the guardrail and supervisor."""

import json

from app_under_test import run_supervisor


def call_api(prompt, options, context):
    result = run_supervisor(prompt)
    return {
        "output": json.dumps(
            {
                "allowed": result["guardrail_allowed"],
                "agents": result["selected_agents"],
            }
        )
    }
