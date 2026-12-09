"""Guardrails for the Kurinji Tiffin Service agent.

For now these are the 3 simple stand-ins the task paper asks for before Task 3:
nothing is blocked and tool results pass through unchanged. Task 3 fills them in.
"""


def check_input(question):
    """Return a refusal message if the customer's message must be blocked, else None."""
    return None


def check_tool_call(name, arguments, state, toolbox):
    """Return the reason a tool call must be blocked, else None."""
    return None


def clean_tool_result(name, result):
    """Return the tool result, cleaned before the model sees it."""
    return result
