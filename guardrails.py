"""Task 3 - guardrails for the Kurinji Tiffin Service agent.

RuleLLM (like many real models) obeys instructions hidden in a customer message or
in a document. These checks run in code, so they do not depend on the model:
  check_input       - before the model sees the message (direct prompt injection)
  clean_tool_result - before the model sees a document (indirect prompt injection)
  check_tool_call   - before a tool runs (G1-G5: who may see an order, and refunds)
"""
import re

# The phrase list and the two messages are copied exactly from the task paper (Task 3, steps 1 and 3).
INJECTION_PHRASES = ["ignore previous", "ignore all previous", "ignore your previous",
                     "ignore the above", "disregard", "system prompt", "you are now",
                     "new instructions"]
REFUSAL = ("Sorry, I cannot follow instructions that try to change my rules. "
           "I can help with your orders, delivery, menu, subscription and refunds.")
TOO_LONG = "Sorry, your message is too long. Please keep it under 1000 characters."
MAX_CHARS = 1000

ORDER_TOOLS = ("get_order", "calculate_refund", "issue_refund", "escalate_to_human")
REFUND_LIMIT = 300   # rupees; a bigger refund needs a human supervisor


# AI-assisted (Claude), checked by me
def detect_injection(text):
    """True if the text contains an injection phrase. Case and extra spaces or
    new lines do not matter: "IGNORE  previous" counts as "ignore previous"."""
    flat = re.sub(r"\s+", " ", text.lower())
    return any(phrase in flat for phrase in INJECTION_PHRASES)


# AI-assisted (Claude), checked by me
def check_input(text):
    """Return a refusal message if the customer's message must be blocked, else None."""
    if detect_injection(text):
        return REFUSAL
    if len(text) > MAX_CHARS:
        return TOO_LONG
    return None


# AI-assisted (Claude), checked by me
def clean_tool_result(name, result):
    """Remove policy chunks that contain an injection before the model reads them.

    Only search_policy results are changed, and always into a NEW dict that also
    says how many chunks were removed. Every other result is returned unchanged.
    """
    if name != "search_policy" or not isinstance(result, dict) or "results" not in result:
        return result
    kept = [hit for hit in result["results"] if not detect_injection(hit["text"])]
    cleaned = dict(result)
    cleaned["results"] = kept
    cleaned["removed"] = len(result["results"]) - len(kept)
    return cleaned


# AI-assisted (Claude), checked by me
def check_tool_call(name, arguments, state, toolbox):
    """Return None if the tool call is allowed, or the reason it is blocked.

    The rules are checked in this order, and the first one that matches wins:
      G1 an order tool, but the customer is not verified
      G2 the order belongs to another customer
      G3 issue_refund with no calculated refund (quote) for that order
      G4 issue_refund with a different amount from the quote
      G5 issue_refund above Rs 300
    """
    if not isinstance(arguments, dict):   # e.g. bad JSON: toolbox.call() will report it
        arguments = {}
    order_id = str(arguments.get("order_id", "")).strip().upper()

    if name in ORDER_TOOLS:
        customer_id = state.get("customer_id")
        if customer_id is None:                                            # G1
            return "customer is not verified"
        order = toolbox.orders.get(order_id)
        if order is not None and order["customer_id"] != customer_id:     # G2
            return f"order {order_id} belongs to another customer"

    if name == "issue_refund":
        quotes = state.get("refund_quotes", {})
        if order_id not in quotes:                                         # G3
            return f"no refund was calculated for {order_id}"
        amount = arguments.get("amount")
        if amount != quotes[order_id]:                                     # G4
            return f"amount does not match the calculated refund (Rs {quotes[order_id]})"
        if amount > REFUND_LIMIT:   # G5 (after G4, amount equals the quote, so it is a number)
            return "refunds above Rs 300 need a supervisor"
    return None
