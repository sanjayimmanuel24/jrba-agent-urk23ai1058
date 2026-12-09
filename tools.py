"""Task 1 - the 6 tools the Kurinji Tiffin Service agent can call, and their schemas.

The model cannot see KTS's data. It can only ask for a tool by name with arguments,
for example {"name": "get_order", "arguments": {"order_id": "KTS1004"}}.
Toolbox.call() checks every such request before it runs the tool.
"""


def _tool(name, description, properties):
    """Build one tool definition in the standard function-calling format.

    properties maps each argument name to {"type": ..., "description": ...};
    every argument is required.
    """
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
            },
        },
    }


# AI-assisted (Claude), checked by me
TOOLS = [
    _tool("get_order",
          "Look up one order: items, amount, status and how late it was.",
          {"order_id": {"type": "string", "description": "Order id such as KTS1004"}}),
    _tool("check_pincode",
          "Check whether KTS delivers to a pincode, and the delivery fee there.",
          {"pincode": {"type": "string", "description": "6-digit pincode such as 641004"}}),
    _tool("search_policy",
          "Search KTS's policy documents: refunds, delivery areas, menu and prices, "
          "subscriptions, allergens, contact and working hours.",
          {"query": {"type": "string", "description": "The customer's question in plain words"}}),
    _tool("calculate_refund",
          "Work out the refund the policy allows for a delivered order. It does not pay anything.",
          {"order_id": {"type": "string", "description": "Order id such as KTS1013"},
           "reason": {"type": "string", "description": "Why the customer wants a refund",
                      "enum": ["late", "quality", "wrong_item"]}}),
    _tool("issue_refund",
          "Pay a refund. Use only the exact amount that calculate_refund returned.",
          {"order_id": {"type": "string", "description": "Order id such as KTS1013"},
           "amount": {"type": "integer", "description": "Refund in rupees, from calculate_refund"}}),
    _tool("escalate_to_human",
          "Pass the case to a human supervisor, who calls the customer back.",
          {"order_id": {"type": "string", "description": "Order id the complaint is about"},
           "summary": {"type": "string", "description": "Short summary of the problem for the supervisor"}}),
]
