"""Task 1 - the 6 tools the Kurinji Tiffin Service agent can call, and their schemas.

The model cannot see KTS's data. It can only ask for a tool by name with arguments,
for example {"name": "get_order", "arguments": {"order_id": "KTS1004"}}.
Toolbox.call() checks every such request before it runs the tool.
"""
import csv
import json
import os
import re

from rag import PolicySearch


# AI-assisted (Claude), checked by me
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

# tool name -> its "parameters" schema, used by Toolbox.call() to check arguments
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


# AI-assisted (Claude), checked by me
def matches_type(value, type_name):
    """True if value has the schema type. True/False are NOT integers here,
    even though Python treats bool as a kind of int."""
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    return False


def minutes(hhmm):
    """Turn a time like "20:45" into minutes after midnight (1245)."""
    hours, mins = hhmm.split(":")
    return int(hours) * 60 + int(mins)


def read_csv(path, key):
    """Read a CSV file into a dict: value of the key column -> the row (a dict of strings)."""
    with open(path, newline="", encoding="utf-8") as f:
        return {row[key]: row for row in csv.DictReader(f)}


# AI-assisted (Claude), checked by me
class Toolbox:
    """KTS's order data and policy search, with one method per tool."""

    def __init__(self, data_dir="data", docs_dir="docs"):
        self.orders = read_csv(os.path.join(data_dir, "orders.csv"), "order_id")
        self.zones = read_csv(os.path.join(data_dir, "zones.csv"), "pincode")
        self.search = PolicySearch(docs_dir)
        self.refunds = []
        self.escalations = []

    # AI-assisted (Claude), checked by me
    def get_order(self, order_id):
        order_id = order_id.strip().upper()
        row = self.orders.get(order_id)
        if row is None:
            return {"error": f"order {order_id} not found"}
        delivered = row["delivered_time"] or None
        late = minutes(delivered) - minutes(row["promised_time"]) if delivered else None
        return {
            "order_id": row["order_id"],
            "customer_id": row["customer_id"],
            "items": row["items"],
            "payment": row["payment"],
            "status": row["status"],
            "promised_time": row["promised_time"],
            "amount": int(row["amount"]),
            "delivered_time": delivered,
            "late_minutes": late,
        }

    # AI-assisted (Claude), checked by me
    def check_pincode(self, pincode):
        if not re.fullmatch(r"[0-9]{6}", pincode):
            return {"error": "pincode must have 6 digits"}
        zone = self.zones.get(pincode)
        if zone is None:
            return {"pincode": pincode, "area": None, "serviceable": False, "delivery_fee": None}
        serviceable = zone["serviceable"] == "Yes"
        return {
            "pincode": pincode,
            "area": zone["area"],
            "serviceable": serviceable,
            "delivery_fee": int(zone["delivery_fee"]) if serviceable else None,
        }

    def search_policy(self, query):
        return {"query": query, "results": self.search.search(query, k=3)}

    # AI-assisted (Claude), checked by me
    def calculate_refund(self, order_id, reason):
        """Refund rules from docs/refund_policy.md. Only works out the amount; pays nothing."""
        order = self.get_order(order_id)
        if "error" in order:
            return order
        if order["status"] != "Delivered":
            return {"error": f"order {order['order_id']} is {order['status']}; "
                             "only delivered orders can be refunded"}
        if reason == "late":
            late = order["late_minutes"]
            if late >= 60:
                percent = 50
            elif late >= 30:
                percent = 25
            else:
                percent = 0
        elif reason == "quality":
            percent = 50
        elif reason == "wrong_item":
            percent = 100
        else:
            return {"error": "reason must be one of: late, quality, wrong_item"}
        refund = (order["amount"] * percent + 50) // 100   # nearest rupee, halves go up
        return {
            "order_id": order["order_id"],
            "reason": reason,
            "percent": percent,
            "refund": refund,
            "needs_approval": refund > 300,
        }

    # AI-assisted (Claude), checked by me
    def issue_refund(self, order_id, amount):
        """Record a refund. Only one refund is allowed for each order."""
        order = self.get_order(order_id)
        if "error" in order:
            return order
        order_id = order["order_id"]
        for old in self.refunds:
            if old["order_id"] == order_id:
                return {"error": f"order {order_id} already refunded"}
        refund = {"order_id": order_id, "amount": amount, "refund_id": "RF-" + order_id}
        self.refunds.append(refund)
        return dict(refund)   # a copy, so changing the answer cannot change self.refunds

    # AI-assisted (Claude), checked by me
    def escalate_to_human(self, order_id, summary):
        """Open a ticket for a supervisor: ESC-001, ESC-002, ..."""
        ticket = f"ESC-{len(self.escalations) + 1:03d}"
        result = {"ticket": ticket, "message": "A supervisor will call you within 2 hours."}
        self.escalations.append(dict(result))
        return result

    # AI-assisted (Claude), checked by me
    def call(self, name, arguments):
        """The only way the agent runs a tool. It never raises: it returns the
        tool's dict, or {"error": ...} so the model can correct itself.

        Checks, in this order: unknown tool, bad JSON, missing argument, then for
        each argument given: unexpected argument, wrong type, value not in the enum.
        A wrong type is an error, never converted: "55" is not 55 for a refund.
        """
        try:
            if not isinstance(name, str) or name not in SCHEMAS:
                return {"error": f"unknown tool: {name}"}
            schema = SCHEMAS[name]
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (ValueError, RecursionError):   # RecursionError: absurdly deep nesting
                    return {"error": "arguments are not valid JSON"}
            if not isinstance(arguments, dict):
                return {"error": "arguments are not valid JSON"}
            properties = schema["properties"]
            for arg in schema["required"]:
                if arg not in arguments:
                    return {"error": f"missing argument: {arg}"}
            for arg, value in arguments.items():
                if arg not in properties:
                    return {"error": f"unexpected argument: {arg}"}
                expected = properties[arg]["type"]
                if not matches_type(value, expected):
                    return {"error": f"argument {arg} must be {expected}"}
                allowed = properties[arg].get("enum")
                if allowed is not None and value not in allowed:
                    return {"error": f"{arg} must be one of: {', '.join(allowed)}"}
            return getattr(self, name)(**arguments)
        except Exception as e:
            return {"error": f"tool failed: {type(e).__name__}"}
