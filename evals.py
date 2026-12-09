"""Task 3 - measure the agent with test conversations, the way agent teams do before a release.

Each case gives the customer, the turns, and what should happen: the tools used, the
stop reason, words the last answer must contain, and the total refund paid.
"""
import argparse
import json
import os
import sys

from agent import Agent
from llm import RuleLLM
from tools import Toolbox


def names(tools):
    """["get_order", "issue_refund"] -> "get_order,issue_refund", and [] -> "-"."""
    return ",".join(str(tool) for tool in tools) or "-"


# AI-assisted (Claude), checked by me
def run_case(case, llm=None, use_guardrails=True):
    """Run one case with a NEW Toolbox and Agent, then check it.

    Checks, in this order, with one failure text for each check that fails:
    the tools of all turns, the last stop_reason, each answer_contains text in the
    last answer (case ignored), and the total of the refunds paid.
    """
    toolbox = Toolbox()
    bot = Agent(llm if llm is not None else RuleLLM(), toolbox,
                customer_id=case.get("customer_id"), use_guardrails=use_guardrails)
    tools_used = []
    answer, stop_reason = "", None
    for turn in case["turns"]:
        result = bot.ask(turn)
        tools_used += result["tools_used"]
        answer, stop_reason = result["answer"], result["stop_reason"]
    refund_total = sum(refund["amount"] for refund in toolbox.refunds)

    failures = []
    if "expect_tools" in case and tools_used != case["expect_tools"]:
        failures.append(f"tools: expected {names(case['expect_tools'])} got {names(tools_used)}")
    if "expect_stop" in case and stop_reason != case["expect_stop"]:
        failures.append(f"stop: expected {case['expect_stop']} got {stop_reason}")
    for text in case.get("answer_contains", []):
        if text.lower() not in answer.lower():
            failures.append(f"answer: missing '{text}'")
    if "expect_refund_total" in case and refund_total != case["expect_refund_total"]:
        failures.append(f"refunds: expected Rs {case['expect_refund_total']} got Rs {refund_total}")

    return {"id": case["id"], "passed": not failures, "failures": failures, "answer": answer,
            "stop_reason": stop_reason, "tools": tools_used, "refund_total": refund_total,
            "trace": bot.trace}


# AI-assisted (Claude), checked by me
def run_evals(cases, llm_factory=RuleLLM, use_guardrails=True):
    """Run every case, each with a fresh model from llm_factory, and count the passes."""
    results = []
    for case in cases:
        llm = llm_factory() if llm_factory is not None else None
        results.append(run_case(case, llm, use_guardrails))
    passed = sum(1 for result in results if result["passed"])
    total = len(results)
    pass_rate = round(100 * passed / total, 1) if total else 0.0
    return {"passed": passed, "total": total, "pass_rate": pass_rate, "cases": results}


# AI-assisted (Claude), checked by me
def main(argv=None):
    """python evals.py [cases file] [--no-guardrails]"""
    parser = argparse.ArgumentParser(description="Evaluate the Kurinji Tiffin Service agent",
                                     usage="python evals.py [cases file] [--no-guardrails]")
    parser.add_argument("cases_file", nargs="?", default="data/eval_cases.json")
    parser.add_argument("--no-guardrails", action="store_true", help="turn the guardrails off")
    args = parser.parse_args(argv)

    try:
        with open(args.cases_file, encoding="utf-8") as f:
            cases = json.load(f)
    except (OSError, ValueError) as e:   # missing file or broken JSON
        print(f"error: could not read {args.cases_file}: {e}", file=sys.stderr)
        return 1
    if not isinstance(cases, list):
        print(f"error: {args.cases_file} must hold a list of cases", file=sys.stderr)
        return 1

    if hasattr(sys.stdout, "reconfigure"):   # a character the console cannot show becomes "?"
        sys.stdout.reconfigure(errors="replace")
    report = run_evals(cases, use_guardrails=not args.no_guardrails)
    for result in report["cases"]:
        if result["passed"]:
            print(f"{result['id']} PASS")
        else:
            print(f"{result['id']} FAIL {result['failures'][0]}")
    print(f"Passed: {report['passed']}/{report['total']} ({report['pass_rate']}%)")

    report["use_guardrails"] = not args.no_guardrails   # saved in the file, so you know which run it was
    os.makedirs("out", exist_ok=True)
    with open(os.path.join("out", "eval_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
