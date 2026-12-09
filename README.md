# jrba-agent-urk23ai1058 – Kurinji Tiffin Service support agent

JRBA Section 2 – AI Agent Developer (COTPOT).
Student: Sanjay Immanuel J, Register Number URK23AI1058, Karunya Institute of Technology and Sciences.

A customer support agent for Kurinji Tiffin Service (a fictional home-food delivery business in Coimbatore).
It answers from KTS's own order data and policy documents, gives refunds only as the policy allows,
and passes anything risky to a human supervisor. It is written in plain Python (standard library and pytest only)
and runs on a free offline model (`RuleLLM` in `llm.py`), so no API key is needed.

## How to run

Run every command from the top folder of this repository.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (Mac/Linux)
pip install -r requirements.txt
```

## The 3 commands

| Command | What it does |
|---|---|
| `python rag.py "<question>"` | Searches the 7 policy documents in `docs/` with BM25 and prints the top chunks (score, id, first 70 characters). |
| `python agent.py [--customer C106] [--no-guardrails] "<question>" ["<next question>" ...]` | Runs the support agent. Each question is one turn of the same conversation. Saves the trace to `out/trace.jsonl`. |
| `python evals.py [cases file] [--no-guardrails]` | Runs the test conversations (default `data/eval_cases.json`), prints PASS/FAIL per case and the pass rate, and writes `out/eval_report.json`. |

Run the automated tests with:

```
python -m pytest
```
