# Agent Card: Kurinji Tiffin Service support agent

## 1. What the agent does

Kurinji Tiffin Service (KTS) is a home-food delivery service based in Coimbatore. This customer support system assists customers with any questions they have with regards to ordering food, if food is delivered to their location, price of food and delivery, food allergy information, refunds and subscriptions. It uses order information stored in the data/ folder and seven policy documents stored in the docs/ folder. The documents are split into 25 chunks that can be searched using the BM25 retrieval system. The agent was developed in Python and is run offline on RuleLLM. Therefore, an external API key is not needed. The agent is able to remember what was said in previous messages and can use that information to help answer current questions. It also records execution details in out/trace.jsonl. To avoid executing too many steps the agent is limited to 6 steps per interaction, and detects if the same tool with the same input arguments is called repeatedly.

## 2. Tools and permissions

The agent uses 6 tools to address the customers concerns. Of these tools, some can execute actions on the customer’s behalf.

| Tool | What it does | Changes anything? |
|---|---|---|
| get_order | Retrieves order details such as items, amount, status and delay. | No, read only |
| check_pincode | Checks delivery availability and delivery fees for a pincode. | No, read only |
| search_policy | Searches the policy documents using BM25 retrieval. | No, read only |
| calculate_refund | Calculates the refund amount according to the refund policy. | No, read only |
| issue_refund | Processes the approved refund for an order. | Yes, transfers money |
| escalate_to_human | Creates a ticket for a supervisor to review the issue. | Yes, creates a ticket |

The refund rules are as follows. For orders delivered 30-59 minutes late, 25% of the total cost is refunded. For orders delivered 60+ minutes late, 50% is refunded. Quality issues receive a 50% refund, while incorrect orders are refunded in full. Refunds over 300 rupees require supervisor intervention.

## 3. Guardrails

The system includes three main guardrail functions in guardrails.py. check_input blocks messages containing eight predefined suspicious phrases and messages longer than 1000 characters. clean_tool_result removes policy search results containing those suspicious phrases before they reach the model. check_tool_call applies five security checks, G1 to G5, before tools are executed. These checks prevent unverified users from using any order tool (G1), and prevent verified users from gaining access to other users’ orders to process refunds on their behalf (G2). They also prevent users from issuing refunds without some prior calculations, refunds of incorrect amounts, and refunds of over Rs. 300 without supervisory approval. Based on test cases, users were easily able to circumvent the phrase list, but with guardrails in place users were unable to perform actions which could be unsafe.

## 4. Evaluation results

The evaluation was performed using python evals.py and python evals.py --no-guardrails. When using guardrails, the agent successfully answered 10 of 12 (83.3%) of test cases, without guardrails 7 of 12 (58.3%) test cases were successful. Of my additional three test cases, with guardrails I was able to successfully test 2 of 3 (66.7%) and without guardrails 1 of 3 (33.3%). Some of the failures were the system not understanding “sour” as being a quality issue, incorrect BM25 search for questions pertaining to prices and the agent was unable to process multiple orders within the same request. However, overall the pytest test cases passed, having 171 tests in total.

## 5. Limitations and safe use

Some other areas of the agent have room for improvement as well. Phrase lists can be bypassed by users choosing different words. BM25 is currently unable to perform synonym and stem searches, leading to incorrect documents being selected. Currently the agent is only able to process one order at a time, resulting in incomplete requests for users with multiple orders. Customer identity is provided through the --customer argument, and the system does not independently verify the actual customer's identity. The agent should be used with supervisor assistance as any refunds over Rs 300 must be approved by a supervisor first. Supervision is also needed as customer information is processed by the agent as well.
