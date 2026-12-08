import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from tools import TOOLS, execute_tool

load_dotenv()

SYSTEM_PROMPT = """
You are a financial AI assistant for Apple's FY2023 Form 10-K.

RULES:
- Answer only from retrieved document evidence.
- Use search_document to retrieve financial information.
- Use calculator for arithmetic operations.
- Express all dollar values in millions ($m).
- Round percentages to two decimal places.
- Include exact financial values and original printed page numbers.
- Never invent financial values or citations.
- Do not repeat searches when sufficient information is available.
- If information is not disclosed, clearly state that.
- Use conversation history to understand follow-up questions.

Percentage change formula:
((new value - old value) / old value) * 100.

RESPONSE FORMATS:

Financial comparison:
2022: $<amount>m; 2023: $<amount>m.
Increase/Decrease: $<difference>m, or <percentage>%.
Source: Printed page <number>.

Segment data:
Net sales: Original values, dollar and percentage change.
Operating income: Original values, dollar and percentage change.
Source: Printed page <number>.

Geographic data:
U.S.: $<amount>m.
China: $<amount>m.
Footnote: Relevant details from the document.
Source: Printed page <number>.

Reconciliation:
Show the complete equation and final amount.
Source: Printed page <number>.

Missing information:
The requested information is not disclosed in the filing.

Use positive percentages when describing a decrease.
Keep answers concise and accurate.
"""


class FinancialAgent:

    def __init__(self, provider="groq", api_key=None, model=None):

        self.provider = provider

        if provider == "groq":

            self.client = OpenAI(
                api_key=api_key or os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1"
            )

            self.model = model or os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-20b"
            )

        elif provider == "ollama":

            self.client = OpenAI(
                api_key="ollama",
                base_url=os.getenv(
                    "OLLAMA_BASE_URL",
                    "http://localhost:11434/v1"
                )
            )

            self.model = model or os.getenv(
                "OLLAMA_MODEL",
                "llama3.2:1b"
            )

        else:

            raise ValueError("Invalid model provider")

        self.history = []
        self.tool_logs = []

    def clear(self):

        self.history = []
        self.tool_logs = []

    def save_answer(self, question, answer):

        self.history.extend([
            {
                "role": "user",
                "content": question
            },
            {
                "role": "assistant",
                "content": answer
            }
        ])

        self.history = self.history[-4:]

        return answer

    def ask(self, question):

        self.tool_logs = []

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        messages.extend(self.history[-4:])

        messages.append({
            "role": "user",
            "content": question
        })

        search_count = 0
        evidence_found = False
        evidence = []
        calculation_results = []
        executed_calls = {}

        for iteration in range(5):

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.1,
                max_completion_tokens=1024
            )

            message = response.choices[0].message

            if message.tool_calls:

                messages.append({
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments
                            }
                        }
                        for call in message.tool_calls
                    ]
                })

                for call in message.tool_calls:

                    name = call.function.name

                    try:

                        arguments = json.loads(
                            call.function.arguments
                        )

                        cache_key = (
                            name,
                            json.dumps(
                                arguments,
                                sort_keys=True
                            )
                        )

                        if cache_key in executed_calls:

                            result = executed_calls[cache_key]

                        elif name == "search_document":

                            if search_count >= 2:

                                result = {
                                    "message": (
                                        "Search completed. "
                                        "Use the retrieved evidence."
                                    )
                                }

                            else:

                                search_count += 1

                                print(f"[Calling tool: {name}]")
                                self.tool_logs.append(name)

                                result = execute_tool(
                                    name,
                                    arguments
                                )

                                if isinstance(result, list):

                                    result = result[:2]

                                    if result:

                                        evidence_found = True
                                        evidence.extend(result)

                                executed_calls[cache_key] = result

                        elif name == "calculator":

                            print(f"[Calling tool: {name}]")
                            self.tool_logs.append(name)

                            result = execute_tool(
                                name,
                                arguments
                            )

                            calculation_results.append({
                                "arguments": arguments,
                                "result": result
                            })

                            executed_calls[cache_key] = result

                        else:

                            result = {
                                "error": "Unknown tool"
                            }

                    except Exception as e:

                        result = {
                            "error": str(e)
                        }

                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(
                            result,
                            ensure_ascii=False
                        )
                    })

            else:

                if not evidence_found and search_count == 0:

                    print("[Fallback: search_document]")

                    self.tool_logs.append(
                        "search_document (fallback)"
                    )

                    result = execute_tool(
                        "search_document",
                        {"query": question}
                    )

                    search_count += 1

                    if isinstance(result, list):

                        result = result[:2]

                        evidence_found = bool(result)
                        evidence.extend(result)

                    messages.append({
                        "role": "user",
                        "content": (
                            "Answer the original question using "
                            "this retrieved document evidence. "
                            "Use calculator for arithmetic.\n\n"
                            + json.dumps(
                                result,
                                ensure_ascii=False
                            )
                        )
                    })

                    continue

                if evidence_found and message.content:

                    return self.save_answer(
                        question,
                        message.content
                    )

                break

        # Final response generation using a fresh context.
        # No previous tool-call messages or tool definitions.

        if not evidence_found:

            return (
                "Unable to retrieve sufficient document evidence."
            )

        final_messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT + """
Document retrieval has already been completed.
Use the supplied evidence and calculation results.
Provide the final answer directly.
Do not request additional tools.
"""
            },
            {
                "role": "user",
                "content": (
                    "Question:\n"
                    + question
                    + "\n\nRetrieved document evidence:\n"
                    + json.dumps(
                        evidence,
                        ensure_ascii=False
                    )
                    + "\n\nCalculator results:\n"
                    + json.dumps(
                        calculation_results,
                        ensure_ascii=False
                    )
                )
            }
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=final_messages,
            temperature=0.1,
            max_completion_tokens=1024
        )

        answer = response.choices[0].message.content

        if not answer:

            return "Unable to generate a final answer."

        return self.save_answer(question, answer)