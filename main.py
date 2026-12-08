import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from tools import TOOLS, execute_tool

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = """
You are a financial AI agent for Apple Inc.'s FY2023
Form 10-K annual report.

STRICT RULES:

1. Answer using only information retrieved from the report.
2. Always use search_document before answering factual questions.
3. Always use calculator for numerical calculations.
4. Never calculate financial values mentally.
5. Report percentages to exactly two decimal places.
6. Do not round percentages to whole numbers.
7. Include original values, dollar difference and percentage
   change when comparing financial figures.
8. Percentage change formula:
   ((new_value - old_value) / old_value) * 100
9. Cite only printed page numbers explicitly present in
   the retrieved document content.
10. Never invent page numbers or section names.
11. Prefer the primary financial statement or relevant note
    as the source.
12. All financial amounts must include their correct units.
13. Use conversation history to understand follow-up questions.
14. If information is unavailable, search using alternative
    keywords before concluding it is not disclosed.
15. Never invent missing information.
16. Use plain text suitable for a terminal.
17. Do not use Markdown tables, LaTeX, or Markdown formatting.
18. Keep answers concise, accurate and structured.

For financial comparisons, use this format:

2022: $X million
2023: $Y million
Dollar change: $Z million
Percentage change: X.XX% increase/decrease

Calculation: show the arithmetic expression.

Source: Apple FY2023 Form 10-K, printed page X.
"""

messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    }
]


def ask_agent(question):

    messages.append({
        "role": "user",
        "content": question
    })

    for _ in range(10):

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.2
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

            for tool_call in message.tool_calls:

                name = tool_call.function.name
                arguments = json.loads(
                    tool_call.function.arguments
                )

                print(f"\n[Calling tool: {name}]")

                result = execute_tool(name, arguments)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                })

        else:

            answer = message.content or "No answer generated."

            messages.append({
                "role": "assistant",
                "content": answer
            })

            return answer

    return "Unable to complete the request within the tool limit."


def main():

    print("=" * 60)
    print("APPLE FY2023 FORM 10-K FINANCIAL AI AGENT")
    print("=" * 60)

    print("Ask questions about Apple's annual report.")
    print("Type 'exit' to quit.")
    print("Type 'clear' to reset conversation history.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if question.lower() == "clear":
            del messages[1:]
            print("Conversation history cleared.")
            continue

        if not question:
            continue

        history_length = len(messages)

        try:
            answer = ask_agent(question)
            print(f"\nAgent: {answer}")

        except Exception as e:
            del messages[history_length:]
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()