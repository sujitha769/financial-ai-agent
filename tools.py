# The retriever.py file is responsible for retrieving relevant information from the annual report based on the user's question.

import ast
import operator
from retriever import search_document


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}


def calculator(expression):
    def evaluate(node):
        if isinstance(node, ast.Constant):
            if type(node.value) in (int, float):
                return node.value

        if isinstance(node, ast.BinOp):
            if type(node.op) in OPERATORS:
                return OPERATORS[type(node.op)](
                    evaluate(node.left),
                    evaluate(node.right)
                )

        if isinstance(node, ast.UnaryOp):
            if type(node.op) in OPERATORS:
                return OPERATORS[type(node.op)](
                    evaluate(node.operand)
                )

        raise ValueError("Invalid expression")

    try:
        tree = ast.parse(expression, mode="eval")
        result = evaluate(tree.body)

        return {
            "expression": expression,
            "result": round(result, 6)
        }

    except Exception as e:
        return {"error": str(e)}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_document",
            "description": (
                "Search Apple's FY2023 Form 10-K report "
                "for financial data, facts and printed page references."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Financial information to search for"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Perform accurate arithmetic calculations, "
                "percentage changes, differences and ratios."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression using numbers and + - * /"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]


def execute_tool(name, arguments):
    if name == "search_document":
        return search_document(arguments["query"])

    if name == "calculator":
        return calculator(arguments["expression"])

    return {"error": "Unknown tool"}


if __name__ == "__main__":
    print(calculator("(29915 - 26251) / 26251 * 100"))

    print(calculator("150888 - 29915 - 6672"))