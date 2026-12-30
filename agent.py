"""
agent.py - the ECE 10A circuit agent.

Sends your question to Claude along with a description of the search_notes tool.
Claude decides when and what to search; this script runs each search against the
Chroma database built by ingest.py and sends the results back. The loop repeats
until Claude gives a final answer (or MAX_STEPS is reached).

Usage:
    python agent.py                    # interactive mode
    python agent.py "your question"    # single question
"""

import sys

import anthropic
from dotenv import load_dotenv

from ingest import get_collection

MODEL = "claude-sonnet-5-5"
MAX_STEPS = 6        # max rounds of "Claude asks for a tool -> we run it" per question
MAX_TOKENS = 2000    # max length of each Claude reply
N_RESULTS = 4        # how many chunks each search returns

SYSTEM_PROMPT = """You are a tutor for UCSB ECE 10A (introductory circuits).
Answer using the student's own course notes, which you can search with the search_notes tool.

- Search before answering any course question. If the first results don't cover
  everything, search again with a more specific query.
- Base your answer on what the notes say, and cite each fact you take from them
  as (file, page), e.g. (ECE10A_Lecture2.pdf, p. 4).
- If the notes don't cover something, say so clearly before using general knowledge.
- For calculations, show each step and keep units on every number."""

# Tool descriptions sent to Claude. Claude never runs code itself: it reads these,
# and when it wants a tool it replies with a request that run_tool() carries out.
TOOLS = [
    {
        "name": "search_notes",
        "description": (
            "Search the ECE 10A course notes (lectures and topic handouts). "
            "Returns the most relevant passages, each labeled with its file and page."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for, e.g. 'Thevenin resistance with a dependent source'",
                }
            },
            "required": ["query"],
        },
    }
]

notes = get_collection()


def search_notes(query):
    """Find the chunks closest in meaning to the query and format them for Claude."""
    results = notes.query(query_texts=[query], n_results=N_RESULTS)
    passages = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        passages.append(f"[{meta['source']}, p. {meta['page']}]\n{doc}")
    return "\n\n".join(passages) if passages else "No matching notes found."


def run_tool(name, tool_input):
    """Run the tool Claude asked for and return its result as text."""
    if name == "search_notes":
        return search_notes(tool_input["query"])
    return f"Error: unknown tool '{name}'"


def ask(client, question):
    """Run the agent loop for one question and return Claude's final answer."""
    # The conversation so far. Each round, Claude sees all of it, including its
    # earlier searches and their results.
    messages = [{"role": "user", "content": question}]

    for step in range(MAX_STEPS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        # No tool request means Claude is done: return the text of its answer.
        if response.stop_reason != "tool_use":
            return "".join(block.text for block in response.content if block.type == "text")

        # Otherwise, run every tool Claude asked for and send the results back.
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"[agent] {block.name}: {block.input}")
                result = run_tool(block.name, block.input)
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": result}
                )
        messages.append({"role": "user", "content": tool_results})

    return f"Stopped after {MAX_STEPS} steps without a final answer. Try a more specific question."


def main():
    load_dotenv()  # puts ANTHROPIC_API_KEY from .env into the environment
    client = anthropic.Anthropic()

    if len(sys.argv) > 1:
        print(ask(client, " ".join(sys.argv[1:])))
        return

    print("ECE 10A Circuit Agent - ask a question, or press Enter on an empty line to quit.")
    while True:
        question = input("\n> ").strip()
        if not question:
            break
        print("\n" + ask(client, question))


if __name__ == "__main__":
    main()
