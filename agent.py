"""
agent.py - the ECE 10A circuit agent.

Sends your question to Claude along with descriptions of two tools:
  - search_notes: searches the Chroma database built by ingest.py
  - run_spice: simulates a circuit with ngspice (see spice.py)
Claude decides when to use each one; this script runs them and sends the results
back. For circuit problems, Claude solves by hand, checks its answer with a
simulation, and corrects itself if they disagree. The loop repeats until Claude
gives a final answer (or MAX_STEPS is reached).

Usage:
    python agent.py                    # interactive mode
    python agent.py "your question"    # single question
"""

import sys

import anthropic
from dotenv import load_dotenv

from ingest import get_collection
from spice import SpiceError, format_results, simulate

MODEL = "claude-sonnet-5-5"
MAX_STEPS = 10       # max rounds of "Claude asks for a tool -> we run it" per question
                     # (search + simulate + a possible correction needs more than v0.1's 6)
MAX_TOKENS = 16000   # max length of each Claude reply, INCLUDING its private thinking.
                     # Multi-part exam problems can think for 4000+ tokens before writing.
                     # You're only billed for tokens actually used.
N_RESULTS = 4        # how many chunks each search returns

# The system prompt is built from three parts so the eval (eval/run_eval.py) can give
# each configuration only the instructions for the tools it actually has.
BASE_PROMPT = """You are a tutor for UCSB ECE 10A (introductory circuits).
- For calculations, show each step and keep units on every number.
"""

NOTES_PROMPT = """
Answer using the student's own course notes, which you can search with the search_notes tool.
- Search before answering any course question. If the first results don't cover
  everything, search again with a more specific query.
- Base your answer on what the notes say, and cite each fact you take from them
  as (file, page), e.g. (ECE10A_Lecture2.pdf, p. 4).
- If the notes don't cover something, say so clearly before using general knowledge.
"""

SPICE_PROMPT = """
For any problem with a numerical answer about a DC circuit:
1. Solve it by hand first and state your answer.
2. Verify it with run_spice. Label nodes so the values you need appear in the results.
3. Compare. If hand and simulation agree (within about 1%), say the answer was
   verified by simulation. If they disagree, find the mistake (in the hand work or
   the netlist), fix it, and re-run until they agree. Explain what was wrong.
4. If a simulation returns a netlist error, fix the netlist and try again.
Conceptual questions with no numbers don't need a simulation.

Rules for an honest verification (a simulation that can't fail proves nothing):
- Never put a hand-calculated voltage or current into a netlist. Use only values given
  in the problem, plus the candidate answer being tested (e.g. the R you solved for).
  Every calculated quantity must come out of SPICE as a result.
- Model nonlinear elements by their actual I-V law: a diode with a D model, or any
  other equation with a B-source. Never replace them with a fixed source set to your
  hand-calculated operating point.
- Before running, ask: "If my answer were wrong, would this simulation show it?"
  If not, rewrite the netlist.
- For "which element / which option" questions, simulate every option, not just the
  one you chose, and show the results side by side.
- If ngspice is unavailable, do not retry. Say clearly that the answer is NOT
  simulator-verified, then check it a second, independent way by hand (e.g. a
  Thevenin equivalent instead of nodal analysis)."""

SYSTEM_PROMPT = BASE_PROMPT + NOTES_PROMPT + SPICE_PROMPT  # the full agent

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
    },
    {
        "name": "run_spice",
        "description": (
            "Simulate a DC circuit with ngspice and return every node voltage and the "
            "current through every voltage source. Use it to check hand calculations.\n"
            "Send only element lines, one per line. Node 0 is ground; other nodes can be "
            "numbers or names (e.g. a, out). Formats:\n"
            "  R<name> n1 n2 value          resistor\n"
            "  V<name> n+ n- value          DC voltage source (+ terminal at n+)\n"
            "  I<name> n1 n2 value          DC current source, current flows from n1 through the source to n2\n"
            "  E<name> n+ n- nc+ nc- gain   VCVS: v(n+,n-) = gain * v(nc+,nc-)\n"
            "  G<name> n1 n2 nc+ nc- gm     VCCS: current gm * v(nc+,nc-) flows from n1 through the source to n2\n"
            "  F<name> n1 n2 Vctrl gain     CCCS: gain * (current through voltage source Vctrl)\n"
            "  H<name> n+ n- Vctrl r        CCVS: r * (current through voltage source Vctrl)\n"
            "  D<name> anode cathode mname  diode, needs a model line:\n"
            "      .model mname D(IS=<saturation current> N=<ideality>)\n"
            "      SPICE's thermal voltage is 25.865 mV (27 C). If the problem uses V_TH = 25 mV,\n"
            "      set N = 25/25.865 = 0.96656 (in general N = V_TH / 0.025865).\n"
            "  B<name> n1 n2 I = <expr>     nonlinear current from n1 through the element to n2,\n"
            "      using node voltages, e.g. B1 vl 0 I = V(vl) > 4 ? 6.25m*(V(vl)-4)^2 : 0\n"
            "      (V(a,b) is the voltage from a to b; supports + - * / ^ exp() and cond ? x : y)\n"
            "To measure or control by a branch current, put a 0 V source in that branch "
            "(e.g. Vsense a b 0). Units: k = kilo, meg = mega, m = milli, u = micro "
            "(note: M means milli, not mega). Results: v(node) in volts; i(Vname) in amps, "
            "measured flowing INTO the source's + terminal, so a source delivering power "
            "shows a negative current. The title line, .op, and .end are added automatically "
            "(include them or not). .control and .include are not allowed. "
            "Each call simulates one circuit; to compare options, call once per option."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "netlist": {
                    "type": "string",
                    "description": "Circuit element lines, e.g. 'V1 1 0 10\\nR1 1 2 1k\\nR2 2 0 2k'",
                }
            },
            "required": ["netlist"],
        },
    },
]

notes = get_collection()


def search_notes(query):
    """Find the chunks closest in meaning to the query and format them for Claude."""
    results = notes.query(query_texts=[query], n_results=N_RESULTS)
    passages = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        passages.append(f"[{meta['source']}, p. {meta['page']}]\n{doc}")
    return "\n\n".join(passages) if passages else "No matching notes found."


def run_spice(netlist):
    """Simulate the netlist and return the results as text.

    Errors (blocked lines, bad syntax, ngspice failures) are returned as text too,
    so Claude can read what went wrong and fix its netlist instead of the agent crashing.
    """
    try:
        return format_results(simulate(netlist))
    except SpiceError as e:
        return f"Error: {e}"


def run_tool(name, tool_input):
    """Run the tool Claude asked for and return its result as text."""
    if name == "search_notes":
        return search_notes(tool_input["query"])
    if name == "run_spice":
        return run_spice(tool_input["netlist"])
    return f"Error: unknown tool '{name}'"


def ask(client, question, tools=TOOLS, system=SYSTEM_PROMPT, stats=None, model=MODEL):
    """Run the agent loop for one question and return Claude's final answer.

    question is either plain text, or a list of content blocks (e.g. an image of a
    circuit plus text) as built by solve.py.
    tools and system default to the full agent; the eval passes smaller sets to
    compare configurations (e.g. tools=[] for "LLM only"). model defaults to MODEL;
    the eval can swap in another (e.g. a cheaper Haiku run).
    If a stats dict is passed, it's filled with steps, tool calls, and token counts.
    """
    if stats is not None:
        stats.update(steps=0, tool_calls=[], input_tokens=0, output_tokens=0,
                     cache_read_tokens=0, cache_write_tokens=0)

    # The conversation so far. Each round, Claude sees all of it, including its
    # earlier searches and their results.
    messages = [{"role": "user", "content": question}]
    # Only send tools if there are any (the API expects a non-empty list).
    tool_args = {"tools": tools} if tools else {}

    for step in range(MAX_STEPS):
        response = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=messages,
            # Prompt caching: each round re-sends the whole conversation (including any
            # page images). Caching it makes the repeated part cost 10% of normal input.
            cache_control={"type": "ephemeral"},
            **tool_args,
        )
        messages.append({"role": "assistant", "content": response.content})
        if stats is not None:
            stats["steps"] += 1
            stats["input_tokens"] += response.usage.input_tokens
            stats["output_tokens"] += response.usage.output_tokens
            stats["cache_read_tokens"] += response.usage.cache_read_input_tokens or 0
            stats["cache_write_tokens"] += response.usage.cache_creation_input_tokens or 0

        # Claude ran out of room mid-reply (usually while thinking): say so instead of
        # returning a blank answer.
        if response.stop_reason == "max_tokens":
            return (
                f"Stopped: Claude hit the {MAX_TOKENS}-token reply limit before finishing. "
                "Raise MAX_TOKENS in agent.py, or ask about one part at a time (solve.py --note)."
            )

        # No tool request means Claude is done: return the text of its answer.
        if response.stop_reason != "tool_use":
            return "".join(block.text for block in response.content if block.type == "text")

        # Otherwise, run every tool Claude asked for and send the results back.
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"[agent] {block.name}: {block.input}")
                if stats is not None:
                    stats["tool_calls"].append(block.name)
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
