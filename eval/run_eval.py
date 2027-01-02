"""
run_eval.py - measures the agent's accuracy on textbook problems with known answers.

Each problem from eval/problems.json is solved in three configurations:
  llm   - Claude alone, no tools
  rag   - + search_notes (course notes)
  full  - + search_notes + run_spice (the complete agent)
A separate grader call then compares each final answer to the textbook's answer key.
The grader sees ONLY the answer-key page and the agent's final answer - never the
problem or the agent's working - so it can't be swayed by a convincing explanation.

Run from the project folder (needs db/ and ngspice):
    python eval/run_eval.py --limit 3                  # quick trial on 3 problems
    python eval/run_eval.py --budget 8                 # all problems; stop after ~$8
    python eval/run_eval.py --resume eval/results/run-X.json   # skip finished work
    python eval/run_eval.py --ids Pr4.3,Ex3.1 --configs full
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

# Let this script import agent.py and solve.py from the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic
from dotenv import load_dotenv

from agent import BASE_PROMPT, MODEL, NOTES_PROMPT, SPICE_PROMPT, TOOLS, ask
from solve import page_images

# The grader only compares a final answer with the key, so a cheaper model is enough.
# (Checked against deliberately wrong answers before use.)
GRADER_MODEL = "claude-haiku-5-5"

# Prices in dollars per million tokens, used to track spending. Cache reads cost 10%
# of normal input; cache writes cost 125%.
PRICES = {
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
}

TEXTBOOK = "problems/Agarwal and Lang (2005) Foundations of Analog and Digital.pdf"
PROBLEMS_FILE = Path("eval/problems.json")
RESULTS_DIR = Path("eval/results")

SEARCH_TOOL = [t for t in TOOLS if t["name"] == "search_notes"]
CONFIGS = {
    "llm": {"tools": [], "system": BASE_PROMPT},
    "rag": {"tools": SEARCH_TOOL, "system": BASE_PROMPT + NOTES_PROMPT},
    "full": {"tools": TOOLS, "system": BASE_PROMPT + NOTES_PROMPT + SPICE_PROMPT},
}

SOLVE_INSTRUCTION = (
    "These textbook pages contain {kind} {number}. Solve ONLY {kind} {number}, all of its "
    "parts; other problems on the pages should be ignored. Read any figures it refers to "
    "carefully. End your response with a section that starts with the line "
    "'FINAL ANSWER:' and lists the final result for each part, labeled (a), (b), ..."
)

GRADER_INSTRUCTION = """You are grading a student's answers against a textbook answer key.
The image(s) show the key. Find the entry labeled {label} ("Ex" = Exercise, "Pr" = Problem).
For reference, text extracted from that entry (math may be garbled; trust the image):
{answer_text}

Grade ONLY the parts that have an answer in the key; ignore parts the key leaves out.
A part is correct if the student's final value matches within 2%, or their expression
is mathematically equivalent (allowing different but equivalent notation and units).
Judge only the final results below, not the method.

Student's final answer:
<<<
{final_answer}
>>>

Reply with only a JSON object, no other text:
{{"parts_graded": <int>, "parts_correct": <int>, "reason": "<one or two sentences>"}}"""


def cost(model, input_tokens=0, output_tokens=0, cache_read_tokens=0, cache_write_tokens=0, **_):
    """Dollar cost of the given token counts for one model."""
    p = PRICES[model]
    return (input_tokens * p["input"] + cache_read_tokens * p["input"] * 0.1
            + cache_write_tokens * p["input"] * 1.25 + output_tokens * p["output"]) / 1e6


def final_answer_section(answer):
    """Return the text after the last 'FINAL ANSWER' line, or the end of the answer."""
    idx = answer.upper().rfind("FINAL ANSWER")
    return answer[idx:] if idx != -1 else answer[-3000:]


def grade(client, problem, answer):
    """Ask Claude to compare a final answer with the answer key. Returns a dict."""
    content = page_images(TEXTBOOK, problem["answer_pages"]) + [{
        "type": "text",
        "text": GRADER_INSTRUCTION.format(
            label=problem["id"],
            answer_text=problem["answer_text"],
            final_answer=final_answer_section(answer),
        ),
    }]
    response = client.messages.create(
        model=GRADER_MODEL, max_tokens=4000, messages=[{"role": "user", "content": content}]
    )
    grader_cost = cost(GRADER_MODEL, response.usage.input_tokens, response.usage.output_tokens)
    text = "".join(b.text for b in response.content if b.type == "text")
    # Find where the JSON object starts, then let Python's JSON parser read exactly one
    # object from there. A regex can't do this reliably: the grader's text (and its
    # "reason" string) can contain math with braces, like e^{v/V_TH}.
    match = re.search(r'\{\s*"parts_graded"', text)
    try:
        result, _ = json.JSONDecoder().raw_decode(text, match.start())
        graded, correct = int(result["parts_graded"]), int(result["parts_correct"])
    except (AttributeError, KeyError, ValueError):
        return {"score": None, "parts_graded": 0, "parts_correct": 0,
                "reason": f"unparseable grade: {text[:200]}", "grader_cost": grader_cost}
    score = correct / graded if graded else None
    return {"score": score, "parts_graded": graded, "parts_correct": correct,
            "reason": result.get("reason", ""), "grader_cost": grader_cost}


def run_one(client, problem, config_name, model):
    """Solve one problem in one configuration, grade it, and return a result record."""
    config = CONFIGS[config_name]
    kind, number = problem["kind"], problem["id"][2:]
    question = page_images(TEXTBOOK, problem["problem_pages"]) + [
        {"type": "text", "text": SOLVE_INSTRUCTION.format(kind=kind, number=number)}
    ]
    stats = {}
    start = time.time()
    try:
        answer = ask(client, question, tools=config["tools"], system=config["system"],
                     stats=stats, model=model)
        error = None
    except Exception as e:  # keep the eval going if one call fails
        answer, error = "", f"{type(e).__name__}: {e}"
    seconds = time.time() - start

    grade_result = grade(client, problem, answer) if answer else {
        "score": None, "parts_graded": 0, "parts_correct": 0, "reason": "no answer", "grader_cost": 0}
    solve_cost = cost(model, **stats)
    return {
        "id": problem["id"], "config": config_name, "model": model, "seconds": round(seconds, 1),
        "error": error, **stats, **grade_result,
        "solve_cost": round(solve_cost, 4),
        "total_cost": round(solve_cost + grade_result["grader_cost"], 4),
        "answer": answer,
    }


def summarize(results):
    """Print an accuracy table per configuration."""
    print(f"\n{'config':6} {'n':>3} {'accuracy':>9} {'fully correct':>14} {'tool calls':>11} "
          f"{'out tokens':>11} {'seconds':>8}")
    for name in CONFIGS:
        rows = [r for r in results if r["config"] == name]
        graded = [r for r in rows if r["score"] is not None]
        if not rows:
            continue
        acc = sum(r["score"] for r in graded) / len(graded) if graded else 0
        full = sum(1 for r in graded if r["score"] == 1) / len(graded) if graded else 0
        avg = lambda key: sum(r.get(key, 0) or 0 for r in rows) / len(rows)
        calls = sum(len(r.get("tool_calls", [])) for r in rows) / len(rows)
        print(f"{name:6} {len(graded):>3} {acc:>9.0%} {full:>14.0%} {calls:>11.1f} "
              f"{avg('output_tokens'):>11.0f} {avg('seconds'):>8.0f}")
    ungraded = [f"{r['id']}/{r['config']}" for r in results if r["score"] is None]
    if ungraded:
        print(f"\nNot graded ({len(ungraded)}): {ungraded}")
    spent = sum(r.get("total_cost", 0) for r in results)
    print(f"\nTracked spending for these results: ${spent:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the agent on textbook problems.")
    parser.add_argument("--limit", type=int, help="only the first N problems (spread across chapters)")
    parser.add_argument("--ids", help="comma-separated problem ids, e.g. Pr4.3,Ex3.1")
    parser.add_argument("--configs", default="llm,rag,full", help="comma-separated: llm,rag,full")
    parser.add_argument("--budget", type=float, help="stop starting new runs once this many dollars are spent")
    parser.add_argument("--resume", help="results file to continue; finished, graded runs are skipped")
    parser.add_argument("--model", default=MODEL, choices=sorted(PRICES),
                        help=f"model the agent solves with (default {MODEL})")
    args = parser.parse_args()

    problems = json.loads(PROBLEMS_FILE.read_text(encoding="utf-8"))
    if args.ids:
        wanted = set(args.ids.split(","))
        problems = [p for p in problems if p["id"] in wanted]
    if args.limit:
        # Take problems round-robin across chapters so a small trial covers every topic.
        by_chapter = {}
        for p in problems:
            by_chapter.setdefault(p["chapter"], []).append(p)
        mixed = [p for group in zip(*[iter(g) for g in by_chapter.values()]) for p in group]
        leftovers = [p for p in problems if p not in mixed]
        problems = (mixed + leftovers)[:args.limit]
    configs = args.configs.split(",")

    load_dotenv()
    client = anthropic.Anthropic()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    if args.resume:
        # Keep graded results from an earlier run and skip those (problem, config) pairs.
        out_file = Path(args.resume)
        results = [r for r in json.loads(out_file.read_text(encoding="utf-8")) if r["score"] is not None]
        # Results from before --model existed were all made with the default model.
        models = {r.get("model", MODEL) for r in results}
        if models - {args.model}:
            raise SystemExit(f"{out_file} has results from {sorted(models)}, not {args.model}. "
                             "Use a separate results file per model so numbers don't get mixed.")
    else:
        short = args.model.replace("claude-", "")
        out_file = RESULTS_DIR / f"run-{short}-{datetime.now():%Y%m%d-%H%M%S}.json"
    done = {(r["id"], r["config"]) for r in results}
    spent = sum(r.get("total_cost", 0) for r in results)
    print(f"Running {len(problems)} problems x {len(configs)} configs with {args.model} -> "
          f"{out_file} ({len(done)} already done)")

    for i, problem in enumerate(problems, 1):
        for config_name in configs:
            if (problem["id"], config_name) in done:
                continue
            if args.budget and spent >= args.budget:
                print(f"\n[eval] Budget of ${args.budget:.2f} reached (spent ${spent:.2f}). "
                      f"Stopping; continue later with --resume {out_file}")
                summarize(results)
                return
            print(f"\n=== [{i}/{len(problems)}] {problem['id']} ({config_name})  spent so far ${spent:.2f} ===")
            result = run_one(client, problem, config_name, args.model)
            results.append(result)
            spent += result["total_cost"]
            print(f"[eval] score={result['score']}  ({result['parts_correct']}/{result['parts_graded']} parts)  "
                  f"{result['reason']}")
            # Save after every result so a crash never loses finished work.
            out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    summarize(results)
    print(f"\nFull results: {out_file}")


if __name__ == "__main__":
    main()
