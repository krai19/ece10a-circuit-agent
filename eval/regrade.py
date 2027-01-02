"""
regrade.py - re-grades a saved eval run consistently (no new solving).

The per-answer grader in run_eval.py decides for itself how to split the answer key
into parts, so the same problem could be graded on 1 part in one configuration and
4 in another. This script fixes that:

  1. Key parts are extracted ONCE per problem and saved to eval/key_parts.json, so
     every configuration is graded against the same list.
  2. All configurations' answers for a problem are graded in ONE call, labeled A/B/C
     in a shuffled order, so the grader sees them side by side but can't tell which
     one used SPICE. It must give a verdict for every part of every answer.
  3. The grader also sees the problem pages, so when the key gives a formula and an
     answer gives a number, it can plug in the given values instead of guessing them.

Writes <results>-regraded.json next to the input and prints the accuracy table.
Run from the project folder:
    python eval/regrade.py eval/results/run-haiku-5-5-20261231-000157.json
    python eval/regrade.py eval/results/run-...-regraded.json --retry-failed
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import anthropic
from dotenv import load_dotenv

from run_eval import GRADER_MODEL, PROBLEMS_FILE, TEXTBOOK, cost, final_answer_section, summarize
from solve import page_images

KEY_PARTS_FILE = Path("eval/key_parts.json")
# Known errors in the textbook's answer key, found by manual review. Parts listed under
# "exclude" are still graded (so grades can be compared with the review) but don't count
# toward the score; "note" is passed to the grader. Gitignored, like the key itself.
ERRATA_FILE = Path("eval/key_errata.json")
KEY_DPI = 200  # sharper than the agent's pages: key math is small (bars, exponents, fractions)
# Model that reads the key's parts once per problem (cached in KEY_PARTS_FILE). Sonnet,
# because Haiku misread small overbars and fractions in the key's images; this one-time
# step costs about $0.90 for all 63 problems.
KEY_MODEL = "claude-sonnet-5-5"
LETTERS = "ABCDEFGH"

KEY_PARTS_PROMPT = """The image(s) show a textbook answer key. Find the entry labeled {label}
("Ex" = Exercise, "Pr" = Problem). Read every answer from the IMAGE, carefully: check
which symbols each overbar covers, every exponent, and what is in each numerator and
denominator. The text below was extracted automatically and is often WRONG for math; use
it only to help you find the entry:
{answer_text}

List every separately gradable answer in that entry, in order, ONE per item:
- Use the key's own part labels (a, b, c, ...). If the entry has no part labels, use "main".
- If one part contains several separate answers (a list of expressions, or several
  quantities like "i_D = 4.7 mA, v_D = 5.7 V"), list EACH as its own item, labeled with
  the part plus a number: c1, c2, c3 ... (or main1, main2 ...).
- Copy each answer exactly, writing math in plain text (e.g. sqrt(2), I_S*R2/(R1+R2)),
  including the quantity name when the key gives one (e.g. "i_D = 4.7 mA").

Reply with only a JSON object:
{{"parts": [{{"label": "<label>", "answer": "<answer>"}}, ...]}}"""

GRADE_PROMPT = """You are grading several students' final answers to {kind} {number} against
a textbook answer key. The first image(s) show the problem (use them only to read given
values and what each part asks). The last image(s) show the answer key; the entry for
this problem is {label}.

The key's parts, which are the ONLY things to grade:
{parts}

Rules:
- A number is correct if it is within 2% of the key's value.
- Approximate key values: ONLY when the key marks a value as approximate ("≈", "about",
  "roughly", typically a graph reading), also accept the student's value if it rounds to
  the key's value at the key's number of decimal places. Procedure: count the decimal
  places in the key's number, round the student's number to that many, and compare.
  Examples: key ≈ 1.4 A, student 1.43 A -> 1.4 -> correct. Key ≈ 3 V, student 2.91 V -> 3
  -> correct. Key ≈ 1 A, student 0.93 A -> 1 -> correct. Key ≈ 1.9 A, student 1.81 A ->
  1.8 -> wrong. Apply this the same way to every student.
- Expressions are correct if mathematically equivalent (equivalent notation and units are
  fine), INCLUDING equal under a condition the part itself imposes, such as a substitution
  it gives (e.g. if the part sets A = B', then A*C*D is equivalent to B'*C*D) or given
  component values.
- If the key gives a formula and the student gives a number, plug in the values given in
  the problem to check it.
- Sign and reference conventions: if the key says answers depend on the chosen variable
  names or reference directions, or the problem leaves them to the student, accept an
  answer that is correct for the convention the student states (e.g. flipped current
  directions change signs consistently).
- Free choices: if the problem or key allows any valid choice (e.g. "one valid set"),
  accept any choice that satisfies the problem's conditions.
- If a student doesn't clearly state a final result for a part, that part is incorrect.
- Judge final results only, not method. Do NOT re-solve the problem yourself: the key is
  the reference, and your job is only to compare each final result with it.
{errata}

{answers}

Reply with only a JSON object. It must contain EVERY student letter and, for each, EVERY
part label listed above. In "notes", write math as plain text (e.g. B'C'D', sqrt(2)), never
LaTeX or backslashes:
{{"grades": {{"A": {{"<label>": true/false, ...}}, "B": {{...}}, ...}}, "notes": "<one sentence per student on anything wrong>"}}"""


def ask_json(client, content, first_key, model=GRADER_MODEL):
    """Send one grader request and parse the JSON object that starts with first_key.

    Returns (parsed object or None, cost, why) where why explains a failure.
    """
    try:
        response = client.messages.create(
            # Thinking counts toward max_tokens, so leave room for it plus the JSON.
            model=model, max_tokens=16000, messages=[{"role": "user", "content": content}]
        )
    except (anthropic.APIConnectionError, anthropic.APIStatusError) as e:
        # A dropped connection or server error fails this attempt, not the whole run.
        # (The SDK has already retried it twice.)
        return None, 0.0, f"API error: {type(e).__name__}"
    spent = cost(model, response.usage.input_tokens, response.usage.output_tokens)
    if response.stop_reason != "end_turn":
        return None, spent, f"stop_reason={response.stop_reason}"
    text = "".join(b.text for b in response.content if b.type == "text")
    # The grader sometimes writes notes before or after the JSON, so find the object by
    # its first key, then let raw_decode read exactly one object (braces in strings are fine).
    for candidate in (text, re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text)):
        # The second candidate repairs LaTeX like \overline written with a single
        # backslash, which is invalid JSON, by doubling stray backslashes.
        match = re.search(r'\{\s*"' + first_key + '"', candidate)
        if not match:
            return None, spent, "no JSON object in reply"
        try:
            return json.JSONDecoder().raw_decode(candidate, match.start())[0], spent, ""
        except ValueError:
            continue
    return None, spent, "invalid JSON in reply"


def key_parts(client, problem, cache):
    """Return the fixed list of key parts for a problem, extracting it once if needed."""
    if problem["id"] in cache:
        return cache[problem["id"]], 0.0
    content = page_images(TEXTBOOK, problem["answer_pages"], dpi=KEY_DPI) + [{
        "type": "text",
        "text": KEY_PARTS_PROMPT.format(label=problem["id"], answer_text=problem["answer_text"]),
    }]
    result, spent, _ = ask_json(client, content, "parts", model=KEY_MODEL)
    parts = (result or {}).get("parts") or []
    parts = [p for p in parts if p.get("label") and p.get("answer")]
    if parts:
        cache[problem["id"]] = parts
        KEY_PARTS_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    return parts, spent


def normalize_row(row):
    """Accept harmless variations in the grader's reply: labels like "(a)" or " A " for
    "a", and "true"/"false" written as strings instead of JSON booleans."""
    clean = {}
    for label, value in (row or {}).items():
        key = str(label).strip().strip("()").strip().lower()
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            value = value.strip().lower() == "true"
        clean[key] = value
    return clean


def grade_together(client, problem, parts, runs, errata_note=""):
    """Grade all runs for one problem in one call. Returns ({config: {label: bool}}, notes, cost)."""
    # Shuffle the order with a fixed seed per problem, so re-running gives the same labels.
    order = list(runs)
    random.Random(problem["id"]).shuffle(order)
    letter_of = {r["config"]: LETTERS[i] for i, r in enumerate(order)}

    parts_text = "\n".join(f"  ({p['label']}) {p['answer']}" for p in parts)
    answers_text = "\n\n".join(
        f"Student {letter_of[r['config']]}'s final answer:\n<<<\n{final_answer_section(r['answer'])}\n>>>"
        for r in order
    )
    errata = f"- Known issue in this key entry (from manual review): {errata_note}" if errata_note else ""
    content = (page_images(TEXTBOOK, problem["problem_pages"])
               + page_images(TEXTBOOK, problem["answer_pages"], dpi=KEY_DPI) + [{
        "type": "text",
        "text": GRADE_PROMPT.format(kind=problem["kind"], number=problem["id"][2:], label=problem["id"],
                                    parts=parts_text, answers=answers_text, errata=errata),
    }])

    labels = [p["label"] for p in parts]
    spent_total = 0.0
    why = ""
    for attempt in range(3):  # retry if the reply is cut off or missing anything
        result, spent, why = ask_json(client, content, "grades")
        spent_total += spent
        grades = {str(k).strip().upper(): v for k, v in ((result or {}).get("grades") or {}).items()}
        verdicts = {}
        missing = []
        for config, letter in letter_of.items():
            row = normalize_row(grades.get(letter))
            absent = [lbl for lbl in labels if not isinstance(row.get(lbl.lower()), bool)]
            if absent:
                missing.append(f"{letter}: {absent}")
            else:
                verdicts[config] = {lbl: row[lbl.lower()] for lbl in labels}
        if len(verdicts) == len(order):
            return verdicts, (result or {}).get("notes", ""), spent_total
        # Say exactly what was missing, and keep the reply's shape for debugging.
        why = why or f"missing {missing}; reply grades looked like {json.dumps(grades)[:300]}"
    return None, f"grader failed 3 times (last: {why})", spent_total


def main():
    parser = argparse.ArgumentParser(description="Re-grade a saved eval run consistently.")
    parser.add_argument("results", help="results file from run_eval.py (or a -regraded file with --retry-failed)")
    parser.add_argument("--retry-failed", action="store_true",
                        help="re-grade only the ungraded problems in a -regraded file, in place")
    args = parser.parse_args()

    results_file = Path(args.results)
    results = json.loads(results_file.read_text(encoding="utf-8"))
    problems = {p["id"]: p for p in json.loads(PROBLEMS_FILE.read_text(encoding="utf-8"))}
    cache = json.loads(KEY_PARTS_FILE.read_text(encoding="utf-8")) if KEY_PARTS_FILE.exists() else {}
    errata = json.loads(ERRATA_FILE.read_text(encoding="utf-8")) if ERRATA_FILE.exists() else {}

    load_dotenv()
    client = anthropic.Anthropic()
    if args.retry_failed:
        out_file = results_file
        todo = {r["id"] for r in results if r["score"] is None}
        regraded = [r for r in results if r["id"] not in todo]  # keep everything that worked
    else:
        out_file = results_file.with_name(results_file.stem + "-regraded.json")
        todo = None
        regraded = []

    ids = [pid for pid in dict.fromkeys(r["id"] for r in results) if todo is None or pid in todo]
    spent = 0.0
    for i, pid in enumerate(ids, 1):
        problem = problems[pid]
        runs = [r for r in results if r["id"] == pid and r.get("answer")]
        parts, c1 = key_parts(client, problem, cache)
        fix = errata.get(pid, {})
        excluded = set(fix.get("exclude", []))
        verdicts, notes, c2 = (grade_together(client, problem, parts, runs, fix.get("note", ""))
                               if parts else (None, "no key parts", 0.0))
        spent += c1 + c2

        for r in [r for r in results if r["id"] == pid]:
            # On a retry the "old" grade is already stored; keep the original one.
            new = dict(r, old_score=r.get("old_score", r["score"]),
                       old_parts_correct=r.get("old_parts_correct", r["parts_correct"]),
                       old_parts_graded=r.get("old_parts_graded", r["parts_graded"]))
            v = (verdicts or {}).get(r["config"])
            if v is None:
                new.update(score=None, parts_correct=0, parts_graded=0, part_verdicts=None,
                           reason=f"regrade failed: {notes}")
            else:
                # Score only the parts whose key is reliable; keep all verdicts for comparison.
                counted = {lbl: ok for lbl, ok in v.items() if lbl not in excluded}
                correct = sum(counted.values())
                new.update(score=correct / len(counted), parts_correct=correct, parts_graded=len(counted),
                           all_parts_correct=sum(v.values()), all_parts_graded=len(v),
                           excluded_parts=sorted(excluded & set(v)), part_verdicts=v, reason=notes)
            regraded.append(new)

        status = "ok" if verdicts else f"FAILED ({notes})"
        line = "  ".join(f"{r['config']}={sum(verdicts[r['config']].values())}/{len(parts)}"
                         for r in runs if verdicts and r["config"] in verdicts)
        print(f"[{i}/{len(ids)}] {pid}: {len(parts)} key parts  {line}  {status}  (${spent:.3f})", flush=True)
        out_file.write_text(json.dumps(regraded, indent=2, ensure_ascii=False), encoding="utf-8")

    summarize(regraded)
    print(f"Re-grading cost: ${spent:.2f}")
    print(f"Regraded results: {out_file}")


if __name__ == "__main__":
    main()
