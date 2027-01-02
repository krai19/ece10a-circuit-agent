"""
analyze.py - summarizes a (re)graded eval run: per-chapter accuracy, head-to-head
comparisons between configurations, cost, and which problems to spot-check by hand.

No API calls: this only reads saved results.
Run from the project folder:
    python eval/analyze.py eval/results/run-haiku-5-5-20261231-000157-regraded.json
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

CONFIGS = ["llm", "rag", "full"]
NAMES = {"llm": "LLM only", "rag": "+ RAG", "full": "+ RAG + SPICE"}
CHAPTERS = {1: "Circuit abstraction", 2: "Resistive networks", 3: "Network theorems",
            4: "Nonlinear circuits", 5: "Digital abstraction", 6: "MOSFET switch"}


def main():
    results = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    problems = {p["id"]: p for p in json.loads(Path("eval/problems.json").read_text(encoding="utf-8"))}
    score = {(r["id"], r["config"]): r["score"] for r in results}
    ids = list(dict.fromkeys(r["id"] for r in results))

    print("Accuracy by chapter (mean part score):")
    print(f"  {'chapter':28} {'n':>3} " + " ".join(f"{NAMES[c]:>14}" for c in CONFIGS))
    for ch, name in CHAPTERS.items():
        ch_ids = [i for i in ids if problems[i]["chapter"] == ch]
        if not ch_ids:
            continue
        cells = [sum(score[(i, c)] for i in ch_ids) / len(ch_ids) for c in CONFIGS]
        print(f"  {ch} {name:26} {len(ch_ids):>3} " + " ".join(f"{v:>14.0%}" for v in cells))

    print("\nHead-to-head (per problem, by part score):")
    for a, b in [("rag", "llm"), ("full", "llm"), ("full", "rag")]:
        better = [i for i in ids if score[(i, a)] > score[(i, b)]]
        worse = [i for i in ids if score[(i, a)] < score[(i, b)]]
        print(f"  {NAMES[a]} vs {NAMES[b]}: better on {len(better)}, worse on {len(worse)}, "
              f"same on {len(ids) - len(better) - len(worse)}")
        print(f"      better: {better}")
        print(f"      worse:  {worse}")

    flips = [r for r in results if r.get("old_score") is not None and (r["old_score"] == 1) != (r["score"] == 1)]
    print(f"\nRe-grading changed 'fully correct' on {len(flips)} answers:")
    for r in flips:
        print(f"  {r['id']}/{r['config']}: old {r['old_parts_correct']}/{r['old_parts_graded']} "
              f"-> new {r['parts_correct']}/{r['parts_graded']}")

    total = sum(r.get("total_cost", 0) for r in results)
    print(f"\nSolve + first grading cost: ${total:.2f} for {len(results)} answers")

    # Problems worth checking by hand: re-grading flipped them, or the configs disagree.
    disagree = [i for i in ids if len({score[(i, c)] for c in CONFIGS}) > 1]
    flipped = sorted({r["id"] for r in flips})
    check = sorted(set(disagree) | set(flipped), key=ids.index)
    print(f"\nSpot-check list ({len(check)} problems where configs disagree or re-grading flipped a result):")
    print("  " + ",".join(check))


if __name__ == "__main__":
    main()
