"""
calibrate.py - measures how well the automatic grader agrees with a manual review.

The reference grades below come from an independent review of 14 problems (42 answers)
done in claude.ai with a stronger model, reading the answer-key images directly. They
are fractions of parts correct over ALL printed key parts, so the comparison uses the
grader's all-parts verdicts (parts excluded as key errata are included here too).

No API calls. Run from the project folder:
    python eval/calibrate.py eval/results/run-haiku-5-5-20261231-000157-regraded.json
"""

import json
import sys
from pathlib import Path

# problem: (LLM only, + RAG, + RAG + SPICE) as (parts correct, parts)
REVIEW = {
    "Ex4.3": ((0, 2), (2, 2), (2, 2)),
    "Ex2.9": ((15, 15), (15, 15), (15, 15)),
    "Pr2.5": ((5, 5), (5, 5), (4, 5)),
    "Ex3.17": ((1, 2), (2, 2), (2, 2)),
    "Pr4.1": ((13, 16), (8, 16), (9, 16)),
    "Pr4.3": ((2, 6), (2, 6), (0, 6)),
    "Pr4.11": ((2, 6), (2, 6), (2, 6)),
    "Ex5.7": ((5, 8), (5, 8), (6, 8)),
    "Pr5.7": ((1, 1), (1, 1), (1, 1)),
    "Pr5.9": ((0, 2), (0, 2), (2, 2)),
    "Ex6.3": ((1, 4), (4, 4), (4, 4)),
    "Ex6.7": ((1, 7), (1, 7), (1, 7)),
    "Pr6.3": ((0, 2), (0, 2), (0, 2)),
    "Pr3.5": ((1, 3), (3, 3), (3, 3)),
}
CONFIGS = ["llm", "rag", "full"]


def main():
    results = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    by_key = {(r["id"], r["config"]): r for r in results}

    agree, rows, gaps = 0, 0, []
    for pid, grades in REVIEW.items():
        for config, (ref_c, ref_n) in zip(CONFIGS, grades):
            r = by_key.get((pid, config))
            rows += 1
            if not r or r["score"] is None:
                gaps.append(f"{pid}/{config}: not graded")
                continue
            # Older results files have no all-parts fields; their regular fields are all parts.
            c = r.get("all_parts_correct", r["parts_correct"])
            n = r.get("all_parts_graded", r["parts_graded"])
            # Part counts can differ between readers of the key (e.g. one list vs. separate
            # items), so compare the share of parts correct rather than the raw counts.
            if abs(c / n - ref_c / ref_n) < 1e-9:
                agree += 1
            else:
                gaps.append(f"{pid}/{config}: grader {c}/{n}  review {ref_c}/{ref_n}")

    print(f"Grader agrees with the manual review on {agree} of {rows} answers")
    for g in gaps:
        print("  " + g)


if __name__ == "__main__":
    main()
