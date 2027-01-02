"""
export_review.py - turns an eval results file into a review packet for manual checking.

Writes eval/review/<run name>/ containing:
  review.md          - for each problem: the textbook's answer, each configuration's
                       FINAL ANSWER section, and the automatic grade, plus instructions
                       for checking it in a claude.ai chat
  answer_key/*.png   - images of the answer-key pages (the extracted text of the key
                       can garble math, so upload these alongside review.md)

No API calls: this only reads files that already exist. For a regraded file it also
shows the fixed key parts and each part's verdict.
Run from the project folder:
    python eval/export_review.py eval/results/run-X.json
    python eval/export_review.py eval/results/run-X-regraded.json --ids Ex4.3,Ex5.7
"""

import argparse
import json
from pathlib import Path

import pymupdf

TEXTBOOK = "problems/Agarwal and Lang (2005) Foundations of Analog and Digital.pdf"
PROBLEMS_FILE = Path("eval/problems.json")
KEY_PARTS_FILE = Path("eval/key_parts.json")
CONFIG_NAMES = {"llm": "LLM only", "rag": "+ RAG (notes)", "full": "+ RAG + SPICE"}
DPI = 110  # readable for the key's small print, small enough to upload

INSTRUCTIONS = """# Eval review packet

**How to use this in claude.ai:** start a new chat, upload this file and every image in
`answer_key/`, and paste:

> You are checking an automatic grader. For each problem below, find its entry in the
> answer-key images (labels like Ex2.1 = Exercise 2.1, Pr4.3 = Problem 4.3). For each
> configuration, count how many parts that have a key answer are correct (within 2%, or
> an equivalent expression). Then give me a table: problem | config | your grade |
> auto grade | agree? and list every disagreement with a one-line reason.

Grades are written as parts correct / parts graded. Parts the key leaves out aren't graded.
"""


def final_answer_section(answer):
    idx = answer.upper().rfind("FINAL ANSWER")
    return (answer[idx:] if idx != -1 else answer[-1500:]).strip()


def main():
    parser = argparse.ArgumentParser(description="Export eval results as a review packet.")
    parser.add_argument("results", help="results file (run-X.json or run-X-regraded.json)")
    parser.add_argument("--ids", help="comma-separated problem ids to include (default: all)")
    args = parser.parse_args()

    results_file = Path(args.results)
    results = json.loads(results_file.read_text(encoding="utf-8"))
    if args.ids:
        wanted = set(args.ids.split(","))
        results = [r for r in results if r["id"] in wanted]
    problems = {p["id"]: p for p in json.loads(PROBLEMS_FILE.read_text(encoding="utf-8"))}
    key_parts = json.loads(KEY_PARTS_FILE.read_text(encoding="utf-8")) if KEY_PARTS_FILE.exists() else {}

    out_dir = Path("eval/review") / (results_file.stem + ("-selected" if args.ids else ""))
    key_dir = out_dir / "answer_key"
    key_dir.mkdir(parents=True, exist_ok=True)

    # Keep problems in the order they were run.
    ids = list(dict.fromkeys(r["id"] for r in results))
    key_pages = sorted({page for pid in ids for page in problems[pid]["answer_pages"]})

    # Save the answer-key pages as images.
    with pymupdf.open(TEXTBOOK) as doc:
        for page in key_pages:
            doc[page - 1].get_pixmap(dpi=DPI).save(str(key_dir / f"key_pdf_page_{page}.png"))

    lines = [INSTRUCTIONS]
    for pid in ids:
        p = problems[pid]
        lines += [
            f"\n## {pid} ({p['kind']} {pid[2:]}, chapter {p['chapter']})",
            f"Answer key image(s): " + ", ".join(f"`key_pdf_page_{pg}.png`" for pg in p["answer_pages"]),
            f"\n**Key text (extracted, math may be garbled):** {p['answer_text']}",
        ]
        parts = key_parts.get(pid) if any(r.get("part_verdicts") for r in results if r["id"] == pid) else None
        if parts:
            lines.append("\n**Key parts the grader used:** " +
                         "; ".join(f"({kp['label']}) {kp['answer']}" for kp in parts))
        runs = [r for r in results if r["id"] == pid]
        if runs and runs[0].get("reason"):
            lines.append(f"\n**Grader notes:** {runs[0]['reason']}")
        for r in runs:
            grade = (f"{r['parts_correct']}/{r['parts_graded']}" if r["score"] is not None
                     else "not graded")
            lines.append(f"\n### {CONFIG_NAMES.get(r['config'], r['config'])} - auto grade: {grade}")
            if r.get("part_verdicts"):
                lines.append("Per part: " + ", ".join(
                    f"{label} {'correct' if ok else 'wrong'}" for label, ok in r["part_verdicts"].items()))
            lines += ["```", final_answer_section(r["answer"]) or "(no answer)", "```"]

    review = out_dir / "review.md"
    review.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {review} ({len(ids)} problems, {len(results)} answers)")
    print(f"Wrote {len(key_pages)} answer-key image(s) to {key_dir}")


if __name__ == "__main__":
    main()
