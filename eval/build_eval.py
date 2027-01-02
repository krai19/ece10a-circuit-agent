"""
build_eval.py - builds the eval set (eval/problems.json) from the textbook.

The textbook's "Answers to Selected Problems" section gives short final answers
labeled like "Pr4.11" (Problem 4.11) or "Ex5.1" (Exercise 5.1). For every answered
problem in the chapters we care about, this script records:
  - which PDF page(s) show the problem, plus any page holding a figure it mentions
  - which answer-key page(s) hold its answer, and the answer's extracted text

The agent is later shown only the problem pages; the grader is shown only the
answer pages. Run from the project folder:
    python eval/build_eval.py
"""

import json
import re
from pathlib import Path

import pymupdf

TEXTBOOK = Path("problems/Agarwal and Lang (2005) Foundations of Analog and Digital.pdf")
OUTPUT = Path("eval/problems.json")

CHAPTERS = range(1, 7)       # 1-6: circuits, resistive networks, theorems, nonlinear, digital, MOSFET
BODY_PAGES = range(26, 950)  # PDF pages of chapters 1-16 (before the appendices)
ANSWER_PAGES = range(984, 996)  # PDF pages of "Answers to Selected Problems"
PAGE_OFFSET = 25             # printed page number = PDF page - 25
MAX_PROBLEM_PAGES = 3        # cap on pages sent per problem (keeps cost down)

# Answer key labels: "Ex5.1", "Pr4.11"
ANSWER_LABEL = re.compile(r"\b(Ex|Pr)\s?(\d{1,2})\.(\d{1,2})\b")
# Problem headings in the chapters come out of text extraction letter-spaced:
# "e x e r c i s e 2.10", "p r o b l e m 2.1"
PROBLEM_HEADING = re.compile(r"^(e x e r c i s e|p r o b l e m)\s+(\d{1,2})\.(\d{1,2})\s*$", re.M)
FIGURE_REF = re.compile(r"Figure\s+(\d{1,2}\.\d{1,3})")
FIGURE_CAPTION = re.compile(r"^FIGURE\s+(\d{1,2}\.\d{1,3})\s*$", re.M)


def read_answers(doc):
    """Return {"Pr4.11": {"pages": [...], "text": "..."}} from the answer-key section."""
    # Find every label with the page it's on, in reading order.
    found = []
    for pdf_page in ANSWER_PAGES:
        text = doc[pdf_page - 1].get_text()
        for m in ANSWER_LABEL.finditer(text):
            found.append((pdf_page, m.start(), m.end(), f"{m.group(1)}{m.group(2)}.{m.group(3)}", text))

    answers = {}
    for i, (page, start, end, label, text) in enumerate(found):
        # The answer runs until the next label. If the next label is on a later page,
        # the answer may continue onto that page, so include it for the grader.
        nxt = found[i + 1] if i + 1 < len(found) else None
        if nxt and nxt[0] == page:
            body, pages = text[end:nxt[1]], [page]
        else:
            body = text[end:]
            pages = [page] + ([nxt[0]] if nxt else [])
        answers.setdefault(label, {"pages": pages, "text": " ".join(body.split())})
    return answers


def index_book(doc):
    """Find where each problem heading and each figure caption appears in the chapters."""
    problem_pages = {}  # "Pr4.11" -> (pdf_page, problem text on that page)
    figure_pages = {}   # "4.25" -> pdf_page
    for pdf_page in BODY_PAGES:
        text = doc[pdf_page - 1].get_text()
        for m in FIGURE_CAPTION.finditer(text):
            figure_pages.setdefault(m.group(1), pdf_page)
        headings = list(PROBLEM_HEADING.finditer(text))
        for i, m in enumerate(headings):
            kind = "Ex" if m.group(1).startswith("e") else "Pr"
            label = f"{kind}{m.group(2)}.{m.group(3)}"
            end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            is_last_on_page = i + 1 == len(headings)
            problem_pages.setdefault(label, (pdf_page, text[m.end():end], is_last_on_page))
    return problem_pages, figure_pages


def main():
    doc = pymupdf.open(TEXTBOOK)
    answers = read_answers(doc)
    problem_pages, figure_pages = index_book(doc)

    problems, missing = [], []
    for label, answer in answers.items():
        chapter = int(label[2:].split(".")[0])
        if chapter not in CHAPTERS:
            continue
        if label not in problem_pages:
            missing.append(label)
            continue
        start_page, text, is_last_on_page = problem_pages[label]
        pages = [start_page]
        if is_last_on_page and start_page + 1 in BODY_PAGES:
            pages.append(start_page + 1)  # the problem may continue onto the next page
        for fig in FIGURE_REF.findall(text):
            if fig in figure_pages and figure_pages[fig] not in pages:
                pages.append(figure_pages[fig])
        pages = sorted(pages)[:MAX_PROBLEM_PAGES]

        problems.append({
            "id": label,
            "kind": "Exercise" if label.startswith("Ex") else "Problem",
            "chapter": chapter,
            "problem_pages": pages,
            "printed_pages": [p - PAGE_OFFSET for p in pages],
            "answer_pages": answer["pages"],
            "answer_text": answer["text"],
        })

    problems.sort(key=lambda p: (p["chapter"], p["kind"], int(p["id"].split(".")[1])))
    OUTPUT.write_text(json.dumps(problems, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote {len(problems)} problems to {OUTPUT}")
    for ch in CHAPTERS:
        n = sum(1 for p in problems if p["chapter"] == ch)
        print(f"  chapter {ch}: {n}")
    if missing:
        print(f"Answer found but problem not located ({len(missing)}): {missing}")


if __name__ == "__main__":
    main()
