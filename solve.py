"""
solve.py - runs the agent on a problem page from any PDF, diagrams included.

pypdf can only read a PDF's text, but most circuit problems are drawn as figures.
This script renders the page as an image and sends it to Claude with the question,
so Claude can read the circuit itself. The normal agent loop then runs: Claude
searches the notes, solves by hand, and verifies with run_spice.

The PDF is never added to the notes database.

Usage:
    python solve.py path/to/file.pdf --page 5
    python solve.py path/to/file.pdf --page 5-6      # problem continues onto the next page
    python solve.py path/to/file.pdf --page 5 --note "only part (b)"
"""

import argparse
import base64

import anthropic
import pymupdf
from dotenv import load_dotenv

from agent import ask

DPI = 150  # image resolution: sharp enough to read component labels, small enough to send

INSTRUCTION = (
    "The image(s) above are from a circuits problem set. Solve every problem shown. "
    "Read the circuit from the figure carefully and state the values and node labels "
    "you're using before you start. Follow your usual process: search the notes, solve "
    "by hand, then verify with run_spice."
)


def parse_pages(text):
    """Turn '5' into [5] and '5-6' into [5, 6]."""
    if "-" in text:
        first, last = text.split("-")
        return list(range(int(first), int(last) + 1))
    return [int(text)]


def page_images(pdf_path, pages, dpi=DPI):
    """Render the given pages (numbered from 1) as PNG image blocks for Claude."""
    blocks = []
    with pymupdf.open(pdf_path) as doc:
        for page_num in pages:
            if not 1 <= page_num <= len(doc):
                raise SystemExit(f"Page {page_num} doesn't exist; {pdf_path} has {len(doc)} pages.")
            png = doc[page_num - 1].get_pixmap(dpi=dpi).tobytes("png")
            blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.standard_b64encode(png).decode("ascii"),
                },
            })
    return blocks


def main():
    parser = argparse.ArgumentParser(description="Solve a circuit problem from a PDF page.")
    parser.add_argument("pdf", help="path to the PDF")
    parser.add_argument("--page", required=True, help="page number, or a range like 5-6")
    parser.add_argument("--note", default="", help="extra instruction, e.g. 'only part (b)'")
    args = parser.parse_args()

    pages = parse_pages(args.page)
    text = INSTRUCTION + (f"\n\nNote from the student: {args.note}" if args.note else "")
    question = page_images(args.pdf, pages) + [{"type": "text", "text": text}]

    print(f"[solve] sending page(s) {args.page} of {args.pdf}")
    load_dotenv()
    print(ask(anthropic.Anthropic(), question))


if __name__ == "__main__":
    main()
