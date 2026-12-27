"""
ingest.py - builds the searchable notes database.

Reads every course file in data/, splits the text into overlapping chunks,
and stores them in a local Chroma database (db/) with the file name and page
number attached, so the agent can cite where each answer came from.

Usage:
    python ingest.py                       # (re)build the database
    python ingest.py --search "question"   # test a search without the agent
"""

import logging
import sys
from pathlib import Path

import chromadb
from docx import Document
from pypdf import PdfReader

DATA_DIR = Path("data")
DB_DIR = "db"
COLLECTION = "notes"

CHUNK_WORDS = 400    # roughly how many words go in each chunk
OVERLAP_WORDS = 80   # words shared between neighboring chunks, so ideas aren't cut in half

# pypdf prints harmless warnings for some PDFs; hide them to keep output readable.
logging.getLogger("pypdf").setLevel(logging.ERROR)


def read_pages(path):
    """Return a list of (page_number, text) for one file.

    PDFs keep their real page numbers. Word, text, and Markdown files have no
    pages, so the whole file counts as page 1.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(path)
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if suffix == ".docx":
        text = "\n".join(p.text for p in Document(path).paragraphs)
        return [(1, text)]
    if suffix in (".txt", ".md"):
        return [(1, path.read_text(encoding="utf-8", errors="ignore"))]
    return []  # unsupported file type: skip it


def chunk_words(text):
    """Split text into chunks of CHUNK_WORDS words, overlapping by OVERLAP_WORDS."""
    words = text.split()
    if not words:
        return []
    step = CHUNK_WORDS - OVERLAP_WORDS  # each new chunk starts 320 words after the last
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            break  # this chunk already reached the end of the page
    return chunks


def get_collection(reset=False):
    """Open the Chroma collection. With reset=True, delete it first for a clean rebuild."""
    client = chromadb.PersistentClient(path=DB_DIR)
    if reset and COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    # Chroma's default embedding model turns each chunk into a vector of numbers
    # so it can be found by meaning, not just exact keyword matches.
    return client.get_or_create_collection(COLLECTION)


def ingest():
    files = sorted(p for p in DATA_DIR.iterdir() if p.is_file())
    if not files:
        print(f"No files found in {DATA_DIR}/. Add your course files and try again.")
        return

    collection = get_collection(reset=True)
    total = 0

    for path in files:
        ids, docs, metas = [], [], []
        for page_num, text in read_pages(path):
            for i, chunk in enumerate(chunk_words(text)):
                ids.append(f"{path.name}-p{page_num}-c{i}")
                docs.append(chunk)
                metas.append({"source": path.name, "page": page_num})
        if docs:
            collection.add(ids=ids, documents=docs, metadatas=metas)
        print(f"  {path.name}: {len(docs)} chunks")
        total += len(docs)

    print(f"Done. Stored {total} chunks from {len(files)} files in {DB_DIR}/")


def search(query, n=3):
    """Print the top n chunks for a query - a quick way to check retrieval works."""
    collection = get_collection()
    results = collection.query(query_texts=[query], n_results=n)
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        print(f"\n--- {meta['source']}, page {meta['page']} (distance {dist:.3f}) ---")
        print(doc[:300] + ("..." if len(doc) > 300 else ""))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--search":
        search(" ".join(sys.argv[2:]))
    else:
        ingest()
