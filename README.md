# ECE 10A Circuit Agent

An AI agent that answers circuit-analysis questions from UCSB ECE 10A course notes,
citing the exact file and page each fact comes from. Built from scratch on the Claude
API with a hand-written tool-calling loop (no LangChain), so every step of the agent
is visible and explainable.

**Status:** v0.1 Beta (retrieval-augmented agent with one tool). Next: SPICE simulation
to verify its own answers. See [Roadmap](#roadmap).

## Example

```
> python agent.py "How do I find the Thevenin resistance of a circuit that has a dependent source?"

[agent] search_notes: {'query': 'Thevenin resistance with a dependent source'}
[agent] search_notes: {'query': 'test source method find Rth dependent sources cannot be turned off'}

Use the test-source method: zero only the independent sources, keep the dependent
source, apply a test current iT, and compute Rth = vT/iT (ECE10A_Lecture4.pdf, p. 13).
...
Worked example: Rth = 1/(G1 + G2 - g) = 1/(0.75 mS) = 1.33 kΩ (ECE10A_Lecture4.pdf, p. 13)
```

The agent decided on its own to run a second, more specific search after the first
results introduced the test-source method.

## How it works

```
data/ (course PDFs) --ingest.py--> Chroma vector DB (db/)
                                          ^
                                          | search_notes(query)
question --> agent.py <---- loop ----> Claude API
                |
                v
     answer with (file, page) citations
```

1. **Ingest** (`ingest.py`): extracts text from each PDF page by page, splits it into
   ~400-word chunks with 80-word overlap (so ideas aren't cut at chunk boundaries), and
   stores them in a local Chroma database with `source` and `page` metadata. Chunks never
   span pages, so every citation is exact.
2. **Agent loop** (`agent.py`): sends the question and a `search_notes` tool definition to
   Claude. When Claude requests a search, the script runs it against Chroma and returns
   the top passages labeled `[file, p. N]`. This repeats (max 6 steps) until Claude
   returns a final answer.
3. **Grounding**: the system prompt requires Claude to search before answering, cite each
   fact as (file, page), and say explicitly when the notes don't cover something.

## Setup (Windows PowerShell)

Requires Python 3.13 and an [Anthropic API key](https://console.anthropic.com).

```
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project folder:
```
ANTHROPIC_API_KEY=your-key-here
```

Put your course files (PDF, .docx, .txt, .md) in `data/`, then build the database:
```
python ingest.py
```

## Usage

```
python agent.py                         # interactive mode
python agent.py "your question"         # single question
python ingest.py --search "your query"  # test retrieval without the agent
```

## Project structure

| File | Purpose |
|---|---|
| `ingest.py` | Reads `data/`, chunks text, builds the Chroma database in `db/` |
| `agent.py` | Tool definitions, `search_notes`, and the agent loop |
| `requirements.txt` | Python dependencies (`tokenizers` pinned below 1.0 for Chroma compatibility) |

Course materials (`data/`), the generated database (`db/`), and the API key (`.env`)
are excluded from the repo.

## Roadmap

- [x] **v0.1** - CLI agent with tool calling and retrieval over course notes, with (file, page) citations
- [ ] **v0.2** - `run_spice` tool: the agent writes a SPICE netlist, runs ngspice, compares
      simulation against its hand calculation, and self-corrects
- [ ] **v0.3** - Evaluation harness: 50-100 circuit problems with known answers, reporting
      accuracy for LLM only vs. +RAG vs. +RAG+simulation
- [ ] **v0.4** - Schematic image to netlist using a vision model
- [ ] **v1.0** - Web UI showing agent steps and waveform plots; benchmark Claude vs. a local
      Ollama model on accuracy, cost per question, and latency

## Tech

Python · Claude API (tool use) · ChromaDB · pypdf
