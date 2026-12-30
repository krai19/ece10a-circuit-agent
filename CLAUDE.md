# ECE 10A Circuit Agent

An agentic AI assistant for UCSB ECE 10A (circuits). It answers questions from my own course
material (RAG), and later verifies its circuit analysis by running SPICE simulations.
The goal is a standout resume project, so code quality, measurable results, and a clean
public GitHub repo matter.

## About me (how to work with me)
- I'm a Computer Engineering student, new to building AI agents and Python project setup.
- I'm on **Windows** (PowerShell, VS Code).
- Before running a command or making a big change, explain in 1-2 plain sentences what it
  does and why. I want to understand my own project well enough to explain it in interviews.
- When explaining math, break it into small concrete steps instead of compressed notation.
- Keep changes small and focused. After each working milestone, suggest a git commit message.

## Current status
- **v0.1 Beta: done** (RAG agent with one tool, `search_notes`; 157 chunks from 11 PDFs)
- **v0.2: done** (`run_spice` with ngspice via subprocess, non-circular verification
  rules, `solve.py` for PDF page images; 13/13 SPICE tests pass)
- **Working on: v0.3** (eval harness; first need an answer key for `problems/`)
- Update this line whenever a version is finished.

## Roadmap (each version = an upgraded resume bullet)
1. **v0.1 Beta** — CLI agent with tool calling + retrieval over course files, cites (file, page).
2. **v0.2** — `run_spice` tool: agent writes a SPICE netlist, runs ngspice (via PySpice or
   subprocess), compares simulation vs. its hand calculation, and self-corrects.
3. **v0.3** — Evaluation harness: 50-100 circuit problems with known answers in `eval/`.
   Report accuracy for: LLM only vs. +RAG vs. +RAG+simulation. Results go in the README.
4. **v0.4** — Schematic image -> netlist using a vision model.
5. **v1.0** — Web UI showing agent steps and waveform plots, deployed; benchmark Claude vs. a
   local Ollama model (accuracy, cost per question, latency).

## Project structure
- `ingest.py` — reads files in `data/` (PDF, .docx, .txt, .md), chunks them (~400 words,
  80 overlap), stores them in a local Chroma DB in `db/` with source + page metadata.
- `agent.py` — the agent loop: sends the question + tool definitions to the Claude API,
  runs requested tools, repeats until a final answer (max 6 steps).
- `spice.py` — runs an agent-written netlist through `ngspice_con -b` in a temp folder
  (10 s timeout), blocks `.control`/`.include`/`shell` etc., parses the ASCII raw file.
- `solve.py` — renders a PDF page (150 DPI) and sends it to the agent so Claude can read
  circuit diagrams. Never indexes the PDF.
- `test_spice.py` — known-answer circuit tests for `spice.py` (no Claude involved).
- `data/` — my course files (NOT committed).
- `problems/` — exam/homework PDFs for testing (NOT committed; never put them in `data/`,
  or the agent could look up answers instead of solving).
- `db/` — generated Chroma database (NOT committed; rebuild with `python ingest.py`).
- `requirements.txt` — Python dependencies (`tokenizers<1.0` is pinned: chromadb 1.5.x
  breaks with tokenizers 1.0).
- `README.md` — public project overview for GitHub; update the roadmap checkboxes per version.

## Commands (Windows PowerShell)
```
py -3.13 -m venv .venv            # create virtual environment (once; 3.14 is also installed)
.venv\Scripts\Activate.ps1        # activate it (every new terminal)
pip install -r requirements.txt   # install dependencies
python ingest.py                  # (re)build the notes database
python ingest.py --search "query" # test retrieval without the agent
python agent.py                   # interactive mode
python agent.py "your question"   # single question
python solve.py file.pdf --page 5 # solve a PDF page (also --page 5-6, --note "...")
python test_spice.py              # check spice.py (needs ngspice on PATH)
```
If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Rules
- **Never read, print, or commit `.env`.** It holds my Anthropic API key. If the key seems
  wrong, tell me to check it myself.
- **Never commit `data/`** — course materials are my professor's and must not be public.
- Keep `.gitignore` covering `.env`, `.venv/`, `db/`, `data/`, `problems/`, `__pycache__/`.
- `run_spice` verification must never be circular: no hand-calculated values in netlists,
  nonlinear parts modeled by their I-V law (D model or B-source), every option simulated.
  See `SYSTEM_PROMPT` in `agent.py`.
- The model name lives in the `MODEL` constant in `agent.py`. If the API rejects it, check
  Anthropic's docs for the current model ID rather than guessing.
- New tools follow the existing pattern: add a schema to `TOOLS`, a Python function, and a
  branch in `run_tool()`. Print each tool call as `[agent] name: input` so the loop is visible.
- Prefer simple, readable code with comments in plain English over clever abstractions.
  No LangChain/LlamaIndex unless I ask — the point is to show I understand the agent loop.
- Every new feature should come with a quick way to test it, and v0.3+ changes should be
  checked against the eval set before calling them improvements.
