# ECE 10A Circuit Agent

An AI agent that solves circuit-analysis problems for UCSB ECE 10A. It answers from my
course notes with (file, page) citations, solves problems by hand, and then **verifies
its own answers by writing and running SPICE simulations**, correcting itself when the
two disagree. It can read problems straight from PDF pages, circuit diagrams included.
Built from scratch on the Claude API with a hand-written tool-calling loop (no
LangChain), so every step of the agent is visible and explainable.

**Status:** v0.2 (retrieval + SPICE verification + reading problems from PDF images).
Next: an evaluation harness to measure accuracy. See [Roadmap](#roadmap).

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

### Verifying with simulation (v0.2)

On a past final-exam question (pick which of five nonlinear elements gives V_L = 5 V),
`solve.py` sends the page image to Claude. Claude reads the circuit from the figure,
solves it by hand, then models **each** element by its real I-V law and simulates all
five:

```
[agent] run_spice: {'netlist': 'VS in 0 7.5\nRs in a 200\nRL a 0 800\nBA a 0 I = V(a) > 1 ? 6.25m*(V(a)-1)^2 : 0'}
...  (one run per element A-E)

| Element | V_T | Simulated V_L |
| A | 1 V | 2.79 V |   | B | 2 V | 3.56 V |   | C | 3 V | 4.30 V |
| D | 4 V | 5.000 V |  | E | 5 V | 5.62 V |
Only D gives V_L = 5 V - hand result verified by simulation.
```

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
4. **Simulation check** (`spice.py`): for numerical problems Claude writes a SPICE netlist
   and calls `run_spice`. The netlist is treated as untrusted input: lines that could run
   commands or read files (`.control`, `.include`, `shell`, ...) are rejected, and ngspice
   runs in an empty temp folder with a 10 s timeout. Results are parsed from ngspice's
   ASCII raw file, and any skipped line or error counts as a failure.
5. **Honest verification**: a simulation that can't fail proves nothing, so the agent
   may not put hand-calculated values into a netlist, must model diodes and other
   nonlinear parts by their real I-V law, and must simulate every option on
   multiple-choice questions.
6. **Problems from PDFs** (`solve.py`): renders a page as an image so Claude can read the
   circuit diagram itself, then runs the same agent loop.

## Setup (Windows PowerShell)

Requires Python 3.13, an [Anthropic API key](https://console.anthropic.com), and
[ngspice](https://ngspice.sourceforge.io) with its `bin` folder on PATH
(`ngspice_con -v` should work in a new terminal).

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
python solve.py problem.pdf --page 5    # solve the problem(s) on a PDF page, diagrams included
python ingest.py --search "your query"  # test retrieval without the agent
python test_spice.py                    # check the simulator against known circuits
```

## Project structure

| File | Purpose |
|---|---|
| `ingest.py` | Reads `data/`, chunks text, builds the Chroma database in `db/` |
| `agent.py` | Tool definitions (`search_notes`, `run_spice`), verification rules, and the agent loop |
| `spice.py` | Sandboxed ngspice runner: netlist safety check, DC operating point, raw-file parsing |
| `solve.py` | Renders a PDF page to an image and runs the agent on it |
| `test_spice.py` | 13 checks: known circuits, real diode model, nonlinear B-sources, blocked netlists |
| `requirements.txt` | Python dependencies (`tokenizers` pinned below 1.0 for Chroma compatibility) |

Course materials (`data/`), problem sets (`problems/`), the generated database (`db/`),
and the API key (`.env`) are excluded from the repo.

## Roadmap

- [x] **v0.1** - CLI agent with tool calling and retrieval over course notes, with (file, page) citations
- [x] **v0.2** - `run_spice` tool: the agent writes a SPICE netlist, runs ngspice, compares
      simulation against its hand calculation, and self-corrects; `solve.py` reads
      problems from PDF page images
- [ ] **v0.3** - Evaluation harness: 50-100 circuit problems with known answers, reporting
      accuracy for LLM only vs. +RAG vs. +RAG+simulation
- [ ] **v0.4** - Schematic image to netlist using a vision model
- [ ] **v1.0** - Web UI showing agent steps and waveform plots; benchmark Claude vs. a local
      Ollama model on accuracy, cost per question, and latency

## Tech

Python · Claude API (tool use, vision) · ChromaDB · ngspice · pypdf · PyMuPDF
