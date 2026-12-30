"""
spice.py - runs a SPICE netlist through ngspice and returns the DC results.

The agent (Claude) writes only the circuit lines, e.g.
    V1 1 0 10
    R1 1 2 1k
    R2 2 0 2k
This file checks them for unsafe commands, adds the simulation commands itself,
runs ngspice in batch mode, and reads the node voltages and source currents
out of its text output.

Quick test:
    python test_spice.py
"""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

TIMEOUT_SECONDS = 10

# Lines starting with these could run shell commands or read files, so a netlist
# written by the agent may not contain them.
BLOCKED_DIRECTIVES = (".control", ".endc", ".include", ".inc", ".lib")
BLOCKED_WORDS = ("shell", "exec", "wrdata", "write", "source")

# Normal SPICE lines that this file adds itself. If the agent includes them they're
# dropped instead of rejected, since writing them is standard SPICE practice.
WRAPPER_DIRECTIVES = (".op", ".print", ".end", ".title")

# ngspice output containing any of these means part of the circuit was skipped or
# failed, so the numbers can't be trusted even if some came back.
FAILURE_SIGNS = ("error", "ignored", "singular", "no such", "unknown")


class SpiceError(Exception):
    """Raised when a netlist is rejected or the simulation fails."""


def find_ngspice():
    """Return the path to ngspice's console program, or raise if it isn't installed."""
    path = shutil.which("ngspice_con") or shutil.which("ngspice")
    if not path:
        # Worded for the agent: this is a setup problem, so retrying can't help.
        raise SpiceError(
            "ngspice is not installed or not on PATH. This is a setup problem, not a "
            "netlist problem: do not retry run_spice. Say the answer is not "
            "simulator-verified and check it independently by hand."
        )
    return path


def check_netlist(netlist):
    """Raise SpiceError if any line could do something other than describe a circuit."""
    for line in netlist.splitlines():
        stripped = line.strip().lower()
        if not stripped or stripped.startswith("*"):
            continue  # blank line or comment
        if stripped.split()[0] in BLOCKED_DIRECTIVES:
            raise SpiceError(f"Netlist line not allowed: '{line.strip()}'. Send only circuit elements.")
        for word in BLOCKED_WORDS:
            if re.search(rf"\b{word}\b", stripped):
                raise SpiceError(f"Netlist line not allowed (contains '{word}'): '{line.strip()}'")


def build_circuit_file(netlist):
    """Wrap the agent's circuit lines with a title, our DC analysis commands, and .end."""
    # Drop any title/.op/.print/.end lines the agent included, since we add our own.
    lines = [
        l for l in netlist.strip().splitlines()
        if not (l.strip() and l.strip().split()[0].lower() in WRAPPER_DIRECTIVES)
    ]
    return "\n".join(
        ["* circuit from agent"]   # SPICE always treats the first line as a title
        + lines
        + [
            ".control",
            "set filetype=ascii",      # write results as readable text, not binary
            "op",                      # DC operating point: every node voltage and source current
            "write out.raw all",       # save every result, with its name, to out.raw
            ".endc",
            ".end",
        ]
    ) + "\n"


def read_raw_file(path):
    """Read an ngspice ASCII raw file into {"v(a)": 6.667, "i(vs)": -0.00167, ...}.

    The file lists the result names under "Variables:" and their values, in the
    same order, under "Values:". For an operating point there is one value each.
    """
    names, values = [], []
    section = None
    for line in path.read_text().splitlines():
        if line.startswith("Variables:"):
            section = "names"
        elif line.startswith("Values:"):
            section = "values"
        elif section == "names" and line.strip():
            names.append(line.split()[1].lower())   # line looks like "\t1\tv(a)\tvoltage"
        elif section == "values" and line.strip():
            values.append(float(line.split()[-1]))  # first value line also starts with a point index
    results = dict(zip(names, values))
    results.pop("v(all)", None)  # duplicate ngspice adds when a circuit has a single node
    return results


def simulate(netlist):
    """Run a DC operating-point simulation.

    Returns a dict like {"v(1)": 10.0, "v(2)": 6.667, "i(v1)": -0.00333}.
    Voltages are in volts relative to node 0 (ground). "i(...)" values are the
    current in amps through each voltage source, measured flowing INTO its +
    terminal, so a source delivering power shows a negative current.
    """
    check_netlist(netlist)
    ngspice = find_ngspice()

    # Run inside an empty temporary folder so ngspice can't pick up stray
    # startup files (like .spiceinit) from the project folder.
    with tempfile.TemporaryDirectory() as tmp:
        cir = Path(tmp) / "circuit.cir"
        cir.write_text(build_circuit_file(netlist))
        try:
            proc = subprocess.run(
                [ngspice, "-b", str(cir)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            raise SpiceError(f"Simulation took longer than {TIMEOUT_SECONDS} s and was stopped.")

        # Any error or skipped line means the results can't be trusted. Pass
        # ngspice's own messages back so the agent can fix its netlist.
        output = proc.stdout + "\n" + proc.stderr
        problems = [l.strip() for l in output.splitlines() if any(s in l.lower() for s in FAILURE_SIGNS)]
        raw = Path(tmp) / "out.raw"
        if problems or not raw.exists():
            raise SpiceError("Simulation failed. " + (" | ".join(problems[:5]) or "ngspice produced no results."))
        results = read_raw_file(raw)

    if not results:
        raise SpiceError("Simulation failed. ngspice produced no results.")
    return results


def format_results(results):
    """Turn the results dict into readable text for the agent."""
    lines = []
    for name, value in sorted(results.items()):
        unit = "A" if name.startswith("i(") else "V"
        lines.append(f"{name} = {value:.6g} {unit}")
    return "\n".join(lines)
