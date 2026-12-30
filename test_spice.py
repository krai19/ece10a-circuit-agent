"""
test_spice.py - checks spice.py against circuits with known answers (no Claude involved).

Usage:
    python test_spice.py
"""

from spice import SpiceError, format_results, simulate

TOLERANCE = 0.001  # answers must match within 0.1%


def close(actual, expected):
    return abs(actual - expected) <= TOLERANCE * abs(expected)


# Each test: name, netlist, and the values we expect (worked out by hand).
TESTS = [
    (
        "Voltage divider",
        # 10 V across 1k + 2k in series. v(2) = 10 * 2k/(1k + 2k) = 6.667 V.
        # Current = 10 V / 3k = 3.333 mA, reported negative (flows out of V1's + terminal).
        """
        V1 1 0 10
        R1 1 2 1k
        R2 2 0 2k
        """,
        {"v(2)": 6.6667, "i(v1)": -0.0033333},
    ),
    (
        "Current source into a resistor",
        # 1 mA pushed into node 1 through 2k to ground. v(1) = 1 mA * 2k = 2 V.
        """
        I1 0 1 1m
        R1 1 0 2k
        """,
        {"v(1)": 2.0},
    ),
    (
        "Dependent source (VCCS), Lecture 4 example",
        # Vs = 10 V, R1 = R2 = 2k, VCCS pushes g*va into node a with g = 0.25 mS.
        # KCL at a: (10 - va)/2k + 0.25m*va = va/2k  ->  va = 6.667 V.
        # SPICE: "G n+ n- nc+ nc- g" drives current from n+ to n- through the source,
        # so "G1 0 a a 0" pushes current OUT of the source into node a.
        """
        Vs in 0 10
        R1 in a 2k
        R2 a 0 2k
        G1 0 a a 0 0.25m
        """,
        {"v(a)": 6.6667},
    ),
    (
        "Diode regulator (exam Q3a), real diode model",
        # Is = 4.54 uA / (e^30 - 1) = 4.2485e-19 A. Problem uses V_TH = 25 mV; SPICE uses
        # 25.865 mV at 27 C, so N = 25 / 25.865 = 0.96656 makes them match.
        # With Rs = 45 ohm, each diode should drop 1 V, so v(o) = 3 V.
        """
        Vs a 0 7.5
        Rs a o 45
        D1 o d1 dx
        D2 d1 d2 dx
        D3 d2 0 dx
        .model dx D(IS=4.2485e-19 N=0.96656)
        """,
        {"v(o)": 3.0},
    ),
    (
        "Netlist with .op/.print/.end is accepted",
        # Standard SPICE lines the wrapper adds itself should be dropped, not rejected.
        """
        * divider with full SPICE boilerplate
        V1 1 0 10
        R1 1 2 1k
        R2 2 0 1k
        .op
        .print op v(2)
        .end
        """,
        {"v(2)": 5.0},
    ),
]

# Exam Q4a: nonlinear element I = 6.25 mA * (V - V_T)^2, modeled by its I-V equation
# with a B-source. Each element must give a DIFFERENT V_L; if they all gave 5 V, the
# simulation would be circular (the mistake a review of the agent's output found).
# Expected values from the Thevenin check: x^2 + x = 6 - V_T, V_L = V_T + x.
for letter, vt, vl in [("A", 1, 2.7913), ("B", 2, 3.5616), ("C", 3, 4.3028), ("D", 4, 5.0), ("E", 5, 5.6180)]:
    TESTS.append((
        f"Nonlinear element {letter} (exam Q4a, V_T = {vt} V)",
        f"""
        VS in 0 7.5
        RS in vl 200
        RL vl 0 800
        B1 vl 0 I = V(vl) > {vt} ? 6.25m*(V(vl)-{vt})^2 : 0
        """,
        {"v(vl)": vl},
    ))

# Netlists that must be rejected before ngspice ever runs.
BLOCKED = [
    ("Shell command in control block", ".control\nshell echo hacked\n.endc\nR1 1 0 1k"),
    ("File include", ".include C:/Windows/win.ini\nR1 1 0 1k"),
]


def main():
    passed = failed = 0

    for name, netlist, expected in TESTS:
        try:
            results = simulate(netlist)
            bad = {k: results.get(k) for k, v in expected.items() if k not in results or not close(results[k], v)}
        except SpiceError as e:
            bad, results = {"error": str(e)}, {}
        if bad:
            failed += 1
            print(f"FAIL  {name}\n      expected {expected}\n      got {bad}")
        else:
            passed += 1
            print(f"PASS  {name}")
            print("      " + format_results(results).replace("\n", "\n      "))

    for name, netlist in BLOCKED:
        try:
            simulate(netlist)
            failed += 1
            print(f"FAIL  {name}: netlist was NOT blocked")
        except SpiceError as e:
            passed += 1
            print(f"PASS  {name}: blocked ({e})")

    # A broken netlist should give a clear error, not a crash.
    try:
        simulate("R1 1 2")  # resistor with no value
        failed += 1
        print("FAIL  Broken netlist: no error raised")
    except SpiceError as e:
        # Must be ngspice complaining about the netlist, not ngspice being missing.
        if "not installed" in str(e):
            failed += 1
            print(f"FAIL  Broken netlist: ngspice never ran ({e})")
        else:
            passed += 1
            print(f"PASS  Broken netlist reports an error: {e}")

    print(f"\n{passed} passed, {failed} failed")


if __name__ == "__main__":
    main()
