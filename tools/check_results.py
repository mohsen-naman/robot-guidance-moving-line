"""Compare the key numbers of steps/*/results/ with tools/expected_results.txt (run after make_results.py).

Each line of the expected file is `<step>/<file> | <line as printed>`, in one of two sections:
  [check]   the results file must contain a line with the same text in which every number agrees
            within tolerance: integers exactly, decimals to 2 units of the last printed digit,
            scientific notation (round-off noise) up to 10x the expected value. `*` = ignore this number.
  [report]  machine-dependent (wall clock): the line starting with this text is printed, never compared.
Prints PASS / FAIL per step; exit code 1 if any check fails.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"\*|[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def skeleton(line: str) -> str:
    return " ".join(NUM.sub("#", line).split())


def agrees(exp: str, got: str) -> bool:
    if exp == "*":
        return True
    e, g = float(exp), float(got)
    if "e" in exp:
        return abs(g) <= max(10 * abs(e), 1e-12)
    decimals = len(exp.split(".")[1]) if "." in exp else 0
    return abs(g - e) <= (2 * 10.0 ** -decimals if decimals else 0)


def matches(exp: str, got: str) -> bool:
    if skeleton(exp) != skeleton(got):
        return False
    return all(agrees(a, b) for a, b in zip(NUM.findall(exp), NUM.findall(got)))


def main() -> int:
    section, results, cache = None, defaultdict(list), {}
    for raw in (ROOT / "tools" / "expected_results.txt").read_text().splitlines():
        if not raw.strip() or raw.startswith("#"):
            continue
        if raw.strip() in ("[check]", "[report]"):
            section = raw.strip()[1:-1]
            continue
        path, expected = (s.strip() for s in raw.split("|", 1))
        step = path.split("/")[0]
        f = ROOT / "steps" / step / "results" / path.split("/", 1)[1]
        if f not in cache:
            cache[f] = f.read_text().splitlines() if f.exists() else []
        if section == "report":
            hits = [ln.strip() for ln in cache[f] if ln.strip().startswith(expected)]
            results[step].append(("info", hits[0] if hits else f"(no line starting with: {expected})"))
            continue
        same = [ln for ln in cache[f] if skeleton(ln) == skeleton(expected)]
        if any(matches(expected, ln) for ln in same):
            results[step].append(("ok", expected))
        else:
            results[step].append(("FAIL", f"expected: {expected}\n           got: "
                                          + (same[0].strip() if same else f"no such line in {path}")))
    failed = 0
    for step, rows in sorted(results.items()):
        bad = [r for r in rows if r[0] == "FAIL"]
        n_ok = sum(r[0] == "ok" for r in rows)
        failed += bool(bad)
        print(f"{'FAIL' if bad else 'PASS'}  {step}: {n_ok}/{n_ok + len(bad)} checked numbers agree")
        for kind, text in rows:
            if kind != "ok":
                print(f"    {kind:4} {text[:200]}")
    print("ALL PASS" if not failed else f"{failed} step(s) FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
