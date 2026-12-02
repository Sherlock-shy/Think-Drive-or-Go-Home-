import json, sys
from pathlib import Path
import numpy as np
V = Path(sys.argv[1])
def load(n):
    rows = [json.loads(l) for l in (V / "out" / f"{n}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return {(r["spec"], r["battery"], r["i"]): r for r in rows}
def boot(x, n=20000, seed=1):
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(x), size=(n, len(x)))
    lo, hi = np.quantile(x[idx].mean(axis=1), [0.025, 0.975]); return x.mean(), lo, hi
F = load("fresh"); E = load("test50"); T = load("train1000")
for name, D, maps in [("fresh 1000-3999", F, range(1000, 4000)), ("PR test 0-49", E, range(50))]:
    for b in ["small", "medium", "large"]:
        for a, c in [("HTR_0.15_1.01", "NeverAsk"), ("HTR_0.15_0.75", "HTR_0.15_1.01")]:
            d = np.array([F_[ (a, b, i)]["success"] - F_[(c, b, i)]["success"] for i in maps for F_ in [D]], dtype=float)
            m, lo, hi = boot(d)
            print(f"{name:16s} {b:6s} success {a} minus {c}: {100*m:+.1f} points [{100*lo:+.1f}, {100*hi:+.1f}]")
for spec in ["HTR_0.15_0.75", "HTR_0.15_0.5", "HTR_0.05_0.5"]:
    calls = sum(r["llm_calls"] for k, r in T.items() if k[0] == spec)
    agree = sum((r["llm_agreements"] or 0) for k, r in T.items() if k[0] == spec)
    print(f"train 0-999 {spec}: LLM calls {calls}, answer equal to planner's pick {agree} ({agree/calls:.3f})")
