"""Results of the measured-LLM runs on the medium and large battery, seed-0 test maps 7000-9999 (4 Dec, written by Claude).

Plan: REPORT_NOTES.md, section 4, "The measured LLM numbers on the medium and large battery". The same statistics and
verdict rules as for the small battery (real_llm_small/_analysis/verdict_real.py).
    python table_ml.py <eval_test3000.json> > table_ml.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "final_recipe" / "_analysis"))
from crossed_boot import Crossed, cautious  # noqa: E402

rows = {r["label"]: r for r in json.load(open(sys.argv[1], encoding="utf-8"))}
REAL = json.load(open(HERE / "sim_overrides.json", encoding="utf-8"))
SEEDS, N = range(5), 3000
RULES = ("NeverAsk", "NeverAsk+home", "AskWhenClear", "AskWhenClear+home", "AskWhenClear+ideal", "AlwaysAskWait",
         "PeriodicAsk3", "ConfidenceThreshold0.5", "HandTunedRule", "AlwaysAskDrive")
for lab, r in rows.items():
    assert (r["split"], r["first_map"], r["n_maps"], r["world"]) == ("test", 7000, N, REAL), lab
    assert r["battery"] == lab.split("|")[0] and not r["transfer"], lab
CB = Crossed(N)


def arr(labels):
    return np.array([rows[x]["per_map_success"] for x in labels], dtype=np.float64)


def unsafe(lab):
    return (rows[lab]["endings"].get("shield", 0) + rows[lab]["endings"].get("battery_dead", 0)) / N


out = {}
for b in ("medium", "large"):
    nets = [f"{b}|real_seed{s}@sel" for s in SEEDS]
    print(f"\n== {b} battery, measured LLM numbers, test maps 7000-9999")
    print(f"{'policy':26s} success [95%]           unsafe  home-empty  calls   Wh")
    for name, labs in [("DQN, 5 networks", nets)] + [(r, [f"{b}|{r}"]) for r in RULES]:
        p, lo, hi = CB.interval(arr(labs))
        k = {f: float(np.mean([rows[x][f] for x in labs])) for f in ("calls", "energy_wh")}
        he = np.mean([rows[x]["endings"].get("home_no_object", 0) for x in labs]) / N
        u = np.mean([unsafe(x) for x in labs])
        out[f"{b}|{name}"] = {"success": p, "lo": lo, "hi": hi, "unsafe": float(u), "home_empty": float(he), **k}
        print(f"{name:26s} {p:.3f} [{lo:.3f}, {hi:.3f}]   {u:.3f}   {he:.3f}      {k['calls']:5.2f}   {k['energy_wh']:.3f}")
    print("per network:", " ".join(f"{np.mean(a):.3f}" for a in arr(nets)), " worst unsafe", f"{max(map(unsafe, nets)):.3f}")
    for other in ("NeverAsk", "AskWhenClear", "AskWhenClear+home", "AlwaysAskWait"):
        D = arr(nets) - np.repeat(arr([f"{b}|{other}"]), len(nets), axis=0)
        p, lo, hi = CB.interval(D)
        _, clo, chi = cautious(D)
        out[f"{b}|DQN - {other}"] = {"point": p, "lo": lo, "hi": hi, "cautious": [clo, chi]}
        print(f"DQN minus {other:18s} {100*p:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] points "
              f"(most cautious [{100*clo:+.1f}, {100*chi:+.1f}])")
    D = arr([f"{b}|AskWhenClear"]) - arr([f"{b}|NeverAsk"])
    p, lo, hi = CB.interval(D)
    out[f"{b}|AskWhenClear - NeverAsk"] = {"point": p, "lo": lo, "hi": hi}
    print(f"AskWhenClear minus NeverAsk   {100*p:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] points")
(HERE / "table_ml.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
