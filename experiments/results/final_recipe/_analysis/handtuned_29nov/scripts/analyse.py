"""Analysis for the PR #31 second review. python analyse.py <scratch dir> <ho fresh json>"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

V = Path(sys.argv[1])
HO_FRESH = Path(sys.argv[2]) if len(sys.argv) > 2 else None
SIZES = ["small", "medium", "large"]
UNSAFE = ("shield", "battery_dead", "collision", "timeout")


def load(name):
    p = V / "out" / f"{name}.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {(r["spec"], r["battery"], r["i"]): r for r in rows}


def per_map(D, spec, sizes, maps, key):
    return np.array([[float(D[(spec, b, i)][key]) for b in sizes] for i in maps]).mean(axis=1)


def boot(x, n=20000, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    lo, hi = np.quantile(x[idx].mean(axis=1), [0.025, 0.975])
    return x.mean(), lo, hi


def stats(D, spec, sizes, maps):
    rows = [D[(spec, b, i)] for b in sizes for i in maps]
    n = len(rows)
    oc = Counter(r["outcome"] for r in rows)
    return dict(n=n, success=sum(r["success"] for r in rows) / n,
                ret=float(np.mean([r["return"] for r in rows])),
                unsafe=sum(oc[o] for o in UNSAFE) / n, home_no_obj=oc["home_no_object"] / n,
                shield_end=oc["shield"], shield_iv=sum(r["shield"] for r in rows),
                calls=float(np.mean([r["llm_calls"] for r in rows])),
                dock=sum(r["returned_to_dock"] for r in rows) / n, outcomes=dict(oc))


def fmt(s):
    return (f"n {s['n']} succ {s['success']:.3f} ret {s['ret']:.2f} unsafe {s['unsafe']:.3f} "
            f"homeNoObj {s['home_no_obj']:.3f} shieldEnd {s['shield_end']} shieldIV {s['shield_iv']} "
            f"calls {s['calls']:.2f} dock {s['dock']:.3f}")


print("=" * 20, "TRAIN maps (train1000)")
T = load("train1000")
init = {s: json.loads((V / f"data/initial/{s}.json").read_text(encoding="utf-8-sig")) for s in SIZES}
for b in SIZES:
    s = stats(T, "HTR_0.05_0.5", [b], range(20))
    ref = init[b]["results"][f"{b}/HandTunedRule"]["summary"]
    print(f"  check old HTR maps 0-19 {b}: mine ret {s['ret']:.3f} succ {s['success']:.3f} | initial archive ret {ref['mean_return']:.3f} succ {ref['success_rate']:.3f}")
tune = [json.loads(l) for l in (V / "data/tuning/episodes.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
mism = 0
for r in tune:
    if r["threshold"] == 1.0:
        continue
    spec = f"HTR_{r['margin']}_{r['threshold']}"
    m = T[(spec, r["battery"], r["episode"])]
    mism += not (m["return"] == r["episode_return"] and m["outcome"] == r["outcome"] and m["llm_calls"] == r["llm_calls"])
print("  check vs archived tuning episodes (threshold 0.75 and 0.5 rows, 300):", mism, "mismatches")

grid = ["HTR_0.05_0.5", "HTR_0.05_0.75", "HTR_0.15_0.5", "HTR_0.15_0.75", "HTR_0.25_0.5", "HTR_0.25_0.75", "HTR_0.15_1.01"]
for label, maps in [("maps 0-19", range(20)), ("maps 20-999", range(20, 1000)), ("maps 0-999", range(1000))]:
    print(f"  -- {label}: mean return over 3 sizes (equal weight), success, unsafe")
    for g in sorted(grid, key=lambda g: -per_map(T, g, SIZES, maps, "return").mean()):
        s = stats(T, g, SIZES, maps)
        print(f"     {g:14s} ret {per_map(T, g, SIZES, maps, 'return').mean():.3f}  {fmt(s)}")
    base = per_map(T, "HTR_0.15_0.75", SIZES, maps, "return")
    for g in ["HTR_0.15_1.01", "HTR_0.25_0.75", "HTR_0.15_0.5", "HTR_0.05_0.5"]:
        d = per_map(T, g, SIZES, maps, "return") - base
        m, lo, hi = boot(d)
        print(f"     paired return {g} minus HTR_0.15_0.75: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

print("=" * 20, "the PR's 50 TEST maps (test50)")
E = load("test50")
for g in ["NeverAsk", "HTR_0.05_0.5", "HTR_0.15_0.75", "HTR_0.15_1.01"]:
    print(f"  {g:14s} all sizes: {fmt(stats(E, g, SIZES, range(50)))}")
for g, key in [("HTR_0.15_1.01", "success"), ("HTR_0.05_0.5", "success"), ("HTR_0.05_0.5", "return"), ("HTR_0.15_1.01", "return")]:
    d = per_map(E, g, SIZES, range(50), key) - per_map(E, "HTR_0.15_0.75", SIZES, range(50), key)
    m, lo, hi = boot(d)
    print(f"  paired {key} {g} minus HTR_0.15_0.75: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

print("=" * 20, "VALID maps 0-99 (calibration table)")
A = load("valid100")
for g in ["HTR_0.05_0.5", "HTR_0.15_0.75"]:
    print("  ", g, {b: round(stats(A, g, [b], range(100))["success"], 3) for b in SIZES})

print("=" * 20, "TEST maps 0-299, small (300-map table)")
B = load("test300")
for g in ["HTR_0.05_0.5", "HTR_0.15_0.75"]:
    print("  ", g, fmt(stats(B, g, ["small"], range(300))))

F = load("fresh")
if F is not None:
    print("=" * 20, "FRESH test maps 1000-3999")
    if HO_FRESH is not None:
        ho = {(r["ckpt"], r["battery"]): r for r in json.load(open(HO_FRESH, encoding="utf-8"))}
        for spec, ck in [("NeverAsk", "NeverAsk"), ("HTR_0.05_0.5", "baseline:HandTunedRule")]:
            for b in SIZES:
                mine = [F[(spec, b, i)]["success"] for i in range(1000, 4000)]
                same = mine == ho[(ck, b)]["per_map_success"]
                rew = float(np.mean([F[(spec, b, i)]["return"] for i in range(1000, 4000)]))
                print(f"  check {spec:13s} {b:6s} per-map success identical to Ho's file: {same}; reward mine {rew:.3f} Ho {ho[(ck, b)]['reward']:.3f}")
    for b in SIZES:
        for g in ["NeverAsk", "HTR_0.05_0.5", "HTR_0.15_0.75", "HTR_0.15_1.01"]:
            print(f"  {b:6s} {g:14s} {fmt(stats(F, g, [b], range(1000, 4000)))}")
        d = per_map(F, "HTR_0.15_0.75", [b], range(1000, 4000), "success") - per_map(F, "HTR_0.05_0.5", [b], range(1000, 4000), "success")
        m, lo, hi = boot(d)
        print(f"  {b:6s} paired success new minus old: {100*m:+.1f} points [{100*lo:+.1f}, {100*hi:+.1f}]")
    dqn = {"small": 0.677, "medium": 0.873, "large": 0.998}
    for b in SIZES:
        old = stats(F, "HTR_0.05_0.5", [b], range(1000, 4000))["success"]
        new = stats(F, "HTR_0.15_0.75", [b], range(1000, 4000))["success"]
        print(f"  DQN gap vs HTR {b}: old {100*(dqn[b]-old):+.1f}  new {100*(dqn[b]-new):+.1f}")
