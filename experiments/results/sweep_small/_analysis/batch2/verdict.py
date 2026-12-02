"""Final small-battery verdicts from the one-time fresh-map scoring (pre-registered in REPORT_NOTES.md).

python verdict.py <eval_fresh.json>
Labels: huber10_seed<k>@sel / @final / @best, NeverAsk, AskWhenClear, AskWhenClear+home0m,
AskWhenClear+ideal, 10k_energy_seed<k>@final.
Prints per-policy success (Wilson 95% CI on the pooled episodes, and mean +- SD over seeds), safety
and efficiency numbers, paired DQN-minus-rule gaps with a two-level bootstrap (seeds x maps), a
per-seed exact McNemar test, and the verdicts by the rules fixed before scoring.
"""
import json
import math
import random
import statistics as st
import sys
from collections import defaultdict

rows = json.load(open(sys.argv[1], encoding="utf-8"))
by = {r["label"]: r for r in rows}
rng = random.Random(0)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def arm(prefix, which):
    return {int(l.split("_seed")[1].split("@")[0]): r for l, r in by.items()
            if l.startswith(prefix + "_seed") and l.endswith("@" + which)}


def unsafe(r):
    e = r["endings"]
    return (e.get("shield", 0) + e.get("battery_dead", 0)) / r["n_maps"]


def summary(name, runs):
    runs = list(runs)
    k = sum(sum(r["per_map_success"]) for r in runs)
    n = sum(r["n_maps"] for r in runs)
    lo, hi = wilson(k, n)
    vals = [r["success"] for r in runs]
    sd = f" +- {st.stdev(vals):.3f} over {len(vals)} seeds" if len(vals) > 1 else ""
    home = st.mean(r["endings"].get("home_no_object", 0) / r["n_maps"] for r in runs)
    print(f"{name:32s} success {k / n:.3f} [{lo:.3f}, {hi:.3f}]{sd:24s} unsafe {st.mean(unsafe(r) for r in runs):.3f}"
          f"  home-empty {home:.3f}  SPL {st.mean(r['spl'] for r in runs):.3f}  Wh {st.mean(r['energy_wh'] for r in runs):.3f}"
          f"  calls {st.mean(r['calls'] for r in runs):.2f}  reward {st.mean(r['reward'] for r in runs):.2f}")


def two_level(dqn_runs, rule, n_boot=4000):
    per_seed = [[a - b for a, b in zip(r["per_map_success"], rule["per_map_success"])] for r in dqn_runs]
    point = st.mean(sum(d) / len(d) for d in per_seed)
    boots = []
    for _ in range(n_boot):
        means = []
        for d in (per_seed[rng.randrange(len(per_seed))] for _ in per_seed):
            n = len(d)
            means.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
        boots.append(st.mean(means))
    boots.sort()
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def mcnemar(a, b):
    """Exact two-sided McNemar p for paired 0/1 lists a, b."""
    x = sum(1 for p, q in zip(a, b) if p and not q)
    y = sum(1 for p, q in zip(a, b) if q and not p)
    n = x + y
    if n == 0:
        return 1.0, x, y
    tail = sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n
    return min(1.0, 2 * tail), x, y


rules = {name: by[name] for name in ("NeverAsk", "AskWhenClear", "AskWhenClear+home0m", "AskWhenClear+ideal") if name in by}
rules.update({l: r for l, r in by.items() if l.startswith("baseline:")})
print(f"fresh maps: {rows[0]['n_maps']} (test split, seed 0, from map {rows[0]['first_map']})\n")
for which in ("sel", "final", "best"):
    summary(f"DQN huber10 @{which}", arm("huber10", which).values())
summary("DQN huber10 @sel, seeds 3-7", [r for s, r in arm("huber10", "sel").items() if s >= 3])
summary("old 10k + energy @final", arm("10k_energy", "final").values())
for name, r in rules.items():
    summary(name, [r])

print("\nper seed, selected checkpoint:")
for s, r in sorted(arm("huber10", "sel").items()):
    print(f"  seed {s}: success {r['success']:.3f}  unsafe {unsafe(r):.3f}  calls {r['calls']:.2f}  no-clue ask "
          f"{(r['ask_rate']['none'] or 0):.3f}  RETURN with spare > 0.15 Wh: {r['return_above_margin_share']}"
          f"  ({r['ckpt'].split('huber10_')[1]})")

print("\npaired gaps (two-level bootstrap over seeds and maps) and per-seed exact McNemar:")
verdict = {}
for which in ("sel", "final", "best"):
    runs = [r for _, r in sorted(arm("huber10", which).items())]
    for name, rule in rules.items():
        point, lo, hi = two_level(runs, rule)
        ps = [mcnemar(r["per_map_success"], rule["per_map_success"]) for r in runs]
        sig = sum(1 for p, x, y in ps if p < 0.05)
        print(f"  DQN@{which:5s} - {name:22s}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]   McNemar p<0.05 in {sig}/{len(ps)} seeds")
        if which == "sel":
            verdict[name] = (point, lo, hi)
sel_runs = list(arm("huber10", "sel").values())
max_unsafe = max(unsafe(r) for r in sel_runs)
print("\nVERDICTS (rules fixed before scoring):")
p, lo, hi = verdict["NeverAsk"]
print(f"  Beats NeverAsk: {'YES' if lo > 0 and max_unsafe <= 0.05 else 'NO'}  (gap {p:+.3f}, lower bound {lo:+.3f}; "
      f"max unsafe endings over seeds {max_unsafe:.3f}, limit 0.05)")
p, lo, hi = verdict["AskWhenClear"]
print(f"  Matches AskWhenClear: {'YES' if lo <= 0 <= hi else 'NO'}  (gap {p:+.3f} [{lo:+.3f}, {hi:+.3f}])")
p, lo, hi = verdict["AskWhenClear+home0m"]
print(f"  Beats the safe rule (AskWhenClear + go home at the shield point): {'YES' if lo > 0 else 'NO'}  "
      f"(gap {p:+.3f} [{lo:+.3f}, {hi:+.3f}])")
