"""Results of the wait-or-drive test. The plan and decision rules are in REPORT_NOTES.md, section 4,
"Does waiting or driving while asking matter?", written before any results.

python experiments/results/final_recipe/_analysis/wait_drive_stats.py <wait_drive.jsonl>

Success gaps: two-level paired bootstrap (resample seeds, then maps), as in verdict_all.py. Each map's
difference is -1, 0 or +1, so resampling a seed's maps is one multinomial draw. Continuous measures (time,
energy, SPL, wasted metres): the same two levels, but a seed's resampled map mean is drawn from the normal
approximation (mean, sd / sqrt(n)), which is very close with 3,000 maps. The rule has one run per size, so
only maps are resampled. McNemar: exact, per seed.
"""
import json
import math
import statistics as st
import sys
from collections import defaultdict

import numpy as np

RNG = np.random.default_rng(0)
SIZES = ("small", "medium", "large")
VARIANTS = ("trained", "wait", "drive", "flip")
MARGIN = 0.01  # 1 point of success: the pre-registered "practical difference"
N_BOOT = 4000
UNSAFE = ("shield", "battery_dead")

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
nets, rules = defaultdict(dict), {}
for r in rows:
    n = r["n_maps"]
    assert all(len(r[k]) == n for k in ("success", "ending", "time_s", "energy_wh", "spl", "wasted_m",
                                         "calls_wait", "calls_drive", "agreed_wait", "agreed_drive")), r["key"]
    r["unsafe"] = [int(e in UNSAFE) for e in r["ending"]]
    if r["ckpt"] == "rule":
        rules[(r["battery"], r["variant"])] = r
    else:
        nets[(r["battery"], r["variant"])][int(r["key"].rsplit("_seed", 1)[1])] = r

# Checks: the surgery did what it says (no drive calls when all asks wait, and so on), and the maps match.
problems = []
for (size, v), seeds in nets.items():
    for s, r in seeds.items():
        if v == "wait" and sum(r["calls_drive"]):
            problems.append(f"{size} seed {s} all-wait made {sum(r['calls_drive'])} drive calls")
        if v == "drive" and sum(r["calls_wait"]):
            problems.append(f"{size} seed {s} all-drive made {sum(r['calls_wait'])} wait calls")
for (size, v), r in rules.items():
    if v == "NeverAsk" and sum(r["calls_wait"]) + sum(r["calls_drive"]):
        problems.append(f"{size} NeverAsk made calls")
    if v == "AskWhenClear-wait" and sum(r["calls_drive"]):
        problems.append(f"{size} AskWhenClear-wait made drive calls")
    if v == "AskWhenClear-drive" and sum(r["calls_wait"]):
        problems.append(f"{size} AskWhenClear-drive made wait calls")
if len({(r["first_map"], r["n_maps"]) for r in rows}) != 1:
    problems.append("the jobs were not all run on the same maps")
print(f"{len(rows)} jobs (expected 81); maps {rows[0]['first_map']}-{rows[0]['first_map'] + rows[0]['n_maps'] - 1}, "
      f"seed 0, test split; checks: {'all pass' if not problems else 'FAILED'}")
for p in problems:
    print("  CHECK FAILED:", p)


def boot_binary(per_seed):
    """Two-level bootstrap of the mean paired difference of 0/1 outcomes (values -1, 0, +1)."""
    d = [np.asarray(x) for x in per_seed]
    n = len(d[0])
    probs = np.array([[np.mean(x == -1), np.mean(x == 0), np.mean(x == 1)] for x in d])
    point = float(np.mean([x.mean() for x in d]))
    idx = RNG.integers(len(d), size=(N_BOOT, len(d))) if len(d) > 1 else np.zeros((N_BOOT, 1), dtype=int)
    counts = RNG.multinomial(n, probs[idx])
    bs = ((counts[..., 2] - counts[..., 0]) / n).mean(axis=1)
    return point, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def boot_cont(per_seed):
    """Two-level bootstrap of a mean paired difference of a continuous measure (normal draw at map level)."""
    d = [np.asarray(x, dtype=float) for x in per_seed]
    means = np.array([x.mean() for x in d])
    ses = np.array([x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0 for x in d])
    idx = RNG.integers(len(d), size=(N_BOOT, len(d))) if len(d) > 1 else np.zeros((N_BOOT, 1), dtype=int)
    bs = (means[idx] + ses[idx] * RNG.standard_normal(idx.shape)).mean(axis=1)
    return float(means.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def mcnemar_p(a, b):
    x = sum(1 for p, q in zip(a, b) if p and not q)
    y = sum(1 for p, q in zip(a, b) if q and not p)
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def verdict(p, lo, hi):
    if -MARGIN < lo and hi < MARGIN:
        return "no practical difference"
    if (lo > 0 or hi < 0) and abs(p) >= MARGIN:
        return "MATTERS"
    return "unclear"


def runs_of(size, v):
    return nets.get((size, v), {})


def gap(a_runs, b_runs, measure, both_succeed=False):
    """Paired a minus b, per seed (seeds both have); returns (point, lo, hi, per-seed McNemar p-values)."""
    seeds = sorted(set(a_runs) & set(b_runs))
    per, ps = [], []
    for s in seeds:
        a, b = a_runs[s], b_runs[s]
        if both_succeed:
            keep = [i for i in range(a["n_maps"]) if a["success"][i] and b["success"][i]]
            per.append([a[measure][i] - b[measure][i] for i in keep])
        else:
            per.append([x - y for x, y in zip(a[measure], b[measure])])
        if measure == "success":
            ps.append(mcnemar_p(a["success"], b["success"]))
    if not per:
        return None
    est = boot_binary(per) if measure in ("success", "unsafe") else boot_cont(per)
    return (*est, ps)


def describe(name, runs):
    runs = list(runs)
    if not runs:
        return
    n = runs[0]["n_maps"]
    succ = [sum(r["success"]) / n for r in runs]
    cw = [sum(r["calls_wait"]) / n for r in runs]
    cd = [sum(r["calls_drive"]) / n for r in runs]
    aw = sum(sum(r["agreed_wait"]) for r in runs) / max(1, sum(sum(r["calls_wait"]) for r in runs))
    ad = sum(sum(r["agreed_drive"]) for r in runs) / max(1, sum(sum(r["calls_drive"]) for r in runs))
    sd = f"+-{st.stdev(succ):.3f}" if len(runs) > 1 else "      "
    print(f"  {name:24s} success {st.mean(succ):.3f} {sd}  unsafe {st.mean(sum(r['unsafe']) / n for r in runs):.3f}  "
          f"time {st.mean(st.mean(r['time_s']) for r in runs):6.1f} s  energy {st.mean(st.mean(r['energy_wh']) for r in runs):.3f} Wh  "
          f"SPL {st.mean(st.mean(r['spl']) for r in runs):.3f}  wasted {st.mean(st.mean(r['wasted_m']) for r in runs):.2f} m  "
          f"calls wait {st.mean(cw):.2f} drive {st.mean(cd):.2f}  LLM agrees with planner: wait-calls {aw:.0%}, drive-calls {ad:.0%}")


def show(label, g, unit="", scale=1.0, rule=False):
    if g is None:
        print(f"    {label:34s} (missing runs)")
        return None
    p, lo, hi, ps = g
    tail = ""
    if ps:
        sig = sum(q < 0.05 for q in ps)
        tail = f"  McNemar p<0.05 in {sig}/{len(ps)} seeds"
    v = f"  -> {verdict(p, lo, hi)}" if rule else ""
    print(f"    {label:34s} {p * scale:+.3f} [{lo * scale:+.3f}, {hi * scale:+.3f}]{unit}{tail}{v}")
    return p, lo, hi


verdicts = {}
for size in SIZES:
    print(f"\n=== {size} battery")
    for v in VARIANTS:
        describe(f"DQN {v}", runs_of(size, v).values())
    for rule in ("NeverAsk", "AskWhenClear-wait", "AskWhenClear-drive"):
        if (size, rule) in rules:
            describe(rule, [rules[(size, rule)]])
    if runs_of(size, "trained"):
        share = [sum(r["calls_wait"]) / max(1, sum(r["calls_wait"]) + sum(r["calls_drive"]))
                 for r in runs_of(size, "trained").values()]
        print(f"  as trained, share of calls that wait: mean {st.mean(share):.0%}, seeds {min(share):.0%}-{max(share):.0%}")

    print("  SUCCESS gaps (pre-registered decision rule):")
    for a, b, label in (("wait", "drive", "all-wait minus all-drive"), ("wait", "trained", "all-wait minus as trained"),
                        ("drive", "trained", "all-drive minus as trained"), ("flip", "trained", "flipped minus as trained")):
        r = show(label, gap(runs_of(size, a), runs_of(size, b), "success"), rule=True)
        if r:
            verdicts[(size, label)] = r
    g = gap(runs_of(size, "trained"), runs_of(size, "flip"), "success")
    if g:
        p, lo, hi, _ = g
        print(f"    as trained minus flipped: {p:+.3f} [{lo:+.3f}, {hi:+.3f}] -> the per-moment choice "
              f"{'CARRIES information' if lo > 0 else 'carries no detectable information'}")
    if (size, "AskWhenClear-wait") in rules and (size, "AskWhenClear-drive") in rules:
        rw, rd = {0: rules[(size, "AskWhenClear-wait")]}, {0: rules[(size, "AskWhenClear-drive")]}
        r = show("rule: drive minus wait", gap(rd, rw, "success"), rule=True)
        if r:
            verdicts[(size, "rule: drive minus wait")] = r

    print("  other measures, all-wait minus all-drive (DQN) and drive minus wait (rule):")
    for m, unit, scale in (("unsafe", " (share of maps)", 1.0), ("time_s", " s", 1.0), ("energy_wh", " Wh", 1.0),
                           ("spl", "", 1.0), ("wasted_m", " m", 1.0)):
        show(f"DQN {m}", gap(runs_of(size, "wait"), runs_of(size, "drive"), m), unit, scale)
        if (size, "AskWhenClear-wait") in rules:
            show(f"rule {m}", gap({0: rules[(size, "AskWhenClear-drive")]}, {0: rules[(size, "AskWhenClear-wait")]}, m),
                 unit, scale)
    for m, unit in (("time_s", " s"), ("energy_wh", " Wh")):
        show(f"DQN {m}, maps where both succeed", gap(runs_of(size, "wait"), runs_of(size, "drive"), m, True), unit)

    # Not part of the plan: the main result again on maps never used before (descriptive only).
    if runs_of(size, "trained") and (size, "NeverAsk") in rules:
        never = rules[(size, "NeverAsk")]
        g = gap(runs_of(size, "trained"), {s: never for s in runs_of(size, "trained")}, "success")
        print(f"  side note, not planned: DQN as trained minus NeverAsk on these new maps {g[0]:+.3f} "
              f"[{g[1]:+.3f}, {g[2]:+.3f}]")

print("\n=== VERDICTS (success; 'no practical difference' = whole 95% interval inside +-1 point)")
for (size, label), (p, lo, hi) in verdicts.items():
    print(f"  {size:6s} {label:34s} {p:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {verdict(p, lo, hi)}")
