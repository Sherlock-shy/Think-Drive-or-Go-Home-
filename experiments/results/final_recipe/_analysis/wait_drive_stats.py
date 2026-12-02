"""Results of the wait-or-drive test. The plan and decision rules are in REPORT_NOTES.md, section 4,
"Does waiting or driving while asking matter?", written before any results.

python experiments/results/final_recipe/_analysis/wait_drive_stats.py <wait_drive.jsonl>

Version 2 (27 Nov, after the independent review; the run itself is unchanged). Version 1, which produced the
first write-up, is kept as wait_drive_stats_v1.py, with its output in wait_drive_stats_v1.txt. Changes:
- intervals use the crossed bootstrap (crossed_boot.py), because every network plays the same maps; the planned
  nested intervals are printed next to them for every verdict, so any change is visible;
- hard checks, including invariants that must hold exactly if the surgery is right; nothing else is printed if
  one fails;
- one sign convention: wait minus drive, for the DQN and for the rule;
- the per-moment information test is also given adjusted for each network's own wait/drive mix (added after
  the results, suggested by the review); the planned version is kept;
- variant-minus-as-trained gaps are also given per converted ask (descriptive);
- where the success difference goes (endings), the value of asking for scale, and the most cautious interval
  (t with seeds - 1 degrees of freedom) for the headline gap.
Success gaps are printed in points (1 point = 0.01 success).
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_boot import Crossed, cautious, mcnemar_p, nested_binary  # noqa: E402

SIZES = ("small", "medium", "large")
VARIANTS = ("trained", "wait", "drive", "flip")
RULES = ("NeverAsk", "AskWhenClear-wait", "AskWhenClear-drive")
SEEDS = {"small": set(range(8)), "medium": set(range(5)), "large": set(range(5))}
MARGIN = 0.01  # 1 point of success: the pre-registered "practical difference"
UNSAFE = ("shield", "battery_dead")
ENDINGS = ("success", "home_no_object", "shield", "battery_dead", "timeout")

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
nets, rules = defaultdict(dict), {}
for r in rows:
    r["unsafe"] = [int(e in UNSAFE) for e in r["ending"]]
    if r["ckpt"] == "rule":
        rules[(r["battery"], r["variant"])] = r
    else:
        nets[(r["battery"], r["variant"])][int(r["key"].rsplit("_seed", 1)[1])] = r

# ------------------------------------------------------------------ hard checks
problems = []
if len(rows) != 81:
    problems.append(f"{len(rows)} jobs, expected 81")
if len({(r["first_map"], r["n_maps"]) for r in rows}) != 1:
    problems.append("the jobs were not all run on the same maps")
for size in SIZES:
    for v in VARIANTS:
        if set(nets[(size, v)]) != SEEDS[size]:
            problems.append(f"{size} {v}: seeds {sorted(nets[(size, v)])}, expected {sorted(SEEDS[size])}")
    for rule in RULES:
        if (size, rule) not in rules:
            problems.append(f"{size} {rule} missing")
if problems:
    print("CHECKS FAILED, no results printed:")
    for p in problems:
        print("  ", p)
    sys.exit(1)

N = rows[0]["n_maps"]


def any_call(r):
    return [int(a + b > 0) for a, b in zip(r["calls_wait"], r["calls_drive"])]


counts = defaultdict(int)
for size in SIZES:
    for s in sorted(SEEDS[size]):
        t, w, d, f = (nets[(size, v)][s] for v in VARIANTS)
        ct = any_call(t)
        for r, v in ((w, "wait"), (d, "drive"), (f, "flip")):
            if any_call(r) != ct:
                problems.append(f"{size} seed {s}: whether a map had any call differs between as trained and {v}")
        for i in range(N):
            if not ct[i]:
                counts["no_call"] += 1
                for r, v in ((w, "wait"), (d, "drive"), (f, "flip")):
                    if any(r[k][i] != t[k][i] for k in ("success", "ending", "time_s", "energy_wh", "wasted_m")):
                        problems.append(f"{size} seed {s} map {i}: no call, yet {v} differs from as trained")
            if t["calls_wait"][i] + t["calls_drive"][i] == 1 and f["calls_wait"][i] + f["calls_drive"][i] == 1:
                counts["one_call"] += 1
                if t["calls_wait"][i] == f["calls_wait"][i]:
                    problems.append(f"{size} seed {s} map {i}: as trained and flipped made the same kind of call")
        if sum(w["calls_drive"]) or sum(w["wasted_m"]):
            problems.append(f"{size} seed {s}: all-wait made drive calls or wasted distance")
        if sum(d["calls_wait"]) or not sum(d["wasted_m"]):
            problems.append(f"{size} seed {s}: all-drive made wait calls, or never wasted any distance")
    never, rw, rd = (rules[(size, x)] for x in RULES)
    if sum(never["calls_wait"]) + sum(never["calls_drive"]) or sum(never["wasted_m"]):
        problems.append(f"{size} NeverAsk made calls or wasted distance")
    if sum(rw["calls_drive"]) or sum(rw["wasted_m"]):
        problems.append(f"{size} AskWhenClear-wait made drive calls or wasted distance")
    if sum(rd["calls_wait"]) or not sum(rd["wasted_m"]):
        problems.append(f"{size} AskWhenClear-drive made wait calls, or never wasted any distance")
    if any_call(rw) != any_call(rd):
        problems.append(f"{size}: whether a map had any call differs between the rule's wait and drive versions")
print(f"{len(rows)} jobs; maps {rows[0]['first_map']}-{rows[0]['first_map'] + N - 1}, seed 0, test split")
if problems:
    print(f"CHECKS FAILED ({len(problems)}), no results printed. The first ones:")
    for p in problems[:20]:
        print("  ", p)
    sys.exit(1)
print("checks: all pass. Per network and map, whether any call happened is the same in all 4 ways; the "
      f"{counts['no_call']} network-maps with no call are identical in all 4 ways; on the {counts['one_call']} "
      "network-maps where as trained and flipped each made one call, the kinds are opposite; all-wait never drives "
      "or wastes distance, all-drive never waits; the rule's two versions call on the same maps.")

# ------------------------------------------------------------------ statistics
CB = Crossed(N)
RNG_NESTED = np.random.default_rng(1)


def col(r, key):
    return np.asarray(r[key], dtype=float)


def table(a_runs, b_runs, key, seeds):
    return np.array([col(a_runs[s], key) - col(b_runs[s], key) for s in seeds])


def verdict(p, lo, hi):
    if -MARGIN < lo and hi < MARGIN:
        return "no practical difference"
    if (lo > 0 or hi < 0) and abs(p) >= MARGIN:
        return "MATTERS"
    return "unclear"


def pts(p, lo, hi):
    return f"{p * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]"


def describe(name, runs):
    succ = [sum(r["success"]) / N for r in runs]
    cw = [sum(r["calls_wait"]) / N for r in runs]
    cd = [sum(r["calls_drive"]) / N for r in runs]
    aw = sum(sum(r["agreed_wait"]) for r in runs) / max(1, sum(sum(r["calls_wait"]) for r in runs))
    ad = sum(sum(r["agreed_drive"]) for r in runs) / max(1, sum(sum(r["calls_drive"]) for r in runs))
    sd = f"+-{st.stdev(succ):.3f}" if len(runs) > 1 else "      "
    print(f"  {name:20s} success {st.mean(succ):.3f} {sd}  unsafe {st.mean(sum(r['unsafe']) / N for r in runs):.3f}  "
          f"time {st.mean(st.mean(r['time_s']) for r in runs):6.1f} s  energy {st.mean(st.mean(r['energy_wh']) for r in runs):.3f} Wh  "
          f"SPL {st.mean(st.mean(r['spl']) for r in runs):.3f}  wasted {st.mean(st.mean(r['wasted_m']) for r in runs):.2f} m  "
          f"calls wait {st.mean(cw):.2f} drive {st.mean(cd):.2f}  LLM agrees: wait-calls {aw:.0%}, drive-calls {ad:.0%}")


summary = []
for size in SIZES:
    seeds = sorted(SEEDS[size])
    R = {v: nets[(size, v)] for v in VARIANTS}
    never, rw, rd = (rules[(size, x)] for x in RULES)
    print(f"\n=== {size} battery ({len(seeds)} networks)")
    for v in VARIANTS:
        describe(f"DQN {v}", [R[v][s] for s in seeds])
    for name, r in zip(RULES, (never, rw, rd)):
        describe(name, [r])
    share = [sum(R["trained"][s]["calls_wait"]) / max(1, sum(R["trained"][s]["calls_wait"]) + sum(R["trained"][s]["calls_drive"]))
             for s in seeds]
    print(f"  as trained, share of calls that wait: mean {st.mean(share):.0%}, networks {min(share):.0%}-{max(share):.0%}")

    print("  SUCCESS, crossed 95% intervals in points, with the pre-registered verdicts:")
    D = table(R["wait"], R["drive"], "success", seeds)
    p, lo, hi = CB.interval(D)
    _, nlo, nhi = nested_binary(D, RNG_NESTED)
    _, clo, chi = cautious(D)
    ps = [mcnemar_p(R["wait"][s]["success"], R["drive"][s]["success"]) for s in seeds]
    print(f"    HEADLINE all-wait minus all-drive   {pts(p, lo, hi)} -> {verdict(p, lo, hi)}")
    print(f"      planned nested interval [{nlo * 100:+.2f}, {nhi * 100:+.2f}] -> {verdict(p, nlo, nhi)}; most cautious "
          f"[{clo * 100:+.2f}, {chi * 100:+.2f}] -> {verdict(p, clo, chi)}; per network "
          f"{', '.join(f'{x * 100:+.2f}' for x in D.mean(axis=1))}; McNemar p<0.05 in {sum(q < 0.05 for q in ps)}/{len(ps)} (descriptive)")
    summary.append((size, "all-wait minus all-drive", p, lo, hi, nlo, nhi))
    print("      where it goes, all-wait minus all-drive, share of maps in points:")
    for e in ENDINGS[1:]:
        De = np.array([[float(x == e) for x in R["wait"][s]["ending"]] for s in seeds]) - \
             np.array([[float(x == e) for x in R["drive"][s]["ending"]] for s in seeds])
        print(f"        {e:15s} {pts(*CB.interval(De))}")
    for v, conv_key in (("wait", "calls_drive"), ("drive", "calls_wait"), ("flip", None)):
        D = table(R[v], R["trained"], "success", seeds)
        p, lo, hi = CB.interval(D)
        _, nlo, nhi = nested_binary(D, RNG_NESTED)
        extra = ""
        if conv_key:
            conv = [sum(R["trained"][s][conv_key]) / N for s in seeds]
            per_ask = [x / c for x, c in zip(D.mean(axis=1), conv) if c > 0]
            extra = (f"; per converted ask {st.mean(per_ask) * 100:+.2f} points (descriptive; {st.mean(conv):.2f} asks "
                     f"per episode change kind)")
        print(f"    {v} minus as trained{' ' * (16 - len(v))}{pts(p, lo, hi)} -> {verdict(p, lo, hi)}{extra}")
        summary.append((size, f"{v} minus as trained", p, lo, hi, nlo, nhi))
    D = table(R["trained"], R["flip"], "success", seeds)
    p, lo, hi = CB.interval(D)
    print(f"    information, as planned: as trained minus flipped {pts(p, lo, hi)} -> "
          f"{'as trained beats flipped (needed, not enough, for information)' if lo > 0 else 'as trained does not beat flipped: no information by the planned test'}")
    Dm = np.array([col(R["trained"][s], "success") - (w * col(R["wait"][s], "success") + (1 - w) * col(R["drive"][s], "success"))
                   for s, w in zip(seeds, share)])
    p, lo, hi = CB.interval(Dm)
    word = ("CARRIES information" if lo > 0 else "worse than a coin flip at its own mix" if hi < 0
            else "no detectable information")
    print(f"    information, mix-adjusted (added after the results): as trained minus (its wait share x all-wait + "
          f"the rest x all-drive) {pts(p, lo, hi)} -> {word}")
    Dr = np.array([col(rw, "success") - col(rd, "success")])
    p, lo, hi = CB.interval(Dr)
    _, nlo, nhi = nested_binary(Dr, RNG_NESTED)
    print(f"    rule AskWhenClear, wait minus drive {pts(p, lo, hi)} -> {verdict(p, lo, hi)}; McNemar p "
          f"{mcnemar_p(rw['success'], rd['success']):.3f}")
    summary.append((size, "rule: wait minus drive", p, lo, hi, nlo, nhi))
    print("  for scale, the value of asking (descriptive):")
    for label, D in (("rule wait minus NeverAsk", np.array([col(rw, "success") - col(never, "success")])),
                     ("rule drive minus NeverAsk", np.array([col(rd, "success") - col(never, "success")])),
                     ("DQN as trained minus NeverAsk", np.array([col(R["trained"][s], "success") - col(never, "success")
                                                                for s in seeds]))):
        print(f"    {label:30s} {pts(*CB.interval(D))}")
    print("  other measures, wait minus drive (crossed 95% intervals):")
    for key, unit, scale in (("unsafe", " points", 100), ("time_s", " s", 1), ("energy_wh", " mWh", 1000),
                             ("spl", " (x100)", 100), ("wasted_m", " m", 1)):
        for who, D in (("DQN", table(R["wait"], R["drive"], key, seeds)),
                       ("rule", np.array([col(rw, key) - col(rd, key)]))):
            p, lo, hi = CB.interval(D)
            print(f"    {who:4s} {key:10s} {p * scale:+.2f} [{lo * scale:+.2f}, {hi * scale:+.2f}]{unit}")
    for key, unit, scale in (("time_s", " s", 1), ("energy_wh", " mWh", 1000)):
        D = table(R["wait"], R["drive"], key, seeds)
        V = np.array([col(R["wait"][s], "success") * col(R["drive"][s], "success") for s in seeds])
        p, lo, hi = CB.interval(D, V)
        print(f"    DQN  {key:10s} {p * scale:+.2f} [{lo * scale:+.2f}, {hi * scale:+.2f}]{unit} on maps where both succeed")

print("\n=== VERDICTS on success (pre-registered rule; crossed intervals, the planned nested verdict in brackets)")
for size, label, p, lo, hi, nlo, nhi in summary:
    v, nv = verdict(p, lo, hi), verdict(p, nlo, nhi)
    print(f"  {size:6s} {label:26s} {pts(p, lo, hi)} -> {v}" + ("" if v == nv else f"   (nested: {nv})"))
