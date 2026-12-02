"""The development intervals of REPORT_NOTES section 4 again, with the crossed bootstrap (added 27 Nov; revised
28 Nov after an independent review).

Two analyses used intervals that are too narrow when every network plays the same maps:
- the policy surgery (surgery_500.json): surgery_stats.py pooled each setting's 3 networks x 500 episodes into one
  bootstrap. That leaves out the network-to-network variation and counts each map as 3 independent ones.
- batch 1 (batch1/eval_csel_dev500.json): compare.py resampled networks, then each network's maps separately (the
  nested method).
Both scripts were re-run on 27 Nov and give the published numbers: the surgery exactly (surgery_stats_rerun.txt),
and batch 1 within the bootstrap's random error (batch1/compare_rerun.txt, at most 0.3 points off), because
compare.py's draws depend on the order of the pairs.
Sweep 1 (re-runs in reviewers/stats/rerun_outputs.txt): the 500-map interval (-2.8 [-6.9, +1.1], surgery_asis.py)
already drew one shared set of maps per replicate, and it is re-checked below. The own-maps interval (+0.3
[-5.1, +5.7], paired_test100.py) covers 12 networks (10k base, energy, home4 and shield2), each on its seed's own
100 maps. It shares maps within each seed's set but keeps the 3 seeds fixed. Both include 0.

Wording rules, set before this script was first run (27 Nov):
- an effect is "detectable" when its crossed 95% interval excludes 0;
- robustness checks shown with it: the most cautious interval (mean +- t(networks - 1) x the random-effects
  standard error: t = 4.303 for 3 networks, 2.571 for 6; crossed_boot.anova_se explains its floor), each
  network's value and how many share the sign of the mean, and how many networks pass an exact McNemar test at
  p < 0.05;
- if the crossed interval excludes 0 and the cautious one does not, the notes say both.
"first" is the interval published before this recompute: surgery_stats.py's printout for the surgery, and the
26 Nov notes for batch 1. CHANGED marks a comparison whose first interval and crossed interval disagree on
excluding 0. Five surgery comparisons were printed by surgery_stats.py but never quoted in the notes. They are
marked "printed only", and their changes are listed apart.

Revised on 28 Nov, after the review:
- 100,000 bootstrap replicates instead of 4,000. One interval (without the energy cost, both edits minus NeverAsk)
  has its lower end exactly at 0, and with 4,000 replicates its verdict depended on the random draws. "touches 0"
  marks such a bound; by the rule above it counts as including 0.
- "first" is the published interval. The first version re-drew the first method instead.
- Added: the unedited networks' no-clue asks (counted by surgery_energy.py since 28 Nov), which habit costs more,
  the 0 m against 5 m bookkeeping, and batch 1 at equal training length (batch1/eval_dev500.json).

Rewards: the surgery saved the default reward, which has no energy cost. The 10k + energy cost networks were
trained with an energy cost of 1 per Wh, so their own reward is the default reward minus the energy used.
surgery_energy.py re-recorded the energy (surgery_energy_500.json) and reproduced surgery_500.json exactly.

python dev_crossed.py > dev_crossed.txt   (from this folder, tdgh env; needs about 1 GB of memory)
Success differences are in points (x 100); rewards in reward units per episode; energy in mWh per episode;
battery deaths in points of episodes.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "final_recipe" / "_analysis"))
from crossed_boot import Crossed, cautious  # noqa: E402

N_MAPS = 500
N_BOOT = 100_000
CB = Crossed(N_MAPS, n_boot=N_BOOT)
CHANGED, PRINTED_CHANGED, CAUTION = [], [], []
DETECTABLE, CAUTION_KIND = Counter(), Counter()
CONTEXT = ""


def mcnemar_row(d):
    """Exact McNemar p-value from one row of per-map differences (+1: only the first succeeded; -1: only the second)."""
    x, y = int((d == 1).sum()), int((d == -1).sum())
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def excl(lo, hi):
    return "excludes 0" if lo > 0 or hi < 0 else "includes 0"


def line(label, D, first=None, printed_only=False, scale=100.0, binary=True, kind="success"):
    """One comparison. D: networks x maps (one row for a single run). first: the published (lo, hi), or None."""
    D = np.atleast_2d(np.asarray(D, dtype=np.float64))
    p, lo, hi = CB.interval(D)
    _, clo, chi = cautious(D)
    per = D.mean(axis=1)
    S = len(per)
    out = (f"  {label:52s} {p * scale:+7.2f}  crossed [{lo * scale:+.2f}, {hi * scale:+.2f}] {excl(lo, hi)}"
           f"{' (touches 0)' if min(abs(lo), abs(hi)) < 1e-12 else ''}"
           f"  cautious [{clo * scale:+.2f}, {chi * scale:+.2f}] {excl(clo, chi)}")
    flag = ""
    if first is not None:
        flo, fhi = first
        out += f"  first ({'printed only' if printed_only else 'published'}) [{flo * scale:+.2f}, {fhi * scale:+.2f}]"
        if excl(flo, fhi) != excl(lo, hi):
            flag = "   <- CHANGED"
            (PRINTED_CHANGED if printed_only else CHANGED).append(f"{CONTEXT}: {label}")
    if excl(lo, hi) == "excludes 0":
        DETECTABLE[kind] += 1
        if excl(clo, chi) == "includes 0":
            CAUTION.append(f"{CONTEXT}: {label}")
            CAUTION_KIND[kind] += 1
    if S > 1:
        same = int((np.sign(per) == np.sign(p)).sum())
        out += f"  per network {', '.join(f'{x * scale:+.2f}' for x in per)} (same sign as the mean: {same}/{S})"
    if binary:
        sig = [mcnemar_row(d) < 0.05 for d in D]
        with_sign = sum(bool(s) and np.sign(x) == np.sign(p) for s, x in zip(sig, per))
        out += f"  McNemar p<0.05 in {sum(sig)}/{S} ({with_sign} with the sign of the mean)"
    print(out + flag)


# ------------------------------------------------------------------ the published first intervals
def published_surgery(path):
    """Parse surgery_stats.py's printout (re-run 27 Nov, identical to the 26 Nov output)."""
    out, group = {}, None
    num = r"([+-][\d.]+)"
    for s in open(path, encoding="utf-8"):
        if m := re.match(r"^(\S+): as_is success", s):
            group = m.group(1)
        elif m := re.match(rf"^\s+(\S+)\s+vs as_is: {num}\s+\[{num}, {num}\]", s):
            out[(group, m.group(1), "as_is")] = (float(m.group(3)), float(m.group(4)))
        elif m := re.match(rf"^\s+DQN (\S+)\s+vs (\S+)\s*: {num}\s+\[{num}, {num}\]", s):
            out[(group, m.group(1), m.group(2))] = (float(m.group(4)), float(m.group(5)))
        elif m := re.match(rf"^AskWhenClear vs NeverAsk: {num}\s+\[{num}, {num}\]", s):
            out[("rules", "AskWhenClear", "NeverAsk")] = (float(m.group(2)), float(m.group(3)))
    return out


FIRST = published_surgery(HERE / "surgery_stats_rerun.txt")
assert len(FIRST) == 2 * 7 + 2 * 4 + 1, sorted(FIRST)
# the surgery's comparisons with the rules that the notes quoted (26 Nov); the other surgery_stats.py lines with
# the rules were printed but never quoted
QUOTED = {("rules", "AskWhenClear", "NeverAsk"), ("10k_energy", "as_is", "NeverAsk"),
          ("10k_energy", "both", "NeverAsk"), ("10k_energy", "both", "AskWhenClear")}
BATCH1_FIRST = {  # as published in REPORT_NOTES on 26 Nov (compare.py, nested)
    "huber10 minus the old recipe (10k + energy)": (0.021, 0.104),
    "huber10 minus NeverAsk": (0.018, 0.068),
    "huber10 minus AskWhenClear": (-0.041, -0.002),
    "no energy cost minus with it (both huber10)": (-0.060, -0.026),
    "huber10_stable minus huber10": (-0.054, 0.014),
    "reward_x0.1 minus huber10": (-0.091, 0.028),
}


# ------------------------------------------------------------------ policy surgery data
def load_surgery(path):
    out = {}
    for r in json.load(open(path, encoding="utf-8")):
        name = r["policy"].replace("\\", "/")
        out[(name.split("/")[-2] if "/" in name else name, r["variant"])] = r["episodes"]
    return out


SURG = load_surgery(HERE / "surgery_500.json")
ENER = load_surgery(HERE / "surgery_energy_500.json")
assert all(len(v) == N_MAPS for v in SURG.values())
for key, eps in ENER.items():  # the re-run must match the first run episode for episode
    assert [(e["outcome"], e["reward"]) for e in eps] == [(e["outcome"], e["reward"]) for e in SURG[key]], key

GROUPS = {"10k + energy cost": [f"10k_energy_seed{s}" for s in range(3)],
          "10k, no energy cost": [f"10k_base_seed{s}" for s in range(3)]}
GROUP_KEY = {"10k + energy cost": "10k_energy", "10k, no energy cost": "10k_base"}
ALL6 = GROUPS["10k + energy cost"] + GROUPS["10k, no energy cost"]
EDITS = [("no_noclue_asks", "no asks at no-clue moments"), ("no_own_return", "shield decides when to go home"),
         ("both", "both"), ("rule_0m", "go home at the shield point (0 m)"),
         ("rule_2.5m", "go home with 2.5 m spare"), ("rule_5m", "go home with 5 m spare"),
         ("rule_10m", "go home with 10 m spare")]


def M(nets, variant, field="success"):
    """networks x maps array of one measure."""
    if field == "success":
        return np.array([[e["outcome"] == "success" for e in SURG[(n, variant)]] for n in nets], dtype=np.float64)
    if field == "dead":
        return np.array([[e["outcome"] == "battery_dead" for e in SURG[(n, variant)]] for n in nets],
                        dtype=np.float64)
    if field == "reward":
        return np.array([[e["reward"] for e in SURG[(n, variant)]] for n in nets], dtype=np.float64)
    if field in ("energy_wh", "noclue_asks"):
        return np.array([[e[field] for e in ENER[(n, variant)]] for n in nets], dtype=np.float64)
    raise KeyError(field)


def own(nets, variant):
    """The 10k + energy cost networks' own training reward: default reward minus 1 per Wh."""
    return M(nets, variant, "reward") - M(nets, variant, "energy_wh")


print(f"crossed bootstrap: {N_BOOT:,} replicates over networks and one shared set of {N_MAPS} maps per replicate")
print("\n=== Policy surgery, 500 dev maps (seed-0 test maps 0-499): success change vs the unedited network, points")
for CONTEXT, nets in GROUPS.items():
    print(f"\n{CONTEXT} (as is: {M(nets, 'as_is').mean():.3f}):")
    for v, label in EDITS:
        line(label, M(nets, v) - M(nets, "as_is"), first=FIRST[(GROUP_KEY[CONTEXT], v, "as_is")])
CONTEXT = "all 6 networks"
print("\nall 6 networks together (both settings treated as one population of 6 networks; never published before):")
for v, label in EDITS:
    line(label, M(ALL6, v) - M(ALL6, "as_is"))

print("\n=== Policy surgery: which habit costs more? (no asks at no-clue moments) minus (shield decides), points")
for CONTEXT, nets in list(GROUPS.items()) + [("all 6 networks", ALL6)]:
    print(f"{CONTEXT}:")
    line("no-clue edit minus shield-decides edit", M(nets, "no_noclue_asks") - M(nets, "no_own_return"))

NA = M(["NeverAsk"], "as_is")[0]
AW = M(["AskWhenClear"], "as_is")[0]
print(f"\n=== Policy surgery: against the rules on the same 500 maps, points (NeverAsk {NA.mean():.3f}, "
      f"AskWhenClear {AW.mean():.3f})")
CONTEXT = "rules"
line("AskWhenClear minus NeverAsk (single runs)", AW - NA, first=FIRST[("rules", "AskWhenClear", "NeverAsk")])
for CONTEXT, nets in GROUPS.items():
    print(f"\n{CONTEXT}:")
    for v in ("as_is", "both"):
        for rule, R in (("NeverAsk", NA), ("AskWhenClear", AW)):
            key = (GROUP_KEY[CONTEXT], v, rule)
            line(f"DQN {v} minus {rule}", M(nets, v) - R, first=FIRST[key], printed_only=key not in QUOTED)
CONTEXT = "sweep 1 check"
print("\nsweep 1 check, the 6 final.pt networks as they are (the statistics review's crossed bootstrap gave "
      "-2.83 [-6.87, +1.13] and -9.03 [-12.43, -5.97]):")
for rule, R in (("NeverAsk", NA), ("AskWhenClear", AW)):
    line(f"6 networks as is minus {rule}", M(ALL6, "as_is") - R)

print("\n=== Policy surgery: reward and energy per episode")
for CONTEXT, nets in GROUPS.items():
    variants = ["as_is"] + [v for v, _ in EDITS]
    energy_cost = CONTEXT == "10k + energy cost"
    print(f"\n{CONTEXT}, means over 3 networks x 500 maps:")
    print("  default reward: " + ", ".join(f"{v} {M(nets, v, 'reward').mean():.2f}" for v in variants))
    print("  energy (Wh):    " + ", ".join(f"{v} {M(nets, v, 'energy_wh').mean():.3f}" for v in variants))
    if energy_cost:
        print("  own reward (default minus 1 x Wh): " + ", ".join(f"{v} {own(nets, v).mean():.2f}" for v in variants))
    for v in ("no_noclue_asks", "no_own_return", "rule_0m", "both"):
        line(f"default reward, {v} minus as_is", M(nets, v, "reward") - M(nets, "as_is", "reward"),
             scale=1.0, binary=False, kind="reward")
        if energy_cost:
            line(f"own reward, {v} minus as_is", own(nets, v) - own(nets, "as_is"), scale=1.0, binary=False,
                 kind="reward")
        line(f"energy (mWh), {v} minus as_is", M(nets, v, "energy_wh") - M(nets, "as_is", "energy_wh"),
             scale=1000.0, binary=False, kind="energy")
    line("default reward, rule_0m minus rule_5m", M(nets, "rule_0m", "reward") - M(nets, "rule_5m", "reward"),
         scale=1.0, binary=False, kind="reward")
    if energy_cost:
        line("own reward, rule_0m minus rule_5m", own(nets, "rule_0m") - own(nets, "rule_5m"), scale=1.0,
             binary=False, kind="reward")

print("\n=== Policy surgery: the 0 m rule against the 5 m rule (success in points; battery deaths in points of "
      "episodes)")
for CONTEXT, nets in GROUPS.items():
    print(f"{CONTEXT}:")
    line("success, rule_0m minus rule_5m", M(nets, "rule_0m") - M(nets, "rule_5m"))
    line("battery deaths, rule_0m minus rule_5m", M(nets, "rule_0m", "dead") - M(nets, "rule_5m", "dead"),
         binary=False, kind="deaths")
    for v in ("rule_0m", "rule_5m"):
        ends = Counter(e["outcome"] for n in nets for e in SURG[(n, v)])
        print(f"    {v:8s} endings over {3 * N_MAPS} episodes: " + ", ".join(f"{k} {ends[k]}" for k in
              ("success", "home_no_object", "battery_dead", "shield")))

print("\n=== Policy surgery: no-clue asks per episode and the success gain from removing them")
print("  (unedited = the asks the unedited network makes at no-clue moments; blocked = the edits of no_noclue_asks,")
print("   which count a blocked ask again each time the network tries it at a later decision point)")
for n in ALL6:
    asked = M([n], "as_is", "noclue_asks").mean()
    blocked = np.mean([e["edits"] for e in SURG[(n, "no_noclue_asks")]])
    calls = np.mean([e["calls"] for e in SURG[(n, "as_is")]])
    with_ask = int((M([n], "as_is", "noclue_asks") > 0).sum())
    gain = (M([n], "no_noclue_asks") - M([n], "as_is")).mean()
    print(f"  {n:18s} unedited {asked:.3f} per episode (in {with_ask} of {N_MAPS} episodes); blocked {blocked:.2f}; "
          f"calls as is {calls:.2f}; success gain {gain * 100:+.1f}")

print("\n=== Policy surgery: battery deaths per network, of 500 (dead on the way home / stranded mid-leg)")
for g, nets in GROUPS.items():
    for v in ("as_is", "no_own_return", "rule_0m", "rule_2.5m", "rule_5m", "rule_10m"):
        cells = [f"{sum(e['outcome'] == 'battery_dead' for e in SURG[(n, v)])} "
                 f"({sum(e['cause'] == 'dead_going_home' for e in SURG[(n, v)])}/"
                 f"{sum(e['cause'] == 'stranded' for e in SURG[(n, v)])})" for n in nets]
        print(f"  {g:20s} {v:14s} {', '.join(cells)}")

print("\n=== Policy surgery: 'shield decides' against 'go home at the shield point', map by map (all 6 networks)")
same, endings = 0, Counter()
for n in ALL6:
    for a, b in zip(SURG[(n, "no_own_return")], SURG[(n, "rule_0m")], strict=True):
        same += (a["outcome"] == "success") == (b["outcome"] == "success")
        endings[(a["cause"], b["cause"])] += 1
print(f"  same success on {same} of {sum(endings.values())} network-maps; endings (shield decides -> 0 m rule):")
for (a, b), v in endings.most_common():
    print(f"    {a:16s} -> {b:16s} {v}")


# ------------------------------------------------------------------ batch 1
def load_arms(path):
    arms, rules, ckpt = defaultdict(dict), {}, {}
    for r in json.load(open(path, encoding="utf-8")):
        assert r["n_maps"] == N_MAPS and r.get("first_map", 0) == 0, r["label"]
        succ = np.asarray(r["per_map_success"], dtype=np.float64)
        if "@" in r["label"]:
            run, which = r["label"].split("@")
            name, seed = run.rsplit("_seed", 1)
            arms[f"{name}@{which}"][int(seed)] = succ
            ckpt[(f"{name}@{which}", int(seed))] = r["ckpt"].replace("\\", "/")
        else:
            rules[r["label"]] = succ
    return arms, rules, ckpt


ARMS, RULES, CKPT = load_arms(HERE / "batch1" / "eval_csel_dev500.json")
ARMS10, RULES10, CKPT10 = load_arms(HERE / "batch1" / "eval_dev500.json")
SEEDS = [0, 1, 2]
assert all(sorted(a) == SEEDS for a in ARMS.values())
assert np.array_equal(RULES["NeverAsk"], NA) and np.array_equal(RULES["AskWhenClear"], AW)  # same maps as the surgery
assert np.array_equal(RULES10["NeverAsk"], NA) and np.array_equal(RULES10["AskWhenClear"], AW)
same_ckpt = [(k, k10) for k, path in CKPT.items() for k10, path10 in CKPT10.items() if path == path10]
assert same_ckpt and all(np.array_equal(ARMS[k[0]][k[1]], ARMS10[k10[0]][k10[1]]) for k, k10 in same_ckpt)


def A(name, arms=ARMS):
    return np.array([arms[name][s] for s in SEEDS])


def episode(path):
    m = re.search(r"episode_(\d+)\.pt$", path)
    return int(m.group(1)) if m else path.rsplit("/", 1)[-1]


print("\n=== Batch 1, 500 dev maps, checkpoints chosen on the shared valid maps, seeds 0-2: success differences, points")
print(f"  (the same checkpoint scores the same on every map in both batch-1 files: {len(same_ckpt)} pairs checked)")
for name in sorted(ARMS):
    per = A(name).mean(axis=1)
    eps = [episode(CKPT[(name, s)]) for s in SEEDS]
    print(f"  {name:24s} {per.mean():.3f} +- {per.std(ddof=1):.3f}  (per seed {', '.join(f'{x:.3f}' for x in per)}; "
          f"chosen checkpoints {eps})")
CONTEXT = "batch 1"
line("huber10 minus the old recipe (10k + energy)", A("huber10@csel") - A("10k_energy@csel"),
     first=BATCH1_FIRST["huber10 minus the old recipe (10k + energy)"])
line("huber10 minus NeverAsk", A("huber10@csel") - RULES["NeverAsk"], first=BATCH1_FIRST["huber10 minus NeverAsk"])
line("huber10 minus AskWhenClear", A("huber10@csel") - RULES["AskWhenClear"],
     first=BATCH1_FIRST["huber10 minus AskWhenClear"])
line("no energy cost minus with it (both huber10)", A("huber10_no_energy@csel") - A("huber10@csel"),
     first=BATCH1_FIRST["no energy cost minus with it (both huber10)"])
line("huber10_stable minus huber10", A("huber10_stable@csel") - A("huber10@csel"),
     first=BATCH1_FIRST["huber10_stable minus huber10"])
line("reward_x0.1 minus huber10", A("reward_x0.1@csel") - A("huber10@csel"),
     first=BATCH1_FIRST["reward_x0.1 minus huber10"])

CONTEXT = "batch 1, equal length"
ASK10 = {r["label"]: r["ask_rate"].get("none") for r in json.load(open(HERE / "batch1" / "eval_dev500.json",
                                                                         encoding="utf-8")) if "@" in r["label"]}
ASKC = {r["label"]: r["ask_rate"].get("none") for r in json.load(open(HERE / "batch1" / "eval_csel_dev500.json",
                                                                        encoding="utf-8")) if "@" in r["label"]}
print("\n=== Batch 1 at equal training length (10,000 episodes): single checkpoints, no choosing (eval_dev500.json),")
print("    except the last line, where both 10k arms chose on the shared valid maps by the same rule")
for name, which in (("huber10", "10k"), ("huber10_stable", "10k"), ("huber10_no_energy", "final"),
                    ("reward_x0.1", "final"), ("10k_energy", "final"), ("10k_base", "final")):
    eps = [episode(CKPT10[(f"{name}@{which}", s)]) for s in SEEDS]
    asks = ", ".join(f"{ASK10[f'{name}_seed{s}@{which}']:.3f}" for s in SEEDS)
    print(f"  {name}@{which}: success per seed {', '.join(f'{x:.3f}' for x in A(f'{name}@{which}', ARMS10).mean(axis=1))}"
          f" (checkpoint {eps}); share of no-clue moments with an ask, per seed {asks}")
for name in ("huber10", "huber10_no_energy", "10k_energy"):
    print(f"  {name}@csel: share of no-clue moments with an ask, per seed "
          f"{', '.join(f'{ASKC[f'{name}_seed{s}@csel']:.3f}' for s in SEEDS)}")
print("  (final.pt of a 10,000-episode run is its episode-10,000 checkpoint: " + str(all(
    np.array_equal(ARMS10[f"{n}@final"][s], ARMS[f"{n}@csel"][s]) for n in ("huber10_no_energy", "reward_x0.1",
                                                                              "10k_energy") for s in SEEDS
    if episode(CKPT[(f"{n}@csel", s)]) == 10000)) + " on every pair where the chosen checkpoint is episode 10,000)")
line("huber10 at 10k minus the old recipe's final.pt", A("huber10@10k", ARMS10) - A("10k_energy@final", ARMS10))
line("no energy cost (final.pt) minus huber10 at 10k", A("huber10_no_energy@final", ARMS10) - A("huber10@10k", ARMS10))
line("reward_x0.1 (final.pt) minus the old recipe's final.pt",
     A("reward_x0.1@final", ARMS10) - A("10k_energy@final", ARMS10))
line("huber10_stable at 10k minus huber10 at 10k", A("huber10_stable@10k", ARMS10) - A("huber10@10k", ARMS10))
line("reward_x0.1 minus the old recipe, both chosen (csel)", A("reward_x0.1@csel") - A("10k_energy@csel"))
line("reward_x0.1 (final.pt) minus huber10 at 10k", A("reward_x0.1@final", ARMS10) - A("huber10@10k", ARMS10))

print("\n=== Rule R1's return-timing band, from the batch-1 huber10 probes (reviewers/rl_dyn/probe_huber10_seed*_final.json)")
print("  (R1, fixed before batch 1: H1 holds only partly if the share of RETURN decisions made with more than 0.15 Wh")
print("   spare is 0.35-0.6; branch_rows are the probe's RETURN decisions; seed 1 was not probed)")
for s in (0, 2):
    rows = json.load(open(HERE / "reviewers" / "rl_dyn" / f"probe_huber10_seed{s}_final.json", encoding="utf-8"))["branch_rows"]
    above = sum(r["spare"] > 0.15 for r in rows)
    print(f"  huber10 seed {s}: {above} of {len(rows)} returns above 0.15 Wh spare = {above / len(rows):.3f}")

print("\n=== Sweep 1 (eval_sweep_300.json, seed-0 test maps 0-299): episodes that end home without the object, of 300")
for r in json.load(open(HERE / "eval_sweep_300.json", encoding="utf-8")):
    print(f"  {r['run']:16s} {r['endings'].get('home_no_object', 0):3d} ({r['endings'].get('home_no_object', 0) / 3:.1f}%)"
          f"  success {r['success']:.3f}")

print("\n=== Summary")
print(f"  published comparisons whose verdict on 0 changes from the first interval to the crossed one: {len(CHANGED)}")
for c in CHANGED:
    print(f"    {c}")
print(f"  printed-only comparisons (surgery_stats.py, never quoted in the notes) that change: {len(PRINTED_CHANGED)}")
for c in PRINTED_CHANGED:
    print(f"    {c}")
print(f"  comparisons whose crossed interval excludes 0, by kind: {dict(DETECTABLE)}; of these, the most cautious "
      f"interval includes 0 for {dict(CAUTION_KIND)} ({len(CAUTION)} in all):")
for c in CAUTION:
    print(f"    {c}")
