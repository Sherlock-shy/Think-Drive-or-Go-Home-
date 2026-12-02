"""Results of the measured-LLM small-battery runs, from the one-time scoring on seed-0 test maps 7000-9999.

Plan and rules: REPORT_NOTES.md, section 4, "The measured LLM numbers on the small battery" (written before any run),
with its pre-scoring amendment (30 Nov, after the review and before any fresh-map result).
python verdict_real.py <eval_fresh3000.json> <selection.json>
Labels (select_real.py): "<world>|<group>_seed<k>@<sel|final>" and "<world>|<rule>"; world and group are "real"
(the measured LLM) or "ph" (the placeholder LLM, the default world). Two extra rule rows: "acc|AskWhenClear" (only
the accuracy measured) and "cost|AskWhenClear" (only the four cost and latency settings measured).
Intervals: the crossed bootstrap (final_recipe/_analysis/crossed_boot.py: seeds and one shared set of maps drawn
together, 4,000 replicates, the same draws for every comparison), 95%. Check: the most cautious interval (t with
seeds - 1 degrees of freedom). McNemar: exact, per seed, description only. Ask rates: each network's asks over its
moments of that clue type, averaged over networks; the bootstrap resamples asks and moments together.
"""
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "final_recipe" / "_analysis"))
from crossed_boot import Crossed, cautious, mcnemar_p  # noqa: E402

rows = {r["label"]: r for r in json.load(open(sys.argv[1], encoding="utf-8"))}
sel = json.load(open(sys.argv[2], encoding="utf-8"))
REAL = json.load(open(HERE / "sim_overrides.json", encoding="utf-8"))
WORLDS = {"real": REAL, "ph": {}, "acc": {"acc_clear": REAL["acc_clear"]},
          "cost": {k: v for k, v in REAL.items() if k != "acc_clear"}}
SEEDS = list(range(8))
N, FIRST = 3000, 7000
RULES = ("NeverAsk", "AskWhenClear", "AskWhenClear+home", "AskWhenClear+ideal", "AlwaysAskWait", "PeriodicAsk3",
         "ConfidenceThreshold0.5", "HandTunedRule", "AlwaysAskDrive")
UNSAFE = ("shield", "battery_dead")
KINDS = ("clear", "weak", "none")
PER_MAP = ("per_map_success", "per_map_calls", "per_map_energy_wh", "per_map_time_s", "per_map_outcome", "per_map_spl")
out = {"checks": [], "table": {}, "verdicts": {}, "described": {}}

# ------------------------------------------------------------------ hard checks (any failure stops the script)
expected = ({f"real|real_seed{s}@{w}" for s in SEEDS for w in ("sel", "final")} | {f"real|ph_seed{s}@sel" for s in SEEDS}
            | {f"ph|ph_seed{s}@sel" for s in SEEDS} | {f"real|{r}" for r in RULES}
            | {f"ph|{r}" for r in RULES if r != "AskWhenClear+ideal"} | {"acc|AskWhenClear", "cost|AskWhenClear"})
assert set(rows) == expected, (sorted(set(rows) - expected), sorted(expected - set(rows)))
for lab, r in rows.items():
    world = lab.split("|")[0]
    assert r["split"] == "test" and r["first_map"] == FIRST and r["n_maps"] == N and r["battery"] == "small", lab
    assert r["world"] == WORLDS[world], lab
    for k in PER_MAP:
        assert len(r[k]) == N, (lab, k)
    for k in KINDS:
        pm = r["per_map_ask_counts"][k]
        assert len(pm) == N and [sum(m[0] for m in pm), sum(m[1] for m in pm)] == r["ask_counts"][k], (lab, k)
    if "_seed" in lab:
        group_name = lab.split("|")[1].split("_seed")[0]
        transfer = world == "real" and group_name == "ph"
        assert r["transfer"] == transfer, lab
        assert r["world_diff"] == (sorted(REAL) if transfer else []), (lab, r["world_diff"])
for s in SEEDS:
    assert rows[f"real|real_seed{s}@sel"]["ckpt"] == sel["runs"][f"small_real_seed{s}"]["ckpt"], s
    assert rows[f"real|ph_seed{s}@sel"]["ckpt"] == rows[f"ph|ph_seed{s}@sel"]["ckpt"], s
out["checks"].append("labels, maps 7000-9999, worlds, transfer flags, world differences and per-map fields as planned")
for k in PER_MAP:
    assert rows["real|NeverAsk"][k] == rows["ph|NeverAsk"][k], k
assert sum(rows["real|NeverAsk"]["per_map_calls"]) == 0
out["checks"].append("NeverAsk never asks and is identical, map by map, in both worlds")
for k in PER_MAP:
    assert rows["real|AlwaysAskWait"][k] == rows["real|AlwaysAskDrive"][k], k
out["checks"].append("AlwaysAskDrive equals AlwaysAskWait, map by map, in the measured world")


def arr(labels, key="per_map_success"):
    return np.array([rows[lab][key] for lab in labels], dtype=np.float64)


def outcome_arr(labels, names):
    return np.array([[o in names for o in rows[lab]["per_map_outcome"]] for lab in labels], dtype=np.float64)


def group(world, grp, which="sel"):
    return [f"{world}|{grp}_seed{s}@{which}" for s in SEEDS]


CB = Crossed(N)  # one set of draws for every comparison below (common random numbers)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def gap(a, b, key="per_map_success", names=None):
    """a minus b, paired by map (and by seed number when both are groups of networks)."""
    A = outcome_arr(a, names) if names else arr(a, key)
    B = outcome_arr(b, names) if names else arr(b, key)
    if A.shape[0] != B.shape[0]:
        assert B.shape[0] == 1, (a, b)
        B = np.repeat(B, A.shape[0], axis=0)
    D = A - B
    p, lo, hi = CB.interval(D)
    _, clo, chi = cautious(D)
    return {"point": p, "lo": lo, "hi": hi, "cautious_lo": clo, "cautious_hi": chi, "n_seeds": int(D.shape[0])}


def ask_rate(labels, kind):
    """Mean over networks of asks / moments of one clue type, with its bootstrap replicates (same draws as CB)."""
    X = np.array([[m[1] for m in rows[lab]["per_map_ask_counts"][kind]] for lab in labels], dtype=np.float64)
    M = np.array([[m[0] for m in rows[lab]["per_map_ask_counts"][kind]] for lab in labels], dtype=np.float64)
    assert (M.sum(axis=1) > 0).all(), (labels, kind)
    per_seed = X.sum(axis=1) / M.sum(axis=1)
    rep = (X @ CB.wm) / np.maximum(M @ CB.wm, 1e-12)  # seeds x replicates
    S = X.shape[0]
    rep = rep[0] if S == 1 else (CB._seed_weights(S) * rep.T).sum(axis=1) / S
    return float(per_seed.mean()), rep, per_seed


def ask_gap(a, b, kind):
    pa, ra, sa = ask_rate(a, kind)
    pb, rb, sb = ask_rate(b, kind)
    assert len(sa) == len(sb), (a, b)  # two groups of 8 networks, paired by seed number
    lo, hi = np.quantile(ra - rb, [0.025, 0.975])
    return {"point": pa - pb, "lo": float(lo), "hi": float(hi), "a": pa, "b": pb,
            "a_range": [float(sa.min()), float(sa.max())], "b_range": [float(sb.min()), float(sb.max())]}


def mcnemar_seeds(a, b):
    """Per network: exact McNemar p, and which way it goes."""
    sig_ahead = sig_behind = ahead = 0
    for la, lb in zip(a, b if len(b) == len(a) else b * len(a)):
        x, y = rows[la]["per_map_success"], rows[lb]["per_map_success"]
        p, d = mcnemar_p(x, y), sum(x) - sum(y)
        ahead += d > 0
        sig_ahead += p < 0.05 and d > 0
        sig_behind += p < 0.05 and d < 0
    return {"significantly_ahead": sig_ahead, "significantly_behind": sig_behind, "ahead": ahead, "of": len(a)}


def mc_text(m):
    return (f"McNemar p<0.05 ahead in {m['significantly_ahead']} and behind in {m['significantly_behind']} of "
            f"{m['of']}; ahead in {m['ahead']} of {m['of']}")


def fmt(g, scale=100.0, unit=" points", dec=1):
    f_ = lambda x: f"{x * scale:+.{dec}f}"  # noqa: E731
    return (f"{f_(g['point'])} [{f_(g['lo'])}, {f_(g['hi'])}]{unit} "
            f"(most cautious [{f_(g['cautious_lo'])}, {f_(g['cautious_hi'])}])")


def fmt_ask(g):
    return (f"{g['point']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}] ({g['a']:.3f}, per network {g['a_range'][0]:.2f}-"
            f"{g['a_range'][1]:.2f}, against {g['b']:.3f}, per network {g['b_range'][0]:.2f}-{g['b_range'][1]:.2f})")


# ------------------------------------------------------------------ the table
def describe(labels):
    rs = [rows[lab] for lab in labels]
    S = arr(labels)
    if len(rs) > 1:
        p, lo, hi = CB.interval(S)
        sd = st.stdev(r["success"] for r in rs)
    else:
        p = float(S.mean())
        lo, hi = wilson(int(S.sum()), N)
        sd = None
    spares = [r["return_spare_median_wh"] for r in rs if r["return_spare_median_wh"] is not None]
    unsafe_seed = outcome_arr(labels, UNSAFE).mean(axis=1)
    return {"n": len(rs), "success": p, "lo": lo, "hi": hi, "sd_over_seeds": sd,
            "per_seed_success": [r["success"] for r in rs] if len(rs) > 1 else None,
            "unsafe": float(unsafe_seed.mean()), "unsafe_max_seed": float(unsafe_seed.max()),
            "shield": float(outcome_arr(labels, ("shield",)).mean()),
            "battery_dead": float(outcome_arr(labels, ("battery_dead",)).mean()),
            "home_no_object": float(outcome_arr(labels, ("home_no_object",)).mean()),
            "spl": st.mean(r["spl"] for r in rs), "energy_wh": st.mean(r["energy_wh"] for r in rs),
            "calls": st.mean(r["calls"] for r in rs), "per_seed_calls": [r["calls"] for r in rs] if len(rs) > 1 else None,
            "time_s": st.mean(r["time_s"] for r in rs), "reward": st.mean(r["reward"] for r in rs),
            "ask_rate": {k: (ask_rate(labels, k)[0] if all(rows[lab]["ask_counts"][k][0] for lab in labels) else None)
                         for k in KINDS},
            "return_spare_median_wh": st.mean(spares) if spares else None}


TABLE = [("measured world", "DQN trained in the measured world, selected, 8 seeds", group("real", "real")),
         ("measured world", "same, final.pt", group("real", "real", "final")),
         ("measured world", "transfer: placeholder-trained DQN, 8 seeds", group("real", "ph"))]
TABLE += [("measured world", r, [f"real|{r}"]) for r in RULES]
TABLE += [("placeholder world", "placeholder-trained DQN, selected, 8 seeds", group("ph", "ph"))]
TABLE += [("placeholder world", r, [f"ph|{r}"]) for r in RULES if r != "AskWhenClear+ideal"]
TABLE += [("split worlds (added before scoring)", "AskWhenClear, only the accuracy measured", ["acc|AskWhenClear"]),
          ("split worlds (added before scoring)", "AskWhenClear, only cost and latency measured", ["cost|AskWhenClear"])]
print(f"One-time scoring: seed-0 test maps {FIRST}-{FIRST + N - 1}, small battery, default reward.\n")
last_world = None
for world, name, labels in TABLE:
    if world != last_world:
        print(f"== {world}\n  {'policy':52s} success [95%]          sd     unsafe home-empty SPL   Wh    calls time  "
              f"reward ask clear/weak/none")
        last_world = world
    d = describe(labels)
    out["table"][f"{world}: {name}"] = d
    sd = f"{d['sd_over_seeds']:.3f}" if d["sd_over_seeds"] is not None else "  -  "
    ar = "/".join("-" if d["ask_rate"][k] is None else f"{d['ask_rate'][k]:.2f}" for k in KINDS)
    print(f"  {name:52s} {d['success']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]  {sd}  {d['unsafe']:.3f}  {d['home_no_object']:.3f}"
          f"      {d['spl']:.3f} {d['energy_wh']:.3f} {d['calls']:5.2f} {d['time_s']:5.0f} {d['reward']:5.2f}  {ar}")
dq = out["table"]["measured world: DQN trained in the measured world, selected, 8 seeds"]
print("\nper-seed success, measured-world DQN:", " ".join(f"{x:.3f}" for x in dq["per_seed_success"]))
print("per-seed calls per episode, measured-world DQN:", " ".join(f"{x:.2f}" for x in dq["per_seed_calls"]))
print("selected episodes:", {k: v["episode"] for k, v in sel["runs"].items()})
print("go-home buffers:", {k: v["buffer_m"] for k, v in sel["buffers"].items()})

# ------------------------------------------------------------------ verdicts (rules fixed before any runs, amended before scoring)
DQN, NA = group("real", "real"), ["real|NeverAsk"]
PH = group("ph", "ph")
v = {}
g = gap(DQN, NA)
v["beats_neverask"] = {**g, "unsafe_mean": dq["unsafe"], "unsafe_max_seed": dq["unsafe_max_seed"],
                       "mcnemar": mcnemar_seeds(DQN, NA),
                       # as in the main small result (batch2/verdict.py): the cap applies to the worst network
                       "verdict": bool(g["lo"] > 0 and dq["unsafe_max_seed"] <= 0.05),
                       "cautious_verdict": bool(g["cautious_lo"] > 0 and dq["unsafe_max_seed"] <= 0.05),
                       "mean_cap_verdict": bool(g["lo"] > 0 and dq["unsafe"] <= 0.05)}
g = gap(DQN, ["real|AskWhenClear"])
v["matches_askwhenclear"] = {**g, "mcnemar": mcnemar_seeds(DQN, ["real|AskWhenClear"]),
                             "verdict": bool(g["lo"] <= 0 <= g["hi"]),
                             "cautious_verdict": bool(g["cautious_lo"] <= 0 <= g["cautious_hi"])}
g = gap(DQN, ["real|AskWhenClear+home"])
v["beats_safe_rule"] = {**g, "mcnemar": mcnemar_seeds(DQN, ["real|AskWhenClear+home"]),
                        "verdict": bool(g["lo"] > 0), "cautious_verdict": bool(g["cautious_lo"] > 0)}
v["converged"] = {**sel["convergence"], "verdict": bool(sel["convergence"]["converged"])}
out["verdicts"] = v
yn = lambda b: "YES" if b else "NO"  # noqa: E731
b = v["beats_neverask"]
print("\n== VERDICTS (measured world; rules fixed before any runs, amended before scoring)")
print(f"  Beats NeverAsk:       {yn(b['verdict'])}  gap {fmt(b)}; unsafe endings: worst network {b['unsafe_max_seed']:.3f}"
      f" (mean {b['unsafe_mean']:.3f}), limit 0.05; {mc_text(b['mcnemar'])}; most cautious gives {yn(b['cautious_verdict'])};"
      f" with the cap on the mean instead: {yn(b['mean_cap_verdict'])}")
m = v["matches_askwhenclear"]
print(f"  Matches AskWhenClear: {yn(m['verdict'])}  gap {fmt(m)}; {mc_text(m['mcnemar'])}; most cautious gives "
      f"{yn(m['cautious_verdict'])}")
s_ = v["beats_safe_rule"]
print(f"  Beats the safe rule:  {yn(s_['verdict'])}  gap {fmt(s_)}; {mc_text(s_['mcnemar'])}; most cautious gives "
      f"{yn(s_['cautious_verdict'])}")
c = v["converged"]
print(f"  Converged:            {yn(c['verdict'])}  last 2k {c['last_2k']:.4f} vs previous 2k {c['previous_2k']:.4f} "
      f"({c['change'] * 100:+.2f} points)")

# ------------------------------------------------------------------ described with intervals, no verdict
d = {}
print("\n== DESCRIBED (intervals, no verdict)")
d["calls_real_minus_ph"] = gap(DQN, PH, key="per_map_calls")
print(f"  H-cheap, calls per episode, measured-world DQN (own world) minus placeholder-trained DQN (own world): "
      f"{fmt(d['calls_real_minus_ph'], 1.0, ' calls', 2)}")
for k in KINDS:
    d[f"ask_rate_{k}_real_minus_ph"] = ask_gap(DQN, PH, k)
    print(f"     ask rate at {k:5s} moments, measured-world DQN minus placeholder-trained: {fmt_ask(d[f'ask_rate_{k}_real_minus_ph'])}")
d["askwhenclear_lead_real"] = gap(["real|AskWhenClear"], NA)
d["askwhenclear_lead_ph"] = gap(["ph|AskWhenClear"], ["ph|NeverAsk"])
d["askwhenclear_lead_acc_only"] = gap(["acc|AskWhenClear"], NA)
d["askwhenclear_lead_cost_only"] = gap(["cost|AskWhenClear"], NA)
d["askwhenclear_lead_change_net"] = gap(["real|AskWhenClear"], ["ph|AskWhenClear"])
d["askwhenclear_lead_change_accuracy_part"] = gap(["acc|AskWhenClear"], ["ph|AskWhenClear"])
d["askwhenclear_lead_change_cost_part"] = gap(["cost|AskWhenClear"], ["ph|AskWhenClear"])
print("  H-weak: AskWhenClear minus NeverAsk (NeverAsk is the same in every world)")
print(f"     placeholder world {fmt(d['askwhenclear_lead_ph'])}")
print(f"     measured world    {fmt(d['askwhenclear_lead_real'])}")
print(f"     only the accuracy measured {fmt(d['askwhenclear_lead_acc_only'])}; only cost and latency measured "
      f"{fmt(d['askwhenclear_lead_cost_only'])}")
print(f"     change, net effect of the measured LLM (weaker, cheaper, faster): {fmt(d['askwhenclear_lead_change_net'])}")
print(f"     of which: accuracy alone {fmt(d['askwhenclear_lead_change_accuracy_part'])}; cost and latency alone "
      f"{fmt(d['askwhenclear_lead_change_cost_part'])}")
d["ideal_lead_real"] = gap(["real|AskWhenClear+ideal"], NA)
print(f"  ideal free LLM ceiling minus NeverAsk: {fmt(d['ideal_lead_real'])}")
d["dqn_lead_change_net"] = gap(DQN, PH)
print(f"  The guess (not a rule): DQN's lead over NeverAsk, measured world minus placeholder world = measured-world "
      f"DQN minus placeholder-trained DQN, each in its own world (net: accuracy, cost and latency, and retraining): "
      f"{fmt(d['dqn_lead_change_net'])}")
d["ph_nets_in_own_world_minus_neverask"] = gap(PH, ["ph|NeverAsk"])
print(f"     for scale: placeholder-trained DQN minus NeverAsk in its own world {fmt(d['ph_nets_in_own_world_minus_neverask'])}")
d["transfer_ph_nets_real_minus_own"] = gap(group("real", "ph"), PH)
d["real_nets_minus_ph_nets_in_real"] = gap(DQN, group("real", "ph"))
d["ph_nets_in_real_minus_neverask"] = gap(group("real", "ph"), NA)
d["transfer_calls"] = gap(group("real", "ph"), PH, key="per_map_calls")
print(f"  transfer: placeholder-trained DQN in the measured world minus in its own world: "
      f"{fmt(d['transfer_ph_nets_real_minus_own'])}; calls {fmt(d['transfer_calls'], 1.0, ' calls', 2)}")
print("     (its latency input drops from 0.27-0.30 in training to 0.023-0.026 here. The merged ROS node would also feed far "
      "below the training range with the live model, but not the same: it starts each episode at 2.0 s / 30 = 0.067 "
      "and falls slowly towards 0.026; mission_node.py:86, :210)")
print(f"  measured-trained minus placeholder-trained, both in the measured world (paired by seed number): "
      f"{fmt(d['real_nets_minus_ph_nets_in_real'])}")
print(f"  placeholder-trained DQN minus NeverAsk in the measured world: {fmt(d['ph_nets_in_real_minus_neverask'])}")
for name, (a, bb) in {"dqn_minus_neverask": (DQN, NA), "real_dqn_minus_ph_dqn_own_worlds": (DQN, PH)}.items():
    for end in ("home_no_object", "shield", "battery_dead"):
        d[f"{name}_{end}"] = gap(a, bb, names=(end,))
    d[f"{name}_unsafe"] = gap(a, bb, names=UNSAFE)
    d[f"{name}_spl"] = gap(a, bb, key="per_map_spl")
    d[f"{name}_energy_wh"] = gap(a, bb, key="per_map_energy_wh")
    d[f"{name}_time_s"] = gap(a, bb, key="per_map_time_s")
    title = ("measured-world DQN minus NeverAsk" if name == "dqn_minus_neverask"
             else "measured-world DQN minus placeholder-trained DQN, each in its own world")
    print(f"  {title}:")
    print(f"     home without object {fmt(d[f'{name}_home_no_object'])}; shield {fmt(d[f'{name}_shield'])}; "
          f"battery dead {fmt(d[f'{name}_battery_dead'])}; unsafe {fmt(d[f'{name}_unsafe'])}")
    print(f"     SPL {fmt(d[f'{name}_spl'], 1.0, '', 3)}; energy {fmt(d[f'{name}_energy_wh'], 1000.0, ' mWh')}; "
          f"time {fmt(d[f'{name}_time_s'], 1.0, ' s')}")
out["described"] = d
print("\nchecks passed:", "; ".join(out["checks"]))
(HERE / "verdict_real.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
