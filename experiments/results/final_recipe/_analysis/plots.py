"""Report figures (PNG at 300 dpi + PDF) from the saved evaluation files.

Run from the repo root:  python experiments/results/final_recipe/_analysis/plots.py
Writes to experiments/results/final_recipe/_analysis/figures/. Small-battery figures need only the finished
small-battery test; the all-battery figures are added once final_recipe/_analysis/eval_fresh3000.json exists.

Colours: the validated default categorical palette (light mode, fixed slot order, checked with the dataviz
validator: slots 1-4 pass CVD and normal-vision separation; aqua and yellow sit below 3:1 contrast, so every
figure that uses them has a legend and the numbers are also in REPORT_NOTES.md tables).
"""
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossed_boot import Crossed  # noqa: E402

ROOT = Path("experiments/results")
SMALL = ROOT / "sweep_small/_analysis/batch2/eval_fresh3000.json"
ALL = ROOT / "final_recipe/_analysis/eval_fresh3000.json"
OUT = ROOT / "final_recipe/_analysis/figures"
OUT.mkdir(parents=True, exist_ok=True)

SURFACE, TEXT, TEXT2, MUTED, GRID = "#ffffff", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # categorical slots 1-4, fixed order
NEUTRAL = "#b8b7b1"
rng = np.random.default_rng(0)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.titlecolor": TEXT, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "lines.solid_capstyle": "round",
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def hgrid(ax, axis="x"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


_CROSSED = {}


def seeds_ci(runs):
    """Crossed two-level bootstrap of the mean success over seeds: each replicate resamples the seeds and ONE
    set of maps shared by all of them, because every network plays the same maps (crossed_boot.py). Changed on
    27 Nov from a nested version that drew each seed's maps separately, which made these bars too narrow."""
    n = runs[0]["n_maps"]
    if n not in _CROSSED:
        _CROSSED[n] = Crossed(n)
    return _CROSSED[n].interval(np.array([r["per_map_success"] for r in runs], dtype=float))


def load(path):
    rows = json.load(open(path, encoding="utf-8"))
    return {r["label"]: r for r in rows}


def endings(r):
    e, n = r["endings"], r["n_maps"]
    return [e.get("success", 0) / n, e.get("home_no_object", 0) / n, e.get("shield", 0) / n,
            (e.get("battery_dead", 0) + e.get("collision", 0) + e.get("timeout", 0)) / n]


# ------------------------------------------------------------------ small battery
small = load(SMALL)
dqn = [small[f"huber10_seed{s}@sel"] for s in range(8)]
old = [small[f"10k_energy_seed{s}@final"] for s in range(3)]
POLICIES = [  # (display name, runs, is_ours)
    ("DQN, ours (8 seeds)", dqn, True),
    ("DQN, old loss (3 seeds)", old, False),
    ("Never ask", [small["NeverAsk"]], False),
    ("Ask when clear", [small["AskWhenClear"]], False),
    ("Ask when clear + go home at shield point", [small["AskWhenClear+home0m"]], False),
    ("Ask when clear, ideal free LLM", [small["AskWhenClear+ideal"]], False),
    ("Always ask (wait)", [small["baseline:AlwaysAskWait"]], False),
    ("Periodic ask (every 3)", [small["baseline:PeriodicAsk3"]], False),
    ("Confidence threshold", [small["baseline:ConfidenceThreshold0.5"]], False),
    ("Hand-tuned rule", [small["baseline:HandTunedRule"]], False),
    ("Always ask (drive)", [small["baseline:AlwaysAskDrive"]], False),
]


def success_ci(runs):
    if len(runs) > 1:
        return seeds_ci(runs)
    r = runs[0]
    k = sum(r["per_map_success"])
    lo, hi = wilson(k, r["n_maps"])
    return k / r["n_maps"], lo, hi


# Figure 1: success by policy, small battery
rows = sorted(((name, *success_ci(runs), ours) for name, runs, ours in POLICIES), key=lambda t: t[1])
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for i, (name, m, lo, hi, ours) in enumerate(rows):
    col = S1 if ours else NEUTRAL
    ax.plot([lo, hi], [i, i], color=col, linewidth=2)
    ax.plot(m, i, "o", color=col, markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
    if ours or name.startswith(("Never ask", "Ask when clear +", "Ask when clear, ideal")):
        ax.text(hi + 0.008, i, f"{m:.3f}", va="center", ha="left", color=TEXT if ours else TEXT2, fontsize=8)
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
for lab, r in zip(ax.get_yticklabels(), rows):
    if r[4]:
        lab.set_color(TEXT)
        lab.set_fontweight("bold")
ax.set_xlim(0.30, 0.78)
ax.set_xlabel("Success rate on 3,000 unseen test maps (95% interval)")
ax.set_title("Small battery (1.1 Wh): success by policy", loc="left")
hgrid(ax)
save(fig, "fig1_success_small")

# Figure 2: how episodes end, small battery (same order as figure 1)
cats = ["Success", "Home without object", "Shield stop", "Battery dead"]
cols = [S1, S2, S3, S4]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
by_name = {name: runs for name, runs, _ in POLICIES}
for i, (name, *_rest) in enumerate(rows):
    shares = np.mean([endings(r) for r in by_name[name]], axis=0)
    left = 0.0
    for j, (s, c) in enumerate(zip(shares, cols)):
        if s > 0:
            ax.barh(i, s, left=left, height=0.62, color=c, edgecolor=SURFACE, linewidth=1.5)
            if j == 0 and s > 0.12:
                ax.text(left + s / 2, i, f"{s:.0%}", va="center", ha="center", color=SURFACE, fontsize=7.5)
        left += s
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("Share of episodes")
ax.set_title("Small battery: how episodes end", loc="left", pad=24)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in cols], cats, ncol=4, loc="lower left",
          bbox_to_anchor=(0, 1.0), handlelength=1.0, columnspacing=1.2, borderaxespad=0.3)
save(fig, "fig2_endings_small")

# Figure 3: when it asks, small battery
groups = ["clear", "weak", "none"]
glabels = ["Clear clue", "Weak clue", "No clue"]
series = [("DQN, ours", dqn, S1), ("DQN, old loss", old, S2),
          ("Ask when clear", [small["AskWhenClear"]], S3), ("Always ask (wait)", [small["baseline:AlwaysAskWait"]], S4)]
fig, ax = plt.subplots(figsize=(6.4, 2.9))
w = 0.19
for k, (name, runs, c) in enumerate(series):
    vals = [st.mean((r["ask_rate"][g] or 0.0) for r in runs) for g in groups]
    xs = np.arange(3) + (k - 1.5) * (w + 0.02)
    ax.bar(xs, vals, width=w, color=c, label=name)
    if k == 0:
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.02, f"{v:.0%}", ha="center", va="bottom", color=TEXT, fontsize=7.5)
ax.set_xticks(range(3), glabels)
ax.set_ylim(0, 1.12)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_ylabel("Asks the LLM at this kind of moment")
ax.set_title("Small battery: when each policy asks the LLM", loc="left", pad=24)
ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.0, columnspacing=1.2, borderaxespad=0.3)
hgrid(ax, "y")
save(fig, "fig3_asking_small")


# Figure 4: learning curves (validation success during training), small battery
def curve(run_dir):
    pts = [(int(r["episode"]), float(r["success_rate"])) for r in csv.DictReader(open(run_dir / "evals.csv", encoding="utf-8"))
           if r["split"] == "valid"]
    return np.array(pts)


FIG4_RUNS = ([ROOT / f"sweep_small/huber10_seed{s}" for s in range(8)]
             + [ROOT / f"sweep_small/10k_energy_seed{s}" for s in range(3)])
if all((d / "evals.csv").exists() for d in FIG4_RUNS):
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for name, dirs, c, end_note in [
            ("DQN, ours (huber delta 10, 8 seeds)", [ROOT / f"sweep_small/huber10_seed{s}" for s in range(8)], S1, ""),
            ("DQN, old loss (delta 1, 3 seeds)", [ROOT / f"sweep_small/10k_energy_seed{s}" for s in range(3)], S2, "")]:
        curves = [curve(d) for d in dirs]
        n = min(len(cv) for cv in curves)
        x = curves[0][:n, 0]
        ys = np.array([cv[:n, 1] for cv in curves])
        ax.fill_between(x, ys.min(axis=0), ys.max(axis=0), color=c, alpha=0.12, linewidth=0)
        ax.plot(x, ys.mean(axis=0), color=c, linewidth=2, label=name)
        ax.text(x[-1] + 250, ys.mean(axis=0)[-1], f"{ys.mean(axis=0)[-1]:.2f}", va="center", color=TEXT2, fontsize=7.5)
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("Validation success")
    ax.set_ylim(0.3, 0.8)
    ax.set_title("Small battery: validation success during training (line: mean, band: min to max over seeds)", loc="left")
    ax.legend(loc="lower right")
    hgrid(ax, "y")
    save(fig, "fig4_learning_small")
else:  # these training logs are not in git: without them, still draw figures 5 to 7
    print("figure 4 skipped: it needs evals.csv of sweep_small/huber10_seed0-7 and 10k_energy_seed0-2 (retrain them)")


# Figure 5: the value probes, old loss against new loss: predicted start value vs return actually achieved
def probe_txt(p):
    t = open(p, encoding="utf-8").read()
    d = json.loads(t[t.index("{"):t.rindex("}") + 1])
    return max(d["start"]["q_mean"]), d["start"]["G_mean"]


rows5 = []
OLD_NAMES = {"base_seed0": "no energy cost, seed 0", "energy_seed0": "energy cost, seed 0",
             "home4_seed0": "home without object -4, seed 0", "shield2_seed2": "shield -2, seed 2"}
for k, label in OLD_NAMES.items():
    d = json.load(open(ROOT / f"sweep_small/_analysis/reviewers/rl_dyn/probe_10k_{k}_final.json", encoding="utf-8"))
    rows5.append((f"old loss: {label}", max(d["start"]["q_mean"]), d["start"]["G_mean"]))
for s in range(8):
    q, g = probe_txt(ROOT / f"sweep_small/_analysis/batch2/probes/probe_huber10_seed{s}.txt")
    rows5.append((f"new loss: seed {s}", q, g))
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for i, (name, q, g) in enumerate(rows5):
    y = len(rows5) - 1 - i
    ax.plot([q, g], [y, y], color=NEUTRAL, linewidth=2, zorder=1)
    ax.plot(q, y, "o", color=S2, markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3,
            label="Predicted value of the start state" if i == 0 else None)
    ax.plot(g, y, "o", color=S1, markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3,
            label="Return actually achieved" if i == 0 else None)
ax.set_yticks(range(len(rows5)), [r[0] for r in reversed(rows5)])
ax.axhline(7.5, color=GRID, linewidth=1)
ax.set_xlabel("Reward units (300 validation maps)")
ax.set_title("The new loss closes the value gap: predicted start value against the return achieved", loc="left", pad=24)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.3)
hgrid(ax)
save(fig, "fig5_loss_fix")

# ------------------------------------------------------------------ all battery sizes (once scored)
if ALL.exists():
    allr = load(ALL)
    sizes, slabels = ("small", "medium", "large"), ("Small\n1.1 Wh", "Medium\n1.55 Wh", "Large\n2.4 Wh")

    def arm(size, variant):
        return [r for l, r in allr.items() if l.startswith(f"{size}_{variant}_seed") and l.endswith("@sel")]

    # Figure 6: success by battery size for the main policies
    pol = [("DQN, ours", lambda s: arm(s, "full"), S1), ("DQN without battery inputs", lambda s: arm(s, "blind"), S2),
           ("Never ask", lambda s: [allr[f"{s}:NeverAsk"]], S3), ("Always ask (wait)", lambda s: [allr[f"{s}:AlwaysAskWait"]], S4)]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for k, (name, get, c) in enumerate(pol):
        xs, ms, los, his = [], [], [], []
        for i, s in enumerate(sizes):
            runs = get(s)
            if not runs:
                continue
            m, lo, hi = success_ci(runs)
            xs.append(i + (k - 1.5) * 0.12)
            ms.append(m); los.append(lo); his.append(hi)
        ms, los, his = np.array(ms), np.array(los), np.array(his)
        # capped bars, drawn above smaller markers, so even short intervals show both ends
        ax.errorbar(xs, ms, yerr=[ms - los, his - ms], fmt="o", color=c, ecolor=c, elinewidth=1.5, capsize=3,
                    capthick=1.5, markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=0.8, label=name)
    ax.set_xticks(range(3), slabels)
    ax.set_ylabel("Success on 3,000 unseen maps")
    ax.set_title("Success by battery size (95% intervals)", loc="left", pad=24)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.3, columnspacing=1.0, handletextpad=0.3)
    hgrid(ax, "y")
    save(fig, "fig6_success_by_battery")

    # Figure 7: LLM calls per episode by battery size. Bars: mean over the trained networks; dots: each network,
    # because one network can move the mean (large seed 3 makes 2.9 calls, the median large network 0.9).
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    asking = [p for p in pol if p[0] != "Never ask"]  # never-ask makes no calls
    for k, (name, get, c) in enumerate(asking):
        xs = np.arange(3) + (k - 1) * 0.24
        ax.bar(xs, [st.mean(r["calls"] for r in get(s)) if get(s) else 0 for s in sizes], width=0.22, color=c,
               label=name)
        for x, s in zip(xs, sizes):
            runs = get(s)
            if len(runs) > 1:
                ax.plot(x + np.linspace(-0.07, 0.07, len(runs)), [r["calls"] for r in runs], "o", color=TEXT,
                        markersize=3.2, markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3,
                        label="Each trained network" if k == 0 and s == sizes[0] else None)
    ax.set_xticks(range(3), slabels)
    ax.set_yticks(range(0, 11))
    ax.set_ylabel("LLM calls per episode")
    ax.set_title("How often each policy asks the LLM, by battery size (bars: mean; never-ask: 0)", loc="left", pad=24)
    h, lab = ax.get_legend_handles_labels()
    order = sorted(range(len(lab)), key=lambda i: lab[i] == "Each trained network")  # the dots' entry last
    ax.legend([h[i] for i in order], [lab[i] for i in order], ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0),
              borderaxespad=0.3, columnspacing=1.0, handletextpad=0.3)
    hgrid(ax, "y")
    save(fig, "fig7_calls_by_battery")
