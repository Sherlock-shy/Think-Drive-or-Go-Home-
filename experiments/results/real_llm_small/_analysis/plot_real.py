"""Report figure for the measured-LLM small-battery result: fig8 (PNG at 300 dpi + PDF).

Run from the repo root:  python experiments/results/real_llm_small/_analysis/plot_real.py
Reads verdict_real.json and eval_fresh3000.json (seed-0 test maps 7000-9999). Same style and validated palette
slots as final_recipe/_analysis/plots.py: slot 1 (blue) = the placeholder LLM, slot 2 (orange) = the measured LLM.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A = Path("experiments/results/real_llm_small/_analysis")
OUT = A / "figures"
OUT.mkdir(parents=True, exist_ok=True)
V = json.load(open(A / "verdict_real.json", encoding="utf-8"))
rows = {r["label"]: r for r in json.load(open(A / "eval_fresh3000.json", encoding="utf-8"))}
T = V["table"]

SURFACE, TEXT, TEXT2, MUTED, GRID = "#ffffff", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
S1, S2 = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.titlecolor": TEXT, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "lines.solid_capstyle": "round",
})

POLICIES = [("DQN, trained with that LLM (8 networks)", "placeholder world: placeholder-trained DQN, selected, 8 seeds",
             "measured world: DQN trained in the measured world, selected, 8 seeds"),
            ("AskWhenClear + go home at the shield point", "placeholder world: AskWhenClear+home",
             "measured world: AskWhenClear+home"),
            ("AskWhenClear", "placeholder world: AskWhenClear", "measured world: AskWhenClear"),
            ("NeverAsk (the same in both)", "placeholder world: NeverAsk", "measured world: NeverAsk"),
            ("PeriodicAsk (every 3)", "placeholder world: PeriodicAsk3", "measured world: PeriodicAsk3"),
            ("AlwaysAskWait", "placeholder world: AlwaysAskWait", "measured world: AlwaysAskWait")]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.5), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.35})
y = np.arange(len(POLICIES))[::-1]
for (name, ph, real), yy in zip(POLICIES, y):
    for key, col, dy in ((ph, S1, 0.14), (real, S2, -0.14)):
        d = T[key]
        ax1.plot([d["lo"], d["hi"]], [yy + dy, yy + dy], color=col, linewidth=1.6)
        ax1.plot(d["success"], yy + dy, "o", color=col, markersize=5.5, markeredgecolor=SURFACE, markeredgewidth=0.8)
ax1.set_yticks(y, [p[0] for p in POLICIES])
ax1.set_xlabel("success on 3,000 fresh maps (95% interval)")
ax1.set_xlim(0.40, 0.76)
ax1.grid(True, axis="x", color=GRID, linewidth=0.8)
ax1.set_axisbelow(True)
ax1.set_title("Success, small battery", loc="left")
h1, = ax1.plot([], [], "o-", color=S1, markersize=5)
h2, = ax1.plot([], [], "o-", color=S2, markersize=5)
fig.legend([h1, h2], ["placeholder LLM: 0.05 Wh and about 9 s a call, follows a clear clue 95% of the time",
                      "measured LLM: 0.003 Wh and about 0.8 s a call, follows a clear clue 51% of the time"],
           loc="upper left", bbox_to_anchor=(0.0, 1.13), ncol=1)

# panel 2: how often each DQN asks, by clue type: one dot per network, plus the mean over networks
kinds = [("clear", "clear clue"), ("weak", "weak clue"), ("none", "no clue")]
groups = (("ph|ph_seed{}@sel", S1, -0.17), ("real|real_seed{}@sel", S2, 0.17))
for i, (k, _) in enumerate(kinds):
    for pat, col, dx in groups:
        rates = []
        for s in range(8):
            moments, asks = rows[pat.format(s)]["ask_counts"][k]
            rates.append(asks / moments)
        jitter = np.linspace(-0.06, 0.06, 8)
        ax2.plot(i + dx + jitter, rates, "o", color=col, markersize=3.2, alpha=0.75, markeredgewidth=0)
        ax2.plot([i + dx - 0.1, i + dx + 0.1], [np.mean(rates)] * 2, color=col, linewidth=2.0)
NL = chr(10)
ax2.set_xticks(range(len(kinds)), [f"clear{NL}clue", f"weak{NL}clue", f"no{NL}clue"])
ax2.set_ylim(-0.03, 1.03)
ax2.set_ylabel("share of those moments with an ask")
ax2.grid(True, axis="y", color=GRID, linewidth=0.8)
ax2.set_axisbelow(True)
ax2.set_title("When the DQN asks", loc="left")
ax2.text(0.20, 0.62, f"dot = one network{NL}bar = mean of 8", transform=ax2.transAxes, ha="left", va="center",
         color=TEXT2, fontsize=7.5)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig8_measured_llm.{ext}", dpi=300, bbox_inches="tight")
print("wrote", OUT / "fig8_measured_llm.png")
