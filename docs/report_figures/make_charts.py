"""Figures 2 and 4 of the report, from the committed results.

Fig. 2  kidnap_relocalised.png share of the 500 kidnapped returns per method that relocalised,
                               by scans after the kidnap (2D simulator)
Fig. 4  gazebo_vs_2d.png       success by battery size: the same 10 buildings in 2D and in
                               Gazebo, and the Gazebo house (all three controllers pooled)

Run from the repository root:  python docs/report_figures/make_charts.py
Needs numpy and matplotlib (pip install matplotlib). Prints every count it plots.
"""
import csv
import math
import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
GAZEBO = ROOT / "experiments/results/gazebo"
KIDNAP = ROOT / "experiments/results/kidnap_return/trials.csv"
BATTERIES = ["small", "medium", "large"]
LABELS = ["Small\n1.1 Wh", "Medium\n1.55 Wh", "Large\n2.4 Wh"]


def style():
    have = {f.name for f in font_manager.fontManager.ttflist}
    serif = next((f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in have), "serif")
    plt.rcParams.update({
        "font.family": serif, "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def gazebo_counts():
    """Successes and runs per battery from runs.csv (a run the run script stopped counts as a failure)."""
    house = {b: [0, 0] for b in BATTERIES}
    blds = {b: [0, 0] for b in BATTERIES}
    with open(GAZEBO / "runs.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            table = {"house": house, "buildings": blds}.get(r["group"])
            if table is None:
                continue
            table[r["battery"]][1] += 1
            table[r["battery"]][0] += r["success"] == "True"
    return house, blds


def counts_2d():
    """2D runs on the same 10 buildings: the yes/no columns '2D: a/b/c' per battery section."""
    text = (GAZEBO / "as_run/tables/buildings/building_summary_all.md").read_text(encoding="utf-8")
    out = {}
    for b, part in zip(BATTERIES, re.split(r"^## ", text, flags=re.M)[1:]):
        assert part.lower().startswith(b), part[:40]
        header = next(l for l in part.splitlines() if l.startswith("| Building"))
        cols = [c.strip() for c in header.strip("|").split("|")]
        idx = [cols.index(f"2D: {r}") for r in "abc"]
        k = n = 0
        for line in part.splitlines():
            if re.match(r"\| 10\d\d \|", line):
                cells = [c.strip() for c in line.strip("|").split("|")]
                for i in idx:
                    n += 1
                    k += cells[i] == "yes"
        out[b] = [k, n]
    return out


def fig3():
    house, blds = gazebo_counts()
    two_d = counts_2d()
    series = {"2D, same buildings": two_d, "Gazebo, same buildings": blds, "Gazebo, house": house}
    for name, s in series.items():
        print(f"Fig. 4  {name:24s}", "  ".join(f"{b} {k}/{n}" for b, (k, n) in s.items()))
    colors = {"2D, same buildings": "#B9B9B9", "Gazebo, same buildings": "#1F4E9C", "Gazebo, house": "#9DB7DB"}
    hatches = {"2D, same buildings": "", "Gazebo, same buildings": "", "Gazebo, house": "////"}
    fig, ax = plt.subplots(figsize=(3.5, 1.95))
    x = np.arange(3)
    w = 0.26
    for i, (name, s) in enumerate(series.items()):
        est = [wilson(*s[b]) for b in BATTERIES]
        p = np.array([e[0] for e in est])
        lo = np.array([e[1] for e in est])
        hi = np.array([e[2] for e in est])
        pos = x + (i - 1) * w
        ax.bar(pos, p, width=w * 0.92, color=colors[name], edgecolor="#333333" if hatches[name] else colors[name],
               linewidth=0.4, hatch=hatches[name], label=name, zorder=2)
        ax.errorbar(pos, p, yerr=[p - lo, hi - p], fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.6, zorder=3)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Success (%)")
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.55, 2.55)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.1, columnspacing=0.8,
              handletextpad=0.35, borderaxespad=0.2)
    fig.savefig(OUT / "gazebo_vs_2d.png")
    plt.close(fig)


def fig4(xcut=300, boot=1000, seed=0):
    rows = []
    with open(KIDNAP, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["condition"] == "kidnapped" and r["kidnap_happened"] == "True":
                rows.append(r)
    names = {"augmented": "Augmented MCL", "augmented_excl": "Our variant", "fixed": "Fixed 5% injection",
             "reset": "Told, reset", "none": "No injection"}
    order = ["augmented", "augmented_excl", "fixed", "reset", "none"]
    colors = {"augmented": "#1F4E9C", "augmented_excl": "#7FA3D6", "fixed": "#E08A2E", "reset": "#7A7A7A", "none": "#000000"}
    styles = {"augmented": "-", "augmented_excl": "-", "fixed": "-", "reset": "--", "none": ":"}
    widths = {"augmented": 1.6, "augmented_excl": 1.0, "fixed": 1.2, "reset": 1.0, "none": 1.0}
    xs = np.arange(0, xcut + 1)
    rng = np.random.default_rng(seed)
    curves = {}
    for m in order:
        g = [r for r in rows if r["method"] == m]
        scans = np.array([float(r["scans_to_relocalise"]) if r["relocalised"] == "True" else np.nan for r in g])
        cur = np.array([(scans <= x).sum() for x in xs]) / len(g)
        by_b = {}
        for r, s in zip(g, scans):
            by_b.setdefault(r["building"], []).append(s)
        blds = list(by_b)
        boots = np.empty((boot, len(xs)))
        for i in range(boot):
            arr = np.concatenate([by_b[b] for b in rng.choice(blds, size=len(blds), replace=True)])
            vals = np.sort(arr[~np.isnan(arr)])
            boots[i] = np.searchsorted(vals, xs, side="right") / len(arr)
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        curves[m] = (cur, lo, hi)
        late = int(np.sum(scans > xcut))
        print(f"Fig. 2  {names[m]:20s} relocalised {int(np.sum(~np.isnan(scans)))}/{len(g)}; "
              f"{cur[-1]:.3f} by {xcut} scans; {late} later")
    fig, ax = plt.subplots(figsize=(2.75, 1.8))
    for m in order[::-1]:
        cur, lo, hi = curves[m]
        if m in ("augmented", "fixed"):
            ax.fill_between(xs, lo, hi, step="post", color=colors[m], alpha=0.15, linewidth=0, zorder=1)
        ax.step(xs, cur, where="post", color=colors[m], linestyle=styles[m], linewidth=widths[m],
                zorder=3 if m == "augmented" else 2)
    ax.set_xlim(0, xcut)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_ylim(-0.02, 0.66)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Scans after the kidnap")
    ax.set_ylabel("Share relocalised")
    end = {m: curves[m][0][-1] for m in order}
    ypos = {"augmented": end["augmented"] + 0.025, "augmented_excl": end["augmented_excl"] - 0.05,
            "fixed": end["fixed"], "reset": end["reset"], "none": 0.035}
    for m in order:
        ax.text(xcut * 1.02, ypos[m], names[m], color=colors[m], fontsize=7, va="center", ha="left")
    fig.savefig(OUT / "kidnap_relocalised.png")
    plt.close(fig)


if __name__ == "__main__":
    style()
    fig3()
    fig4()
    print("written:", OUT / "gazebo_vs_2d.png", OUT / "kidnap_relocalised.png")
