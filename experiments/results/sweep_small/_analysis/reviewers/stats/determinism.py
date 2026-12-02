import csv, hashlib, sys
from pathlib import Path
R = Path("F:/BHAMUNI/Intelligence robotics/experiments/results")
S = R / "sweep_small"

def rows(p, n=None):
    with open(p, encoding="utf-8") as f:
        out = list(csv.DictReader(f))
    return out[:n] if n else out

for cfg in ("base", "energy"):
    for s in range(3):
        a = rows(S / f"4k_{cfg}_seed{s}" / "episodes.csv")
        b = rows(S / f"10k_{cfg}_seed{s}" / "episodes.csv", 4000)
        same = sum(x == y for x, y in zip(a, b))
        first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        ea = [r for r in rows(S / f"4k_{cfg}_seed{s}" / "evals.csv") if r["split"] == "valid"]
        eb = [r for r in rows(S / f"10k_{cfg}_seed{s}" / "evals.csv") if r["split"] == "valid"][:len(ea)]
        same_e = sum(x == y for x, y in zip(ea, eb))
        print(f"4k_{cfg}_seed{s} vs first 4000 of 10k_{cfg}_seed{s}: identical episode rows {same}/{len(a)}, first diff {first_diff}; identical valid evals {same_e}/{len(ea)}")

# run 1 vs 4k_base_seed0
a = rows(R / "dqn_tdgh_4a_small_seed0_20261126-155142" / "episodes.csv")
b = rows(S / "4k_base_seed0" / "episodes.csv")
print("run1 vs 4k_base_seed0 identical rows:", sum(x == y for x, y in zip(a, b)), "/", len(a))
# the same seed across configs: same train map seeds?
for name in ("10k_energy_seed0", "10k_home4_seed0", "10k_shield2_seed0"):
    c = rows(S / name / "episodes.csv")
    base = rows(S / "10k_base_seed0" / "episodes.csv")
    print(name, "same map seeds as 10k_base_seed0:", all(x["seed"] == y["seed"] for x, y in zip(c, base)),
          "| first episode where outcome/return differs:", next((i for i, (x, y) in enumerate(zip(c, base)) if (x['return'], x['outcome']) != (y['return'], y['outcome'])), None))
