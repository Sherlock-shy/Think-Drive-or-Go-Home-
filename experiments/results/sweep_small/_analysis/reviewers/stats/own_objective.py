"""Does each DQN beat the rules on its OWN training reward? Recompute returns from outcome counts and energy
on the 300 seed-0 test maps (eval_sweep_300_round2.json, baselines_test300.json)."""
import json
from pathlib import Path

import numpy as np

A = Path("F:/BHAMUNI/Intelligence robotics/experiments/results/sweep_small/_analysis")
T = {r["run"]: r for r in json.load(open(A / "eval_sweep_300_round2.json"))}
B = json.load(open(A / "baselines_test300.json"))["results"]
REW = {"base": dict(success=10, home=-1, shield=-5, dead=-10, e=0.0),
       "energy": dict(success=10, home=-1, shield=-5, dead=-10, e=1.0),
       "home4": dict(success=10, home=-4, shield=-5, dead=-10, e=1.0),
       "shield2": dict(success=10, home=-1, shield=-2, dead=-10, e=1.0)}


def ret(counts, wh, r, n=300):
    c = lambda k: counts.get(k, 0)
    return (r["success"] * c("success") + r["home"] * c("home_no_object") + r["shield"] * c("shield")
            + r["dead"] * (c("battery_dead") + c("collision") + c("timeout"))) / n - r["e"] * wh


rules = ("NeverAsk", "AskWhenClear", "AskWhenClear+return", "AskWhenClear+ideal")
for cfg, r in REW.items():
    rr = {k: ret(B[f"small/{k}"]["summary"]["outcomes"], B[f"small/{k}"]["summary"]["mean_energy_wh"], r) for k in rules}
    dq = [ret(T[f"10k_{cfg}_seed{s}"]["endings"], T[f"10k_{cfg}_seed{s}"]["wh"], r) for s in range(3)]
    best_rule = max(rr, key=rr.get)
    print(f"{cfg:8s} reward: DQN 10k (own reward) {np.round(dq, 2).tolist()} mean {np.mean(dq):.2f} | "
          + " ".join(f"{k} {v:.2f}" for k, v in rr.items()) + f" | best rule {best_rule}")
# check: default reward recomputation matches the JSON
print("check default reward recompute:", round(ret(T["10k_base_seed0"]["endings"], 0, REW["base"]), 4), "json", round(T["10k_base_seed0"]["reward"], 4))
