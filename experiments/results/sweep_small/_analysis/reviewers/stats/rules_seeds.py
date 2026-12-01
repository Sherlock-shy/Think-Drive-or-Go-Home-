"""NeverAsk / AskWhenClear / AskWhenClear+return on the first n test maps of the given seeds (small battery,
default world), per-episode outcomes saved. Usage: rules_seeds.py out.json seeds n rule[,rule...]"""
import json
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(1)
from experiments.calibrate_sim import make_policy
from experiments.harness import evaluate_policy, make_env, summarise
from sim2d.config import Sim2DConfig

out = Path(sys.argv[1])
seeds = [int(s) for s in sys.argv[2].split(",")]
n = int(sys.argv[3])
rules = sys.argv[4].split(",")
cfg = Sim2DConfig()
env = make_env("tdgh", n_actions=4, battery_size="small")
res = json.loads(out.read_text()) if out.exists() else {}
t0 = time.perf_counter()
for rule in rules:
    for s in seeds:
        pol = make_policy(rule, cfg, "small", 4)
        recs = evaluate_policy(pol, env, n, seed=s, split="test")
        sm = summarise(recs)
        res[f"{rule}/seed{s}"] = {"success_rate": sm["success_rate"], "mean_return": sm["mean_return"],
                                  "outcomes": sm["outcomes"], "per_episode": [r.outcome for r in recs]}
        print(f"{rule:20s} test seed {s}, {n} maps: success {sm['success_rate']:.3f} return {sm['mean_return']:.2f} "
              f"outcomes {sm['outcomes']} ({time.perf_counter() - t0:.1f} s)")
out.write_text(json.dumps(res), encoding="utf-8")
