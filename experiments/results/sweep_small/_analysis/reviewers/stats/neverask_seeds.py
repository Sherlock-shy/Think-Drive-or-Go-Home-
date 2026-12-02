"""NeverAsk on the first 100 test maps of seed 1 and seed 2 (the maps each seed's final.pt was tested on in
summary.json), small battery, default world. Per-episode outcomes to a JSON in the scratchpad."""
import json
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(1)
from core.policies.baselines import NeverAsk
from experiments.harness import evaluate_policy, make_env, summarise

out = Path(sys.argv[1])
seeds = [int(s) for s in sys.argv[2].split(",")]
n = int(sys.argv[3])
res = {}
t0 = time.perf_counter()
env = make_env("tdgh", n_actions=4, battery_size="small")
for s in seeds:
    recs = evaluate_policy(NeverAsk(), env, n, seed=s, split="test")
    sm = summarise(recs)
    res[f"seed{s}"] = {"success_rate": sm["success_rate"], "outcomes": sm["outcomes"],
                       "per_episode": [r.outcome for r in recs]}
    print(f"NeverAsk test seed {s}, {n} maps: success {sm['success_rate']:.3f} outcomes {sm['outcomes']} "
          f"({time.perf_counter() - t0:.1f} s)")
out.write_text(json.dumps(res), encoding="utf-8")
