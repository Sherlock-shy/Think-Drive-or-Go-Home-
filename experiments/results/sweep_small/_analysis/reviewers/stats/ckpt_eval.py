"""Greedy eval of a run's checkpoint (best.pt / final.pt / checkpoints/episode_*.pt) on the first n test maps
of the RUN'S OWN seed (the maps its summary.json final_eval used), in the run's own world (meta sim).
Usage: ckpt_eval.py out.json n ckpt_file run[,run...]   (ckpt_file e.g. best.pt)"""
import json
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(1)
from core.policies.dqn import DQNAgent
from experiments.harness import evaluate_agent, make_env, summarise

S = Path("F:/BHAMUNI/Intelligence robotics/experiments/results/sweep_small")
out, n, ck, runs = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4].split(",")
res = json.loads(out.read_text()) if out.exists() else {}
t0 = time.perf_counter()
for run in runs:
    agent = DQNAgent.load(S / run / ck, device="cpu")
    meta = agent.metadata
    env = make_env("tdgh", meta["n_actions"], meta["battery_size"], sim_overrides=meta["sim"])
    recs = evaluate_agent(agent, env, n, seed=meta["seed"], split="test")
    sm = summarise(recs)
    fin = json.loads((S / run / "summary.json").read_text())
    res[f"{run}/{ck}"] = {"episodes_trained": meta.get("episodes"), "success_rate": sm["success_rate"],
                          "mean_return": sm["mean_return"], "outcomes": sm["outcomes"],
                          "per_episode": [r.outcome for r in recs]}
    print(f"{run:18s} {ck:20s} (trained {meta.get('episodes')} ep): test{n} seed{meta['seed']} success {sm['success_rate']:.2f} "
          f"| summary final.pt test100 {fin['final_eval']['success_rate']:.2f} | outcomes {sm['outcomes']} "
          f"({time.perf_counter() - t0:.1f} s)")
out.write_text(json.dumps(res), encoding="utf-8")
