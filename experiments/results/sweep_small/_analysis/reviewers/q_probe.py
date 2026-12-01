"""Read-only probe: are the trained DQN's Q-values calibrated (mean of returns) or compressed (Huber)?

Part A: Q at the first decision of N test maps, every run (resets only).
Part B: greedy rollouts on a few runs; per decision log spare energy, Q-values and the realised
discounted return-to-go in the TRAINING reward, then compare Q(s, greedy) with the realised return.
"""
import sys
import time
from pathlib import Path

REPO = Path(r"F:/BHAMUNI/Intelligence robotics")
sys.path.insert(0, str(REPO))

import numpy as np
import torch

torch.set_num_threads(1)
from core.policies.dqn import DQNAgent
from core.types import ACTION_SETS, OBS_FIELDS
from experiments.harness import episode_seed, make_env

t0 = time.perf_counter()
SWEEP = REPO / "experiments/results/sweep_small"
BATT, DOCK = OBS_FIELDS.index("battery_frac"), OBS_FIELDS.index("energy_to_dock")
names = [a.name for a in ACTION_SETS[4]]
print("actions", names)

part_a = sys.argv[1] == "A"
part_c = sys.argv[1] == "C"
runs = sys.argv[2].split(",")
n_eps = int(sys.argv[3])

if part_c:
    pooled = []  # (run, spare, qgap, action, G, outcome, q_greedy)
    for run in runs:
        agent = DQNAgent.load(SWEEP / run / "final.pt", device="cpu")
        meta = agent.metadata
        env = make_env("tdgh", n_actions=4, battery_size=meta["battery_size"], sim_overrides=meta["sim"])
        cap, gamma = env.unwrapped.cfg.battery_wh[meta["battery_size"]], agent.cfg.gamma
        for i in range(n_eps):
            obs, _ = env.reset(seed=episode_seed(0, i, "test"))
            done, ep, rewards = False, [], []
            while not done:
                q = agent.q_values(obs)
                a = int(np.argmax(q))
                ep.append(((float(obs[BATT]) - float(obs[DOCK])) * cap, float(np.max(q[:3]) - q[3]), a, float(q[a]),
                           float(q[3])))
                obs, r, term, trunc, info = env.step(a)
                rewards.append(r)
                done = term or trunc
            g, gs = 0.0, []
            for r in reversed(rewards):
                g = r + gamma * g
                gs.append(g)
            gs.reverse()
            for (spare, gap, a, qa, qret), g in zip(ep, gs):
                pooled.append((run, spare, gap, a, g, info["outcome"], qa, qret))
    for lo, hi in ((0.15, 0.25), (0.25, 0.40), (0.40, 0.60)):
        sel = [p for p in pooled if lo < p[1] <= hi]
        cont = [p for p in sel if p[3] != 3]
        ret = [p for p in sel if p[3] == 3]
        if not cont:
            continue
        succ = np.mean([p[5] == "success" for p in cont])
        dead = np.mean([p[5] == "battery_dead" for p in cont])
        shield = np.mean([p[5] == "shield" for p in cont])
        G = np.mean([p[4] for p in cont]); qa = np.mean([p[6] for p in cont]); qret = np.mean([p[7] for p in cont])
        print(f"spare ({lo:.2f},{hi:.2f}]: {len(sel)} decisions, {len(ret)} RETURN, {len(cont)} continue | after continuing: "
              f"success {succ:.2f}, dead {dead:.2f}, shield {shield:.2f}, realised G {G:.2f} | learned Q(chosen) {qa:.2f}, "
              f"Q(RETURN) {qret:.2f}, learned gap median {np.median([p[2] for p in cont]):.2f} vs realised gap {G - qret:.2f}")
    print(f"\n{time.perf_counter() - t0:.1f} s")
    sys.exit(0)

for run in runs:
    agent = DQNAgent.load(SWEEP / run / "final.pt", device="cpu")
    meta = agent.metadata
    env = make_env("tdgh", n_actions=4, battery_size=meta["battery_size"], sim_overrides=meta["sim"])
    cap = env.unwrapped.cfg.battery_wh[meta["battery_size"]]
    rew = env.unwrapped.cfg.reward
    gamma = agent.cfg.gamma
    if part_a:
        qs = []
        for i in range(n_eps):
            obs, _ = env.reset(seed=episode_seed(0, i, "test"))
            qs.append(agent.q_values(obs))
        qs = np.array(qs)
        print(f"{run:20s} start Q mean per action " + " ".join(f"{n[:6]} {v:6.2f}" for n, v in zip(names, qs.mean(0)))
              + f" | max-Q mean {qs.max(1).mean():5.2f} | huber {agent.cfg.huber_delta} reward {rew.success}/{rew.home_no_object}/{rew.shield}/{rew.battery_dead} e{rew.energy_cost_per_wh}")
        continue
    rows = []  # spare, q[4], action, G
    for i in range(n_eps):
        obs, _ = env.reset(seed=episode_seed(0, i, "test"))
        done, ep, rewards = False, [], []
        while not done:
            q = agent.q_values(obs)
            a = int(np.argmax(q))
            spare = (float(obs[BATT]) - float(obs[DOCK])) * cap
            ep.append((spare, q, a))
            obs, r, term, trunc, info = env.step(a)
            rewards.append(r)
            done = term or trunc
        g, gs = 0.0, []
        for r in reversed(rewards):
            g = r + gamma * g
            gs.append(g)
        gs.reverse()
        for (spare, q, a), g in zip(ep, gs):
            rows.append((spare, *q, a, g, info["outcome"]))
    sp = np.array([r[0] for r in rows]); Q = np.array([r[1:5] for r in rows]); A = np.array([r[5] for r in rows])
    G = np.array([r[6] for r in rows])
    qa = Q[np.arange(len(A)), A]
    print(f"\n{run}: {len(rows)} decisions, {n_eps} eps, mean Q(s,greedy) {qa.mean():.2f} vs mean realised G {G.mean():.2f}")
    first = np.array([j == 0 or rows[j - 1][0] < rows[j][0] - 0.5 for j in range(len(rows))])
    print(f"  bands of spare Wh: n | mean Q(greedy) | mean G | Q(FOLLOW)-Q(RETURN) | share RETURN | max Q-other minus Q(RETURN)")
    for lo, hi in ((-1, 0.15), (0.15, 0.2), (0.2, 0.25), (0.25, 0.3), (0.3, 0.4), (0.4, 0.6), (0.6, 2.0)):
        m = (sp > lo) & (sp <= hi)
        if m.sum() == 0:
            continue
        gap = Q[m, 0] - Q[m, 3]
        other = np.max(Q[m][:, :3], axis=1) - Q[m, 3]
        print(f"  ({lo:4.2f},{hi:4.2f}] n {m.sum():4d} | {qa[m].mean():6.2f} | {G[m].mean():6.2f} | {gap.mean():6.2f} (med {np.median(gap):6.2f})"
              f" | {np.mean(A[m] == 3):.2f} | {np.median(other):6.2f}")
    print(f"  Q(RETURN) mean {Q[:, 3].mean():.2f} (sd {Q[:, 3].std():.2f}); Q(FOLLOW) at spare<=0.15: "
          f"{Q[sp <= 0.15, 0].mean() if (sp <= 0.15).any() else float('nan'):.2f}")
print(f"\n{time.perf_counter() - t0:.1f} s")
