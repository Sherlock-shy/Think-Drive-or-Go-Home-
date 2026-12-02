"""When does a trained DQN ask? Ask rate by llm_score_ambiguity, and spare energy when it goes home.

Run from the repo root: python when_ask.py <checkpoint> [episodes]
Uses the same test episodes as the harness's final eval (seed 0, split test).
"""
import sys
from collections import defaultdict

from core.policies.dqn import DQNPolicy
from core.types import OBS_FIELDS, Action
from experiments.harness import episode_seed, make_env

ckpt, n_eps = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100
policy = DQNPolicy.from_checkpoint(ckpt, device="cpu")
meta = policy.agent.metadata
env = make_env("tdgh", n_actions=policy.n_actions, battery_size=meta["battery_size"], sim_overrides=meta.get("sim"))
cap = env.unwrapped.cfg.battery_wh[meta["battery_size"]]
AMB, FRONT, BATT, DOCK = (OBS_FIELDS.index(k) for k in
                          ("llm_score_ambiguity", "frontier_count", "battery_frac", "energy_to_dock"))
ASKS = (Action.ASK_WAIT, Action.ASK_DRIVE)

by_amb = defaultdict(lambda: defaultdict(int))
spare_at_home, outcomes = [], defaultdict(int)
for i in range(n_eps):
    obs, _ = env.reset(seed=episode_seed(0, i, "test"))
    done = False
    while not done:
        act = policy.act(obs)
        amb = round(float(obs[AMB]), 2)
        key = f"{amb:.2f}" + (" (1 frontier)" if amb == 0.0 and obs[FRONT] * 20 < 1.5 else "")
        by_amb[key]["decisions"] += 1
        by_amb[key][act.name] += 1
        if act == Action.RETURN_DOCK:
            spare_at_home.append((float(obs[BATT]) - float(obs[DOCK])) * cap)
        obs, reward, term, trunc, info = env.step(policy.actions.index(act))
        done = term or trunc
    outcomes[info.get("outcome")] += 1

print(f"{ckpt}: {n_eps} test episodes, outcomes {dict(outcomes)}")
print(f"{'ambiguity':>18} {'decisions':>9} {'ask %':>6} {'follow %':>8} {'home %':>6}")
for key in sorted(by_amb):
    d = by_amb[key]
    n = d["decisions"]
    ask = sum(d[a.name] for a in ASKS)
    print(f"{key:>18} {n:9d} {100 * ask / n:6.0f} {100 * d['FOLLOW_PLANNER'] / n:8.0f} {100 * d['RETURN_DOCK'] / n:6.0f}"
          f"   (wait {d['ASK_WAIT']}, drive {d['ASK_DRIVE']})")
if spare_at_home:
    spare_at_home.sort()
    mid = spare_at_home[len(spare_at_home) // 2]
    print(f"RETURN_DOCK chosen {len(spare_at_home)} times; spare energy beyond the trip home: "
          f"median {mid:.3f} Wh, min {spare_at_home[0]:.3f}, max {spare_at_home[-1]:.3f} "
          f"(one LLM call 0.05 Wh, 1 m of driving 0.01 Wh, shield margin 0.15 Wh)")
