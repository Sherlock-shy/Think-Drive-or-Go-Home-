"""Policy surgery: which DQN behaviour costs success? No retraining, only edits at test time.

Run from the repo root:
    python policy_surgery.py <episodes> <out.json> <checkpoint or NeverAsk/AskWhenClear> ...

Each policy is run on the same test maps (seed 0, split test, default reward) in these variants:
  as_is            the policy unchanged
  no_noclue_asks   an ask at a no-clue moment (ambiguity >= 0.9, 2+ frontiers) becomes FOLLOW_PLANNER
  no_own_return    RETURN_DOCK becomes FOLLOW_PLANNER: the shield (or no frontiers) decides when to go home
  both             no_noclue_asks + no_own_return
  rule_<b>m        no_own_return, plus RETURN_DOCK as soon as the spare energy beyond the trip home is
                   below shield margin + b metres of driving (b = 0 is the shield's own trigger point)
For a rule baseline (NeverAsk, AskWhenClear) the "own return" never happens, so only as_is and the
rule_<b>m variants are meaningful.
Writes per-episode outcomes, so paired differences and bootstrap intervals can be computed later.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

BUFFERS_M = (0.0, 2.5, 5.0, 10.0)
VARIANTS = {"as_is": (False, False, None), "no_noclue_asks": (True, False, None),
            "no_own_return": (False, True, None), "both": (True, True, None)}
VARIANTS.update({f"rule_{b:g}m": (False, True, b) for b in BUFFERS_M})


def make_policy(name):
    from core.policies.dqn import DQNPolicy
    from core.types import OBS_FIELDS, Action
    amb_i = OBS_FIELDS.index("llm_score_ambiguity")
    if name == "NeverAsk":
        return (lambda obs: Action.FOLLOW_PLANNER), None
    if name == "AskWhenClear":  # the calibration script's rule: ASK_WAIT when the clue is clear
        return (lambda obs: Action.ASK_WAIT if float(obs[amb_i]) < 0.4 else Action.FOLLOW_PLANNER), None
    policy = DQNPolicy.from_checkpoint(name, device="cpu")
    return policy.act, policy.agent.metadata


def run(job):
    name, variant, n_eps = job
    import torch
    torch.set_num_threads(1)
    from core.types import ACTION_SETS, OBS_FIELDS, Action
    from experiments.harness import episode_seed, make_env

    act_fn, meta = make_policy(name)
    size = meta["battery_size"] if meta else "small"
    env = make_env("tdgh", n_actions=4, battery_size=size)  # default world and reward
    cfg = env.unwrapped.cfg
    cap, margin, per_m = cfg.battery_wh[size], cfg.shield_margin_wh, cfg.drive_wh_per_m
    actions = ACTION_SETS[4]
    mask_noclue, mask_return, buffer_m = VARIANTS[variant]
    amb_i, front_i = OBS_FIELDS.index("llm_score_ambiguity"), OBS_FIELDS.index("frontier_count")
    batt_i, dock_i = OBS_FIELDS.index("battery_frac"), OBS_FIELDS.index("energy_to_dock")
    asks = (Action.ASK_WAIT, Action.ASK_DRIVE)
    episodes = []
    for i in range(n_eps):
        obs, _ = env.reset(seed=episode_seed(0, i, "test"))
        done, ret, calls, edits = False, 0.0, 0, 0
        while not done:
            act = act_fn(obs)
            two_plus = float(obs[front_i]) * 20 >= 1.5
            if mask_noclue and act in asks and two_plus and float(obs[amb_i]) >= 0.9:
                act, edits = Action.FOLLOW_PLANNER, edits + 1
            if mask_return and act is Action.RETURN_DOCK:
                act, edits = Action.FOLLOW_PLANNER, edits + 1
            if buffer_m is not None:
                spare_wh = (float(obs[batt_i]) - float(obs[dock_i])) * cap
                if spare_wh < margin + buffer_m * per_m:
                    act = Action.RETURN_DOCK
            obs, r, term, trunc, info = env.step(actions.index(act))
            ret += r
            calls += bool(info.get("llm_called"))
            done = term or trunc
        episodes.append({"outcome": info["outcome"], "cause": env.unwrapped.end_cause,
                         "reward": ret, "calls": calls, "edits": edits})
    return {"policy": name, "variant": variant, "episodes": episodes}


if __name__ == "__main__":
    n_eps, out, names = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    jobs = []
    for name in names:
        variants = VARIANTS if name not in ("NeverAsk", "AskWhenClear") else \
            ["as_is"] + [v for v in VARIANTS if v.startswith("rule_")]
        jobs += [(name, v, n_eps) for v in variants]
    with Pool(14) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    out.write_text(json.dumps(rows), encoding="utf-8")
    for r in rows:
        eps = r["episodes"]
        n = len(eps)
        count = lambda key: sum(e["outcome"] == key for e in eps)
        stranded = sum(e["cause"] == "stranded" for e in eps)
        print(f"{Path(r['policy']).parent.name or r['policy']:22s} {r['variant']:15s} success {count('success') / n:.3f}  "
              f"reward {sum(e['reward'] for e in eps) / n:5.2f}  calls {sum(e['calls'] for e in eps) / n:.2f}  "
              f"home_empty {count('home_no_object'):3d}  shield {count('shield'):3d}  dead {count('battery_dead'):2d} "
              f"(stranded {stranded})")
