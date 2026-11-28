"""Calibrate the 2D simulator's battery sizes and check its decision problem. Run from the repo root:

    python -m experiments.calibrate_sim                       # table: rules x battery sizes
    python -m experiments.calibrate_sim --need                # energy NeverAsk needs -> battery sizes
    python -m experiments.calibrate_sim --episodes 300 --split train --sim '{"shield_margin_wh": 0.2}'

Rules evaluated (all read only the Observation):
- the 6 baselines in core/policies/baselines.py, as written, with the
  parameters of tests/test_baselines.py (PeriodicAsk every 3, threshold 0.5);
- script-local rules that share one return rule (RETURN_DOCK when the spare
  energy (battery_frac - energy_to_dock) x capacity drops below
  shield_margin_wh + 10 m of driving): never ask, always ask (wait), always
  ask (drive) and ask-when-clear (ASK_WAIT when llm_score_ambiguity < 0.4,
  the rule experiments/mock_env.py was calibrated with);
- AskWhenClear+ideal: the same rule with an ideal free LLM (always follows
  clear evidence, no latency, no energy), an upper bound on what asking gives;
- a random policy.
Failure causes come from TDGHEnv.end_cause (stranded = the shield fired with
the dock already out of reach; dead_with_object = ran out on the automatic way
home). Episodes use the harness's seeds (experiments.harness.episode_seed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from core.policies.base import Policy
from core.policies.baselines import (AlwaysAskDrive, AlwaysAskWait, ConfidenceThreshold,
                                     HandTunedRule, NeverAsk, PeriodicAsk)
from core.types import ACTION_SETS, Action, Observation
from experiments.config import resolve_sim
from experiments.harness import SPLITS, episode_seed, run_episode, summarise
from sim2d.config import Sim2DConfig
from sim2d.env import TDGHEnv

BASELINES = ("NeverAsk", "AlwaysAskWait", "PeriodicAsk3", "ConfidenceThreshold0.5", "HandTunedRule",
             "AlwaysAskDrive")
RULES = ("NeverAsk+return", "AlwaysAskWait+return", "AskWhenClear+return", "AlwaysAskDrive+return",
         "AskWhenClear", "AskWhenClear+ideal", "Random")
IDEAL_LLM = {"acc_clear": 1.0, "llm_call_wh": 0.0, "llm_latency_base_s": 0.0, "llm_latency_per_frontier_s": 0.0}
CAUSE_ORDER = ("success", "home_no_object", "no_frontier", "shield", "stranded", "dead_with_object",
               "dead_exploring", "dead_waiting", "dead_paying_call", "dead_going_home", "dead_empty",
               "collision", "timeout")


class WithReturn(Policy):
    """RETURN_DOCK once the spare energy is below reserve_wh, else the inner policy."""

    def __init__(self, inner: Policy, capacity_wh: float, reserve_wh: float):
        self.inner, self.capacity_wh, self.reserve_wh = inner, capacity_wh, reserve_wh

    def reset(self):
        self.inner.reset()

    def act(self, obs):
        if (obs.battery_frac - obs.energy_to_dock) * self.capacity_wh < self.reserve_wh:
            return Action.RETURN_DOCK
        return self.inner.act(obs)


class AskWhenClear(Policy):
    def __init__(self, threshold: float = 0.4):
        self.threshold = threshold

    def act(self, obs):
        return Action.ASK_WAIT if obs.llm_score_ambiguity < self.threshold else Action.FOLLOW_PLANNER


class RandomPolicy(Policy):
    def __init__(self, n_actions: int, seed: int = 0):
        self.actions, self.rng = ACTION_SETS[n_actions], np.random.default_rng(seed)

    def act(self, obs):
        return self.actions[int(self.rng.integers(len(self.actions)))]


def make_policy(name: str, cfg: Sim2DConfig, size: str, n_actions: int) -> Policy:
    reserve = cfg.shield_margin_wh + 10.0 * cfg.drive_wh_per_m
    capacity = cfg.battery_wh[size]
    plain = {"NeverAsk": NeverAsk, "AlwaysAskWait": AlwaysAskWait, "AlwaysAskDrive": AlwaysAskDrive,
             "PeriodicAsk3": lambda: PeriodicAsk(every_n=3),
             "ConfidenceThreshold0.5": lambda: ConfidenceThreshold(threshold=0.5),
             "HandTunedRule": HandTunedRule, "AskWhenClear": AskWhenClear,
             "Random": lambda: RandomPolicy(n_actions)}
    if name.endswith("+return"):
        return WithReturn(plain[name[:-len("+return")]](), capacity, reserve)
    return plain[name.removesuffix("+ideal")]()


def rollouts(policy_name: str, sim: dict, size: str, episodes: int, split: str, seed: int = 0,
             n_actions: int = 4):
    """Episodes of one rule on one battery size.

    Returns (summarise() dict, Counter of end causes, decisions per episode,
    seconds, Counter of llm_score_ambiguity values seen at decision points).
    """
    if policy_name.endswith("+ideal"):
        sim = {**sim, **IDEAL_LLM}
    cfg = Sim2DConfig.from_dict(sim)
    env = TDGHEnv(cfg, n_actions=n_actions, battery_size=size)
    policy = make_policy(policy_name, cfg, size, n_actions)
    actions = ACTION_SETS[n_actions]
    records, causes, ambiguity = [], Counter(), Counter()

    def select(obs):
        o = Observation.from_array(obs)
        ambiguity[round(o.llm_score_ambiguity, 2)] += 1
        return actions.index(policy.act(o))

    t0 = time.perf_counter()
    for i in range(episodes):
        policy.reset()
        records.append(run_episode(env, select, seed=episode_seed(seed, i, split), episode=i))
        causes[env.end_cause] += 1
    seconds = time.perf_counter() - t0
    return summarise(records), causes, [r.length for r in records], seconds, ambiguity


def _job(args):
    return (args[0], args[2]), rollouts(*args)


def need_table(sim: dict, episodes: int, split: str) -> dict:
    """Wh each NeverAsk success needs with a huge battery, and the battery sizes they suggest."""
    cfg = Sim2DConfig.from_dict(sim)
    huge = {**sim, "battery_wh": {"huge": 100.0}, "battery_size": "huge", "shield_enabled": False}
    env = TDGHEnv(Sim2DConfig.from_dict(huge), n_actions=4)
    need, decisions = [], []
    for i in range(episodes):
        record = run_episode(env, lambda obs: 0, seed=episode_seed(0, i, split), episode=i)
        decisions.append(record.length)
        if record.success:
            need.append(record.energy_wh)
    need = np.asarray(need)
    margin = cfg.shield_margin_wh
    q = {p: float(np.percentile(need, p)) for p in (50, 60, 80, 99)}
    suggest = {"small": q[60] + margin, "medium": q[80] + margin, "large": 1.1 * q[99] + margin}
    return {"successes": len(need), "episodes": episodes, "percentiles_wh": q,
            "decisions_median": float(np.median(decisions)),
            "decisions_p90": float(np.percentile(decisions, 90)),
            "suggested_battery_wh": {k: round(round(v / 0.05) * 0.05, 2) for k, v in suggest.items()}}


def format_row(name, s, causes, lengths) -> str:
    n = s["episodes"]
    parts = [f"{c} {causes[c]}" for c in CAUSE_ORDER if causes.get(c)]
    parts += [f"{c} {k}" for c, k in causes.items() if c not in CAUSE_ORDER]
    spl = "-" if s["mean_spl"] is None else f"{s['mean_spl']:.3f}"
    agree = "-" if s["llm_agreement_rate"] is None else f"{s['llm_agreement_rate']:.2f}"
    return (f"  {name:24s} success {s['success_rate']:.2f}  spl {spl}  Wh {s['mean_energy_wh']:.3f}  "
            f"calls {s['mean_llm_calls']:.2f}  agree {agree}  dec med {np.median(lengths):.0f} "
            f"p99 {np.percentile(lengths, 99):.0f}  | " + ", ".join(parts) + f"  (n={n})")


def build_parser():
    p = argparse.ArgumentParser(prog="python -m experiments.calibrate_sim", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--split", choices=sorted(SPLITS), default="valid")
    p.add_argument("--sizes", nargs="+", default=["small", "medium", "large"])
    p.add_argument("--policies", nargs="+", default=list(BASELINES + RULES))
    p.add_argument("--sim", default="{}", help="Sim2DConfig overrides as JSON")
    p.add_argument("--need", action="store_true", help="print the energy NeverAsk needs instead")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--json", help="also write the results to this JSON file")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    sim = json.loads(args.sim)
    Sim2DConfig.from_dict(sim)  # bad keys fail before any work
    if args.need:
        print(json.dumps(need_table(sim, args.episodes, args.split), indent=2))
        return 0
    jobs = [(name, sim, size, args.episodes, args.split) for size in args.sizes for name in args.policies]
    t0 = time.perf_counter()
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = dict(pool.map(_job, jobs))
    else:
        results = dict(map(_job, jobs))
    out, steps, busy = {}, 0, 0.0
    for size in args.sizes:
        print(f"battery {size} ({Sim2DConfig.from_dict(sim).battery_wh[size]} Wh), "
              f"{args.episodes} {args.split} episodes:")
        for name in args.policies:
            s, causes, lengths, seconds, ambiguity = results[(name, size)]
            print(format_row(name, s, causes, lengths))
            out[f"{size}/{name}"] = {"summary": s, "causes": dict(causes)}
            steps, busy = steps + sum(lengths), busy + seconds
        if "NeverAsk" in args.policies:
            amb = results[("NeverAsk", size)][4]
            total = sum(amb.values())
            print("  NeverAsk decision points by llm_score_ambiguity: "
                  + ", ".join(f"{k:.2f}: {v / total:.0%}" for k, v in sorted(amb.items())))
    print(f"{steps} decision steps, {steps / busy:.0f} steps/s per worker, "
          f"{time.perf_counter() - t0:.0f} s wall")
    if args.json:  # every setting, not only the overrides: the defaults are provisional
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"sim": resolve_sim(sim), "sim_overrides": sim, "split": args.split,
                       "episodes": args.episodes, "results": out}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
