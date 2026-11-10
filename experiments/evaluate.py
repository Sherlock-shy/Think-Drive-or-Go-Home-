"""Evaluate a trained DQN checkpoint (greedy). Run from the repo root:

    python -m experiments.evaluate --checkpoint <run>/final.pt
    python -m experiments.evaluate --checkpoint <run>/final.pt --seeds 0 1 2 --out <run>/eval.json

<run> is a run folder under experiments/results/. Git ignores that folder,
so keep eval files there too.

The env, battery size and battery-blind flag come from the checkpoint's
metadata unless given. Episodes come from the "test" split, so they never
overlap with training. Each --seeds value is a different set of test
episodes for this one checkpoint; with several, the table adds mean +- std
across them (sample std). That spread is test-episode noise only: for error
bars across training seeds, train one run per --seed and evaluate each run.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from core.policies.dqn import DQNAgent
from experiments.config import ENV_NAMES, TASK_ENVS
from experiments.harness import aggregate_seeds, evaluate_agent, make_env, summarise

COLUMNS = (  # (heading, summarise key, format)
    ("success", "success_rate", "{:.3f}"),
    ("return", "mean_return", "{:.2f}"),
    ("length", "mean_length", "{:.2f}"),
    ("energy_wh", "mean_energy_wh", "{:.3f}"),
    ("time_s", "mean_time_s", "{:.1f}"),
    ("llm_calls", "mean_llm_calls", "{:.2f}"),
    ("agree", "llm_agreement_rate", "{:.2f}"),
    ("shield", "shield_interventions", "{:.4g}"),
    ("wasted_m", "mean_wasted_distance_m", "{:.2f}"),
    ("spl", "mean_spl", "{:.3f}"),
)


def _cell(fmt, value) -> str:
    return "-" if value is None else fmt.format(value)


def format_table(per_seed: dict, across: dict | None) -> str:
    """Text table: one row per seed, then mean +- std across seeds."""
    head = ["seed"] + [h for h, _, _ in COLUMNS]
    rows = [[str(seed)] + [_cell(f, s[k]) for _, k, f in COLUMNS] for seed, s in per_seed.items()]
    if across is not None:
        rows.append(["mean+-std"] + [
            "-" if across[k] is None else f"{_cell(f, across[k]['mean'])}+-{_cell(f, across[k]['std'])}"
            for _, k, f in COLUMNS])
    widths = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    return "\n".join("  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in [head] + rows)


def format_outcomes(per_seed: dict) -> str:
    lines = []
    for seed, s in per_seed.items():
        counts = ", ".join(f"{name} {n}" for name, n in s["outcomes"].items() if n)
        lines.append(f"seed {seed} outcomes ({s['episodes']} episodes): {counts}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m experiments.evaluate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="a .pt file written by training")
    p.add_argument("--env", choices=ENV_NAMES, help="default: the env the agent was trained on")
    p.add_argument("--episodes", type=int, default=100, help="episodes per seed (default 100)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="test-episode seeds for this checkpoint (default 0); not training seeds")
    p.add_argument("--battery", help="battery size (default: the training one)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, help="write the results to this JSON file")
    p.add_argument("--threads", type=int, default=1,
                   help="torch CPU threads (default 1, fastest for these small networks)")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("--seeds must be >= 0 and must not repeat")
    if not args.checkpoint.is_file():
        parser.error(f"no checkpoint at {args.checkpoint}")
    agent = DQNAgent.load(args.checkpoint, device=args.device)
    meta = agent.metadata
    env_name = args.env or meta.get("env", "mock")
    battery = args.battery or meta.get("battery_size", "medium")
    try:
        env = make_env(env_name, n_actions=agent.n_actions, battery_size=battery,
                       mock_overrides=meta.get("mock") if env_name == "mock" else None)
    except NotImplementedError as e:
        sys.stdout.flush()
        print(f"evaluate: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        parser.error(str(e))
    per_seed = {seed: summarise(evaluate_agent(agent, env, args.episodes, seed=seed, split="test"))
                for seed in args.seeds}
    env.close()
    across = aggregate_seeds(list(per_seed.values())) if len(per_seed) > 1 else None
    blind = bool(meta.get("battery_blind", False))
    task = f", battery {battery}{', battery-blind' if blind else ''}" if env_name in TASK_ENVS else ""
    print(f"{args.checkpoint}: env {env_name}, {agent.n_actions} actions{task}, "
          f"{args.episodes} test episodes per seed")
    print(format_table(per_seed, across))
    print(format_outcomes(per_seed))
    if args.out is not None:
        result = {
            "checkpoint": str(args.checkpoint), "env": env_name, "n_actions": agent.n_actions,
            "battery_size": battery, "battery_blind": blind, "episodes": args.episodes,
            "seeds": list(args.seeds), "split": "test", "metadata": meta,
            "per_seed": {str(seed): s for seed, s in per_seed.items()}, "across_seeds": across,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
