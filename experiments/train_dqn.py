"""Train the DQN controller. Run from the repo root:

    python -m experiments.train_dqn                    # mock env, experiments/configs/dqn_mock.json
    python -m experiments.train_dqn --battery small --battery-blind --seed 1
    python -m experiments.train_dqn --config experiments/configs/dqn_cartpole.json
    python -m experiments.train_dqn --config experiments/configs/dqn_sim2d.json --battery small

Writes config.json, episodes.csv, evals.csv, checkpoints/, best.pt (once
training has started), final.pt and summary.json to --out (default: a new
folder under experiments/results/).
A --out that already holds a run is refused unless --overwrite is given.
Exit code 2 while the learning step in core/policies/dqn.py is a stub.
"""
import argparse
import sys
from pathlib import Path

import torch

from core.types import ACTION_SETS
from experiments.config import load_config
from experiments.harness import default_out_dir, run_name, run_outputs, train

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "dqn_mock.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m experiments.train_dqn", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                   help="JSON config (default: experiments/configs/dqn_mock.json)")
    p.add_argument("--seed", type=int)
    p.add_argument("--episodes", type=int)
    p.add_argument("--battery", dest="battery_size",
                   help="battery size: small, medium or large (one size per run)")
    p.add_argument("--battery-blind", action=argparse.BooleanOptionalAction, default=None,
                   help="drop the battery features (ablation)")
    p.add_argument("--n-actions", type=int, choices=sorted(ACTION_SETS))
    p.add_argument("--device", help="torch device, e.g. cpu or cuda (default: from the config)")
    p.add_argument("--out", type=Path, help="output folder (default: under experiments/results/)")
    p.add_argument("--overwrite", action="store_true",
                   help="delete an earlier run's files in --out first (default: refuse)")
    p.add_argument("--threads", type=int, default=1,
                   help="torch CPU threads (default 1, fastest for these small networks)")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    overrides = {key: getattr(args, key)
                 for key in ("seed", "episodes", "battery_size", "battery_blind", "n_actions")
                 if getattr(args, key) is not None}
    if args.device:
        overrides["dqn"] = {"device": args.device}
    try:
        cfg = load_config(args.config, overrides)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    out = args.out or default_out_dir(f"dqn_{run_name(cfg)}")
    if run_outputs(out) and not args.overwrite:
        parser.error(f"{out} already holds a run; choose another --out or add --overwrite")
    print(f"training {run_name(cfg)} for {cfg.episodes} episodes -> {out}")
    try:
        summary = train(cfg, out, overwrite=args.overwrite)
    except NotImplementedError as e:
        sys.stdout.flush()
        print(f"train_dqn: stopped: {e}", file=sys.stderr)
        return 2
    final = summary["final_eval"]
    if final is not None:
        print(f"done: {summary['episodes']} episodes, {summary['steps']} steps, "
              f"{summary['updates']} updates, {summary['seconds']:.0f} s. Test eval: success "
              f"{final['success_rate']:.3f}, mean return {final['mean_return']:.2f}")
    for warning in summary["warnings"]:
        print(f"warning: {warning}")
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
