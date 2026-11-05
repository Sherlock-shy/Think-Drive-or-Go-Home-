"""CartPole-v1 check of the DQN learning step. Run from the repo root:

    python -m experiments.cartpole_check

Trains on CartPole-v1 with experiments/configs/dqn_cartpole.json through the
same harness as the task (experiments.harness.train), then checks the final
greedy eval (test split). A correct DQN passes in a few minutes on a CPU.
Exit codes: 0 PASS (mean return >= 475), 1 FAIL, 2 the learning step in
core/policies/dqn.py is still a stub.
"""
import argparse
import math
import sys
from pathlib import Path

import torch

from experiments.config import load_config
from experiments.harness import default_out_dir, run_outputs, train

PASS_MEAN_RETURN = 475.0  # CartPole-v1's reward threshold
DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "dqn_cartpole.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m experiments.cartpole_check", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                   help="JSON config (default: experiments/configs/dqn_cartpole.json)")
    p.add_argument("--seed", type=int)
    p.add_argument("--device", help="torch device (default: from the config)")
    p.add_argument("--out", type=Path, help="output folder (default: under experiments/results/)")
    p.add_argument("--overwrite", action="store_true",
                   help="delete an earlier run's files in --out first (default: refuse)")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    p.add_argument("--threads", type=int, default=1,
                   help="torch CPU threads (default 1, fastest for these small networks)")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    overrides = {} if args.seed is None else {"seed": args.seed}
    if args.device:
        overrides["dqn"] = {"device": args.device}
    try:
        cfg = load_config(args.config, overrides)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    if cfg.env != "cartpole" or cfg.eval_episodes < 1:
        parser.error("the config needs env 'cartpole' and eval_episodes >= 1")
    out = args.out or default_out_dir(f"cartpole_check_seed{cfg.seed}")
    if run_outputs(out) and not args.overwrite:
        parser.error(f"{out} already holds a run; choose another --out or add --overwrite")
    print(f"cartpole_check: training up to {cfg.episodes} episodes (seed {cfg.seed}) -> {out}")
    try:
        summary = train(cfg, out, log=None if args.quiet else print, overwrite=args.overwrite)
    except NotImplementedError as e:
        sys.stdout.flush()
        print(f"cartpole_check: cannot run yet: {e}", file=sys.stderr)
        return 2
    final = summary["final_eval"]
    mean = final["mean_return"]
    passed = math.isfinite(mean) and mean >= PASS_MEAN_RETURN
    print(f"{'PASS' if passed else 'FAIL'}: final greedy eval mean return {mean:.1f} "
          f"+- {final['std_return']:.1f} over {final['episodes']} test episodes (need >= "
          f"{PASS_MEAN_RETURN:.0f}); trained {summary['episodes']} episodes, {summary['steps']} "
          f"steps, {summary['updates']} updates in {summary['seconds']:.0f} s")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
