"""Evaluate every sweep checkpoint on the same test maps, with the default reward for all.

Run from the repo root:
    python eval_sweep.py <results_dir> <episodes> <out.json>
For each <results_dir>/<run>/final.pt: success, reward, LLM calls, endings, energy, and how
often it asks at clear / weak / no clues (llm_score_ambiguity 0 / 0.67 / 1).
Every policy gets the same test episodes (seed 0, split test), so comparisons are paired.
"""
import json
import statistics
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path.cwd()


def evaluate(args):
    ckpt, n_eps = args
    import torch
    torch.set_num_threads(1)
    from core.policies.dqn import DQNPolicy
    from core.types import OBS_FIELDS, Action
    from experiments.config import resolve_sim
    from experiments.harness import episode_seed, make_env

    policy = DQNPolicy.from_checkpoint(ckpt, device="cpu")
    meta = policy.agent.metadata
    trained = resolve_sim(meta.get("sim") or {})
    default = resolve_sim({})
    other = [k for k in default if k != "reward" and trained.get(k) != default[k]]
    assert not other, f"{ckpt}: the world differs from the defaults in {other}"
    env = make_env("tdgh", n_actions=policy.n_actions, battery_size=meta["battery_size"])  # default reward
    amb_i, front_i = OBS_FIELDS.index("llm_score_ambiguity"), OBS_FIELDS.index("frontier_count")
    asks = (Action.ASK_WAIT, Action.ASK_DRIVE)
    rets, wh, calls, ends = [], [], [], defaultdict(int)
    by = defaultdict(lambda: [0, 0])  # bucket -> [decisions, asks that send a query]
    for i in range(n_eps):
        obs, _ = env.reset(seed=episode_seed(0, i, "test"))
        done, ret, e_wh, n_calls = False, 0.0, 0.0, 0
        while not done:
            act = policy.act(obs)
            amb, n_front = float(obs[amb_i]), float(obs[front_i]) * 20
            bucket = "clear" if amb < 0.4 else ("weak" if amb < 0.9 else "none")
            if n_front >= 1.5:  # with 1 frontier an ask sends no query
                by[bucket][0] += 1
                by[bucket][1] += act in asks
            obs, r, term, trunc, info = env.step(policy.actions.index(act))
            ret += r
            e_wh += info["energy_wh"]
            n_calls += bool(info.get("llm_called"))
            done = term or trunc
        rets.append(ret)
        wh.append(e_wh)
        calls.append(n_calls)
        ends[info["outcome"]] += 1
    total_asks = sum(v[1] for v in by.values()) or 1
    return {
        "run": Path(ckpt).parent.name,
        "success": ends["success"] / n_eps,
        "reward": statistics.mean(rets),
        "calls": statistics.mean(calls),
        "wh": statistics.mean(wh),
        "endings": dict(ends),
        "ask_rate": {b: (v[1] / v[0] if v[0] else None) for b, v in by.items()},
        "share_of_asks": {b: v[1] / total_asks for b, v in by.items()},
    }


if __name__ == "__main__":
    results_dir, n_eps, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    ckpts = sorted(str(p) for p in results_dir.glob("*/final.pt"))
    with Pool(min(len(ckpts), 12)) as pool:
        rows = pool.map(evaluate, [(c, n_eps) for c in ckpts])
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    groups = defaultdict(list)
    for r in rows:
        groups[r["run"].rsplit("_seed", 1)[0]].append(r)

    def ms(vals):
        return f"{statistics.mean(vals):.3f} +- {statistics.stdev(vals):.3f}" if len(vals) > 1 else f"{vals[0]:.3f}"

    print(f"{n_eps} test episodes each (seed 0), default reward for all:")
    for name in sorted(groups):
        g = groups[name]
        print(f"{name:10s} n={len(g)}  success {ms([r['success'] for r in g])}  reward {ms([r['reward'] for r in g])}  "
              f"calls {ms([r['calls'] for r in g])}  Wh {ms([r['wh'] for r in g])}")
        print(f"{'':10s} ask rate clear {ms([r['ask_rate'].get('clear') or 0 for r in g])}  "
              f"weak {ms([r['ask_rate'].get('weak') or 0 for r in g])}  none {ms([r['ask_rate'].get('none') or 0 for r in g])}  "
              f"| share of asks with no clue {ms([r['share_of_asks'].get('none', 0) for r in g])}")
        for r in g:
            print(f"{'':12s}{r['run']}: success {r['success']:.3f} reward {r['reward']:.2f} calls {r['calls']:.2f} {r['endings']}")
