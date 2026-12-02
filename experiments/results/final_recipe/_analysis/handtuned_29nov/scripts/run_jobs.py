"""Independent re-run for the PR #31 second review.

python run_jobs.py <worktree> <out.jsonl> <jobset> [workers]

Same code path as experiments/run_baseline_final_eval.py: TDGHEnv(default Sim2DConfig,
n_actions=4, battery_size), harness.run_episode, policy.act(Observation.from_array(obs)),
seeds from harness.episode_seed(0, i, split). HandTunedRule parameters are set on the
instance, as tune_baseline_train.py does.
"""
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

W = None


def make_policy(spec, baselines):
    if spec == "NeverAsk":
        return baselines.NeverAsk()
    if spec.startswith("HTR_"):
        _, m, t = spec.split("_")
        p = baselines.HandTunedRule()
        p.battery_margin = float(m)
        p.ambiguity_threshold = float(t)
        return p
    raise ValueError(spec)


def work(job):
    wt, spec, size, split, first, n = job
    sys.path.insert(0, wt)
    import core.policies.baselines as baselines
    assert Path(baselines.__file__).resolve().is_relative_to(Path(wt).resolve()), baselines.__file__
    from core.types import Observation
    from experiments.harness import episode_seed, run_episode
    from sim2d.config import Sim2DConfig
    from sim2d.env import TDGHEnv

    env = TDGHEnv(Sim2DConfig.from_dict({}), n_actions=4, battery_size=size)
    policy = make_policy(spec, baselines)
    amb = Counter()
    asked_amb = Counter()
    rows = []

    def select(obs):
        o = Observation.from_array(obs)
        a = policy.act(o)
        k = round(o.llm_score_ambiguity, 4)
        amb[k] += 1
        if a.name.startswith("ASK"):
            asked_amb[k] += 1
        return env.actions.index(a)

    try:
        for i in range(first, first + n):
            policy.reset()
            seed = episode_seed(0, i, split)
            rec = run_episode(env, select, seed=seed, episode=i)
            row = rec.to_row()
            rows.append({
                "spec": spec, "battery": size, "split": split, "i": i, "seed": seed,
                "return": row["return"], "outcome": row["outcome"], "success": row["success"],
                "energy_wh": row["energy_wh"], "time_s": row["time_s"], "llm_calls": row["llm_calls"],
                "llm_agreements": row["llm_agreements"], "shield": row["shield_interventions"],
                "spl": row["spl"], "cause": env.end_cause,
                "returned_to_dock": bool(env.pos == env.dock), "object_found": bool(env.object_found),
                "map_digest": env.plan.digest(),
            })
    finally:
        env.close()
    return rows, {str(k): v for k, v in amb.items()}, {str(k): v for k, v in asked_amb.items()}


HTR_GRID = ["HTR_0.05_0.5", "HTR_0.05_0.75", "HTR_0.15_0.5", "HTR_0.15_0.75", "HTR_0.25_0.5", "HTR_0.25_0.75"]
SIZES = ["small", "medium", "large"]


def jobs_for(name):
    if name == "fresh":      # Ho's final test maps 1000-3999
        return [(s, sz, "test", 1000, 3000) for s in ["NeverAsk", "HTR_0.05_0.5", "HTR_0.15_0.75", "HTR_0.15_1.01"] for sz in SIZES]
    if name == "train1000":  # training maps 0-999
        return [(s, sz, "train", 0, 1000) for s in HTR_GRID + ["HTR_0.15_1.01"] for sz in SIZES]
    if name == "test50":     # the PR's 50 test maps
        return [(s, sz, "test", 0, 50) for s in ["NeverAsk", "HTR_0.05_0.5", "HTR_0.15_0.75", "HTR_0.15_1.01"] for sz in SIZES]
    if name == "valid100":   # calibration table
        return [(s, sz, "valid", 0, 100) for s in ["HTR_0.05_0.5", "HTR_0.15_0.75"] for sz in SIZES]
    if name == "test300":    # 300-map dev table
        return [(s, "small", "test", 0, 300) for s in ["HTR_0.05_0.5", "HTR_0.15_0.75"]]
    raise ValueError(name)


if __name__ == "__main__":
    wt, out, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 14
    chunk = 250
    jobs = []
    for spec, size, split, first, n in jobs_for(name):
        for start in range(first, first + n, chunk):
            jobs.append((wt, spec, size, split, start, min(chunk, first + n - start)))
    with Pool(workers) as pool:
        results = pool.map(work, jobs, chunksize=1)
    amb_all, asked_all = Counter(), Counter()
    with out.open("w", encoding="utf-8") as f:
        for rows, amb, asked in results:
            for r in rows:
                f.write(json.dumps(r) + "\n")
            amb_all.update(amb)
            asked_all.update(asked)
    meta = {"jobset": name, "ambiguity_values_seen": dict(amb_all), "ambiguity_when_asked": dict(asked_all)}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("rows:", sum(len(r[0]) for r in results), "ambiguity values seen:", sorted(amb_all.items()))
