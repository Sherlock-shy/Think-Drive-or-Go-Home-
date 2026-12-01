"""Forward passes only: Q at start states and FOLLOW-RETURN crossover at a FIXED set of return states,
for every checkpoint of some runs and the final.pt of all 18 sweep runs."""
import json, sys
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, "F:/BHAMUNI/Intelligence robotics")
from core.policies.dqn import DQNAgent
from experiments.harness import episode_seed, make_env
HERE = Path(__file__).parent
SW = Path("F:/BHAMUNI/Intelligence robotics/experiments/results/sweep_small")
rows = json.load(open(HERE / "probe_10k_energy_seed0_final.json"))["branch_rows"]
states = np.array([r["obs"] for r in rows if r["spare"] > 0.15], np.float32)   # 71 early-return states
env = make_env("tdgh", 4, "small")
starts = []
for i in range(60):
    o, _ = env.reset(seed=episode_seed(0, i, "valid")); starts.append(o)
starts = np.array(starts, np.float32)
CAP = 1.1; grid = np.round(np.arange(0.05, 0.81, 0.01), 3)

def stats(path):
    ag = DQNAgent.load(path, device="cpu")
    with torch.no_grad():
        q0 = ag.online(torch.as_tensor(starts)).numpy()
        cross, adv4, advs = [], [], []
        for o in states:
            X = np.repeat(o[None], len(grid), 0); X[:, 0] = np.clip(o[1] + grid / CAP, 0, 1)
            Q = ag.online(torch.as_tensor(X)).numpy(); a = Q[:, 0] - Q[:, 3]
            pos = np.where((a > 0) & (X[:, 0] < 1))[0]
            cross.append(grid[pos[0]] if len(pos) else np.nan)
            adv4.append(a[np.argmin(np.abs(grid - 0.4))]); advs.append(a)
    return dict(q0_follow=float(q0[:, 0].mean()), q0_best=float(q0.max(1).mean()), q0_return=float(q0[:, 3].mean()),
                cross_med=float(np.nanmedian(cross)), cross_p25=float(np.nanpercentile(cross, 25)),
                cross_p75=float(np.nanpercentile(cross, 75)), adv_at_0p4=float(np.mean(adv4)), advs=np.array(advs))

print("FINAL nets of all runs (same 71 early-return states of 10k_energy_seed0, 60 valid start states):")
fin = {}
for run in sorted(SW.glob("[0-9]*k_*_seed*")):
    st = stats(run / "final.pt"); fin[run.name] = st
    print(f"  {run.name:18s} Q(start) follow {st['q0_follow']:6.2f} best {st['q0_best']:6.2f} return {st['q0_return']:6.2f} | "
          f"crossover spare med {st['cross_med']:.3f} (IQR {st['cross_p25']:.3f}-{st['cross_p75']:.3f}) | adv(FOLLOW-RETURN) at 0.4 Wh {st['adv_at_0p4']:.2f}")
for name in ("10k_energy_seed0", "10k_shield2_seed2", "10k_home4_seed0"):
    print(f"CHECKPOINTS of {name}:")
    prev = None
    for ck in sorted((SW / name / "checkpoints").glob("episode_*.pt")):
        st = stats(ck)
        churn = "" if prev is None else f" | RMS change of FOLLOW-RETURN since previous ckpt (spare 0.15-0.35): {np.sqrt(np.mean((st['advs'][:,10:31]-prev[:,10:31])**2)):.2f}, sign flips {np.mean(np.sign(st['advs'][:,10:31])!=np.sign(prev[:,10:31])):.2f}"
        print(f"  {ck.stem}: Q(start) best {st['q0_best']:6.2f} | crossover med {st['cross_med']:.3f} IQR {st['cross_p25']:.3f}-{st['cross_p75']:.3f} | adv at 0.4 Wh {st['adv_at_0p4']:.2f}{churn}")
        prev = st["advs"]
