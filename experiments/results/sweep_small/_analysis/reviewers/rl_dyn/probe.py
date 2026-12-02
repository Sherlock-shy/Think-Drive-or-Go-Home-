"""Q-value diagnostics of a trained DQN (read-only; no training).

python probe.py <run_dir> <episodes> [ckpt_name]
Greedy rollouts on VALID maps (seed 0) with the run's own reward. Records:
 - Q(s,a) vs realised discounted return-to-go (calibration), esp. at the start state;
 - at every greedy RETURN_DOCK: a one-step branch (deepcopy env, FOLLOW once, then greedy) whose
   realised return is a Monte-Carlo sample of Q^pi(s, FOLLOW);
 - a battery scan at the return states: Q(FOLLOW)-Q(RETURN) vs spare (others fixed);
 - TD errors (double-DQN target, online+target nets) and the share in Huber's linear regime.
"""
import copy, json, sys, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
sys.path.insert(0, "F:/BHAMUNI/Intelligence robotics")
from core.policies.dqn import DQNAgent
from experiments.harness import episode_seed, make_env

run = Path(sys.argv[1]); N = int(sys.argv[2]); ck = sys.argv[3] if len(sys.argv) > 3 else "final.pt"
agent = DQNAgent.load(run / ck, device="cpu")
meta = agent.metadata
env = make_env("tdgh", 4, meta["battery_size"], sim_overrides=meta["sim"])
cfg = env.cfg; cap = cfg.battery_wh[meta["battery_size"]]; g = agent.cfg.gamma; delta = agent.cfg.huber_delta
RET = 3; FOL = 0

def q(x):
    return agent.q_values(np.asarray(x, np.float32))

def greedy_rollout(e, obs, first_action=None):
    """Run e to the end; returns list of (obs, a, r, next_obs, done)."""
    traj = []
    done = False
    a = first_action
    while not done:
        if a is None:
            a = int(np.argmax(q(obs)))
        nobs, r, term, trunc, info = e.step(a)
        done = term or trunc
        traj.append((obs, a, r, nobs, done, info))
        obs, a = nobs, None
    return traj

def disc_return(traj):
    G = 0.0
    for (_, _, r, _, _, _) in reversed(traj):
        G = r + g * G
    return G

t0 = time.perf_counter()
rows, start_rows, branch_rows, td = [], [], [], []
for i in range(N):
    obs, _ = env.reset(seed=episode_seed(0, i, "valid"))
    obs = np.array(obs, np.float32)
    traj, done = [], False
    while not done:
        qs = q(obs); a = int(np.argmax(qs))
        if a == RET:
            ec = copy.deepcopy(env)
            bt = greedy_rollout(ec, obs.copy(), first_action=FOL)
            # branch 2: FOLLOW once, then RETURN_DOCK at the next decision (if the episode is still on)
            ec2 = copy.deepcopy(env)
            nobs2, r2, term2, trunc2, info2 = ec2.step(FOL)
            b2 = [(obs, FOL, r2, nobs2, term2 or trunc2, info2)]
            if not (term2 or trunc2):
                b2 += greedy_rollout(ec2, np.array(nobs2, np.float32), first_action=RET)
            nxt = bt[0][3]
            nq = q(nxt) if not bt[0][4] else None
            branch_rows.append(dict(spare=float((obs[0] - obs[1]) * cap), q_fol=float(qs[FOL]), q_ret=float(qs[RET]),
                                    g_fol=disc_return(bt), outcome=bt[-1][5].get("outcome"), steps=len(bt),
                                    first_outcome=bt[0][5].get("outcome"), obs=obs.tolist(),
                                    g_fol_ret=disc_return(b2), outcome_fol_ret=b2[-1][5].get("outcome"),
                                    next_spare=None if nq is None else float((nxt[0] - nxt[1]) * cap),
                                    next_greedy=None if nq is None else int(np.argmax(nq))))
        nobs, r, term, trunc, info = env.step(a)
        done = term or trunc
        nobs = np.array(nobs, np.float32)
        traj.append((obs, a, r, nobs, done, info, qs))
        obs = nobs
    G = 0.0
    for t in range(len(traj) - 1, -1, -1):
        o, a, r, no, d, info, qs = traj[t]
        G = r + g * G
        rows.append(dict(t=t, spare=float((o[0] - o[1]) * cap), a=a, q=float(qs[a]), G=G))
        # TD error with the double-DQN target used in training (core/policies/dqn.py:294-311)
        with torch.no_grad():
            nx = torch.as_tensor(no).unsqueeze(0)
            col = int(agent.online(nx).argmax(1))
            qn = float(agent.target(nx)[0, col])
        tgt = r + (0.0 if d else g * qn)
        td.append(tgt - float(qs[a]))
    start_rows.append(dict(q=[float(v) for v in traj[0][6]], G=rows[-1]["G"], outcome=traj[-1][5]["outcome"]))

rows_t0 = [r for r in rows if r["t"] == 0]
td = np.array(td)
out = {"run": run.name, "ckpt": ck, "episodes": N, "seconds": round(time.perf_counter() - t0, 1)}
Q0 = np.array([s["q"] for s in start_rows]); G0 = np.array([s["G"] for s in start_rows])
out["start"] = dict(q_mean=Q0.mean(0).round(3).tolist(), G_mean=float(G0.mean()), G_median=float(np.median(G0)),
                    succ=float(np.mean([s["outcome"] == "success" for s in start_rows])))
# calibration by spare bin for the greedy action
bins = [0, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 2]
cal = []
for lo, hi in zip(bins[:-1], bins[1:]):
    sel = [r for r in rows if lo <= r["spare"] < hi]
    if sel:
        cal.append(dict(bin=f"{lo}-{hi}", n=len(sel), q=round(float(np.mean([r["q"] for r in sel])), 3),
                        G=round(float(np.mean([r["G"] for r in sel])), 3),
                        ret_share=round(float(np.mean([r["a"] == RET for r in sel])), 3)))
out["calibration"] = cal
out["td"] = dict(n=len(td), mean=float(td.mean()), share_abs_gt_delta=float((np.abs(td) > delta).mean()),
                 share_abs_gt_3=float((np.abs(td) > 3).mean()), mean_abs=float(np.abs(td).mean()),
                 mean_clipped=float(np.clip(td, -delta, delta).mean()),
                 mean_small=float(td[np.abs(td) <= delta].mean()), mean_large=float(td[np.abs(td) > delta].mean()),
                 share_large_positive=float((td > delta).mean()))
# branches: is FOLLOW better than RETURN at the states where the DQN returns?
if branch_rows:
    b = branch_rows
    gf = np.array([x["g_fol"] for x in b]); qf = np.array([x["q_fol"] for x in b]); qr = np.array([x["q_ret"] for x in b])
    from collections import Counter
    out["branch"] = dict(n=len(b), spare_median=float(np.median([x["spare"] for x in b])),
                         q_fol_mean=float(qf.mean()), q_ret_mean=float(qr.mean()), g_fol_mean=float(gf.mean()),
                         g_fol_se=float(gf.std(ddof=1) / np.sqrt(len(gf))) if len(gf) > 1 else None,
                         outcomes=dict(Counter(x["outcome"] for x in b)),
                         found_in_leg=float(np.mean([x["first_outcome"] == "success" for x in b])),
                         g_fol_ret_mean=float(np.mean([x["g_fol_ret"] for x in b])),
                         g_fol_ret_se=float(np.std([x["g_fol_ret"] for x in b], ddof=1) / np.sqrt(len(b))) if len(b) > 1 else None,
                         outcomes_fol_ret=dict(Counter(x["outcome_fol_ret"] for x in b)),
                         next_low_nonreturn=sum(1 for x in b if x["next_spare"] is not None and x["next_spare"] <= 0.15 and x["next_greedy"] != RET),
                         next_low=sum(1 for x in b if x["next_spare"] is not None and x["next_spare"] <= 0.15),
                         next_high_return=sum(1 for x in b if x["next_spare"] is not None and x["next_spare"] > 0.15 and x["next_greedy"] == RET))
    # battery scan at the return states
    grid = np.round(np.arange(0.05, 0.81, 0.01), 3)
    cross, adv_at = [], {0.25: [], 0.3: [], 0.4: [], 0.6: []}
    for x in b:
        o = np.array(x["obs"], np.float32)
        X = np.repeat(o[None], len(grid), 0)
        X[:, 0] = np.clip(o[1] + grid / cap, 0, 1)
        with torch.no_grad():
            Q = agent.online(torch.as_tensor(X)).numpy()
        adv = Q[:, FOL] - Q[:, RET]
        valid = X[:, 0] < 1.0
        pos = np.where((adv > 0) & valid)[0]
        cross.append(float(grid[pos[0]]) if len(pos) else None)
        for k in adv_at:
            j = int(np.argmin(np.abs(grid - k)))
            if valid[j]:
                adv_at[k].append(float(adv[j]))
    cr = [c for c in cross if c is not None]
    out["scan"] = dict(crossover_median=float(np.median(cr)) if cr else None,
                       crossover_p10_p90=[float(np.percentile(cr, 10)), float(np.percentile(cr, 90))] if cr else None,
                       never_positive=sum(c is None for c in cross),
                       adv_FOLLOW_minus_RETURN_at_spare={str(k): round(float(np.mean(v)), 3) for k, v in adv_at.items() if v})
print(json.dumps(out, indent=1))
Path(sys.argv[0]).with_name(f"probe_{run.name}_{ck.replace('.pt','').replace('/', '_').replace(chr(92), '_')}.json").write_text(json.dumps(dict(out, branch_rows=branch_rows), indent=1))
