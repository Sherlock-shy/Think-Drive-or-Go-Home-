"""Score a list of checkpoints (or the rules NeverAsk / AskWhenClear) on test maps, paired by map.

python eval_ckpts.py <spec.json> <n_maps> <first_map> <out.json> [split, default test]
spec.json: [{"label": "huber10_seed0@sel", "ckpt": "experiments/results/.../episode_012500.pt",
            "battery": "small"}, ...]   (battery: small / medium / large, default small)
           ckpt may also be a rule: "NeverAsk" or "AskWhenClear", optionally with "+ideal" (ideal
           free LLM) and/or "+home<b>m" (go home once spare < shield margin + b m of driving),
           or "baseline:<Name>" for a team baseline as named in experiments/calibrate_sim.py.
           Optional per entry (version 2, 30 Nov):
             "sim": Sim2DConfig overrides of the world to score in, e.g. the measured LLM settings.
                    "+ideal" is applied on top. Without "sim" an entry is scored exactly as in version 1
                    (eval_ckpts_v1.py): in the DEFAULT world.
             "transfer": true for a checkpoint deliberately scored in a world it was not trained in.
           For a checkpoint entry WITH "sim", the run's training world (its metadata) is compared with
           the scoring world on every field except the reward: a difference is an error unless
           "transfer" is true, and "transfer" with no difference is an error too.
Every policy is run on maps first_map .. first_map + n_maps - 1 (seed 0, the given split) with the
DEFAULT reward, whatever it was trained with, so success and reward are comparable.
Per policy: per-map success (for paired statistics), mean reward, LLM calls, endings, how often it
asks at clear / weak / no-clue moments, and the median spare energy when it chooses RETURN_DOCK.
Version 2 also writes per-map calls, energy, time, outcome, SPL and [moments, asks] by clue type, and the entry's
world. Every version-1 field is unchanged.
"""
import json
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path


def world_diff(trained_sim, scoring_sim):
    """Sim2DConfig fields, other than the reward, where a run's training world differs from the scoring world."""
    from experiments.config import resolve_sim
    a, b = resolve_sim(trained_sim or {}), resolve_sim(scoring_sim or {})
    return sorted(k for k in set(a) | set(b) if k != "reward" and a.get(k) != b.get(k))


def run(job):
    label, ckpt, n_maps, first, split, battery, world, transfer = job
    import torch
    torch.set_num_threads(1)
    from core.policies.dqn import DQNPolicy
    from core.types import ACTION_SETS, OBS_FIELDS, Action
    from experiments.harness import episode_seed, make_env

    amb_i, front_i = OBS_FIELDS.index("llm_score_ambiguity"), OBS_FIELDS.index("frontier_count")
    batt_i, dock_i = OBS_FIELDS.index("battery_frac"), OBS_FIELDS.index("energy_to_dock")
    # Rules: "NeverAsk" / "AskWhenClear", optionally "+ideal" (ideal free LLM, as in calibrate_sim.py)
    # and/or "+home<b>m" (RETURN_DOCK once the spare energy is below shield margin + b m of driving).
    sim, home_m, base = dict(world or {}), None, ckpt
    if ckpt.startswith(("NeverAsk", "AskWhenClear")):
        parts = ckpt.split("+")
        base = parts[0]
        for p in parts[1:]:
            if p == "ideal":
                from experiments.calibrate_sim import IDEAL_LLM
                sim = {**sim, **IDEAL_LLM}
            elif p.startswith("home") and p.endswith("m"):
                home_m = float(p[4:-1])
            else:
                raise ValueError(f"unknown rule option {p!r}")
    stateful, diff = None, None
    if ckpt.startswith("baseline:"):  # a team baseline, built as experiments/calibrate_sim.py does
        from core.types import Observation
        from experiments.calibrate_sim import make_policy
        from sim2d.config import Sim2DConfig
        stateful = make_policy(ckpt.split(":", 1)[1], Sim2DConfig.from_dict(sim), battery, 4)
        rule = lambda obs: stateful.act(Observation.from_array(obs))
    elif base == "NeverAsk":
        rule = lambda obs: Action.FOLLOW_PLANNER
    elif base == "AskWhenClear":
        rule = lambda obs: Action.ASK_WAIT if float(obs[amb_i]) < 0.4 else Action.FOLLOW_PLANNER
    else:
        if world is not None:  # version-2 entry: the scoring world must be the training world, or a declared transfer
            meta = torch.load(ckpt, map_location="cpu", weights_only=False)["metadata"]
            diff = world_diff(meta.get("sim"), sim)
            if diff and not transfer:
                raise ValueError(f"{label}: trained in a different world than it is scored in ({diff}); "
                                 "add \"transfer\": true if that is intended")
            if transfer and not diff:
                raise ValueError(f"{label}: marked as a transfer, but its training world equals the scoring world")
            if meta.get("battery_size") not in (None, battery):
                raise ValueError(f"{label}: trained on battery {meta.get('battery_size')!r}, scored on {battery!r}")
        rule = DQNPolicy.from_checkpoint(ckpt, device="cpu").act
    env = make_env("tdgh", n_actions=4, battery_size=battery, sim_overrides=sim or None)
    cfg = env.unwrapped.cfg
    cap = cfg.battery_wh[battery]

    def act_fn(obs):
        if home_m is not None and (float(obs[batt_i]) - float(obs[dock_i])) * cap < \
                cfg.shield_margin_wh + home_m * cfg.drive_wh_per_m:
            return Action.RETURN_DOCK
        return rule(obs)
    actions, asks = ACTION_SETS[4], (Action.ASK_WAIT, Action.ASK_DRIVE)
    succ, rets, calls, ends, spares, spls, whs = [], [], [], {}, [], [], []
    times, outcomes = [], []
    by = {"clear": [0, 0], "weak": [0, 0], "none": [0, 0]}
    per_map_ask = {"clear": [], "weak": [], "none": []}  # per map: [moments, asks] of each clue type
    for i in range(first, first + n_maps):
        obs, _ = env.reset(seed=episode_seed(0, i, split))
        if stateful is not None:
            stateful.reset()
        done, ret, n_calls, wh, secs = False, 0.0, 0, 0.0, 0.0
        ep = {"clear": [0, 0], "weak": [0, 0], "none": [0, 0]}
        while not done:
            act = act_fn(obs)
            amb = float(obs[amb_i])
            if float(obs[front_i]) * 20 >= 1.5:
                b = "clear" if amb < 0.4 else ("weak" if amb < 0.9 else "none")
                by[b][0] += 1
                by[b][1] += act in asks
                ep[b][0] += 1
                ep[b][1] += act in asks
            if act is Action.RETURN_DOCK:
                spares.append((float(obs[batt_i]) - float(obs[dock_i])) * cap)
            obs, r, term, trunc, info = env.step(actions.index(act))
            ret += r
            n_calls += bool(info.get("llm_called"))
            wh += info["energy_wh"]
            secs += info["elapsed_s"]
            done = term or trunc
        succ.append(int(info["outcome"] == "success"))
        opt, drove = info["optimal_path_m"], info["path_length_m"]
        spls.append(succ[-1] * opt / max(drove, opt) if opt > 0 else 0.0)
        whs.append(wh)
        rets.append(ret)
        calls.append(n_calls)
        times.append(secs)
        outcomes.append(info["outcome"])
        for k in per_map_ask:
            per_map_ask[k].append(ep[k])
        ends[info["outcome"]] = ends.get(info["outcome"], 0) + 1
    return {"label": label, "ckpt": ckpt, "battery": battery, "first_map": first, "n_maps": n_maps,
            "success": sum(succ) / n_maps, "per_map_success": succ, "reward": statistics.mean(rets),
            "calls": statistics.mean(calls), "endings": ends, "spl": statistics.mean(spls),
            "energy_wh": statistics.mean(whs),
            "ask_rate": {k: (v[1] / v[0] if v[0] else None) for k, v in by.items()},
            "ask_counts": {k: list(v) for k, v in by.items()},
            "return_spare_median_wh": statistics.median(spares) if spares else None,
            "return_above_margin_share": (sum(s > cfg.shield_margin_wh for s in spares) / len(spares)
                                          if spares else None),
            "n_returns": len(spares),
            "per_map_calls": calls, "per_map_energy_wh": whs, "per_map_time_s": times,
            "per_map_outcome": outcomes, "per_map_spl": spls, "per_map_ask_counts": per_map_ask,
            "time_s": statistics.mean(times),
            "world": world, "scored_sim": sim, "transfer": bool(transfer), "world_diff": diff}


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    n_maps, first, out = int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    split = sys.argv[5] if len(sys.argv) > 5 else "test"
    labels = [s["label"] for s in spec]
    if len(set(labels)) != len(labels):
        raise ValueError("spec labels must be unique")
    import os
    with Pool(int(os.environ.get("EVAL_WORKERS", "14"))) as pool:
        rows = pool.map(run, [(s["label"], s["ckpt"], n_maps, first, split, s.get("battery", "small"),
                               s.get("sim"), bool(s.get("transfer", False)))
                              for s in spec], chunksize=1)
    for r in rows:
        r["split"] = split
    out.write_text(json.dumps(rows), encoding="utf-8")
    for r in rows:
        spare = r["return_spare_median_wh"]
        print(f"{r['label']:34s} success {r['success']:.3f}  reward {r['reward']:5.2f}  calls {r['calls']:.2f}  "
              f"home_empty {r['endings'].get('home_no_object', 0):3d}  shield {r['endings'].get('shield', 0):3d}  "
              f"dead {r['endings'].get('battery_dead', 0):2d}  noclue-ask {r['ask_rate']['none'] or 0:.2f}  "
              f"spare@return {('%.3f' % spare) if spare is not None else '-'}")
