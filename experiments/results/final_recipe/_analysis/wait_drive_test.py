"""Does it matter whether the DQN waits or keeps driving while the LLM answers? Policy surgery at test time.

Plan, measures and decision rules: REPORT_NOTES.md, section 4, "Does waiting or driving while asking matter?"
(written before any results). Run from the repo root:

  python experiments/results/final_recipe/_analysis/wait_drive_test.py check <eval_fresh.json>
      plays every selected network as trained, plus AskWhenClear (wait) and NeverAsk, on test maps 1000-1099 and
      compares per-map success with the scoring file (which used maps 1000-3999). Any difference is a bug here.
  python experiments/results/final_recipe/_analysis/wait_drive_test.py run <eval_fresh.json> <n_maps> <first_map> <out.jsonl>
      every selected network ("<size>_full_seed<k>@sel") played 4 ways (trained, wait, drive, flip), and per battery
      size the rules NeverAsk, AskWhenClear-wait and AskWhenClear-drive. One JSON line per finished job, so a
      stopped run resumes: jobs already in out.jsonl are skipped.

Default world and reward, seed 0, test split, as eval_ckpts.py. Per job and map: success, ending, time, energy,
SPL, wasted metres, and the calls that really happened, by kind (wait / drive) and whether the LLM agreed.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

VARIANTS = ("trained", "wait", "drive", "flip")
RULES = ("NeverAsk", "AskWhenClear-wait", "AskWhenClear-drive")


def play(job):
    key, ckpt, battery, variant, n_maps, first = job
    import torch
    torch.set_num_threads(1)
    from core.policies.dqn import DQNPolicy
    from core.types import ACTION_SETS, OBS_FIELDS, Action
    from experiments.harness import episode_seed, make_env

    W, D, F = Action.ASK_WAIT, Action.ASK_DRIVE, Action.FOLLOW_PLANNER
    amb_i = OBS_FIELDS.index("llm_score_ambiguity")
    if ckpt == "rule":
        ask = {"AskWhenClear-wait": W, "AskWhenClear-drive": D}.get(variant)
        if ask is None and variant != "NeverAsk":
            raise ValueError(f"unknown rule {variant!r}")
        choose = (lambda obs: F) if ask is None else (lambda obs: ask if float(obs[amb_i]) < 0.4 else F)
        send = lambda a: a
    else:
        choose = DQNPolicy.from_checkpoint(ckpt, device="cpu").act
        send = {"trained": lambda a: a,
                "wait": lambda a: W if a is D else a,
                "drive": lambda a: D if a is W else a,
                "flip": lambda a: D if a is W else (W if a is D else a)}[variant]
    env = make_env("tdgh", n_actions=4, battery_size=battery)
    actions = ACTION_SETS[4]
    cols = {k: [] for k in ("success", "ending", "time_s", "energy_wh", "spl", "wasted_m",
                            "calls_wait", "calls_drive", "agreed_wait", "agreed_drive")}
    for i in range(first, first + n_maps):
        obs, _ = env.reset(seed=episode_seed(0, i, "test"))
        done, t, wh, wasted = False, 0.0, 0.0, 0.0
        n = {"calls_wait": 0, "calls_drive": 0, "agreed_wait": 0, "agreed_drive": 0}
        while not done:
            act = send(choose(obs))
            obs, _, term, trunc, info = env.step(actions.index(act))
            t += info["elapsed_s"]
            wh += info["energy_wh"]
            wasted += info["wasted_distance_m"]
            if info["llm_called"]:  # the call really happened: no shield override, at least 2 frontiers
                kind = "wait" if act is W else "drive"
                n["calls_" + kind] += 1
                n["agreed_" + kind] += bool(info["llm_agreed"])
            done = term or trunc
        end = getattr(info["outcome"], "value", info["outcome"])
        ok = int(end == "success")
        opt, drove = info["optimal_path_m"], info["path_length_m"]
        cols["success"].append(ok)
        cols["ending"].append(str(end))
        cols["time_s"].append(round(t, 3))
        cols["energy_wh"].append(round(wh, 5))
        cols["spl"].append(round(ok * opt / max(drove, opt), 5) if opt > 0 else 0.0)
        cols["wasted_m"].append(round(wasted, 3))
        for k, v in n.items():
            cols[k].append(v)
    return {"key": key, "battery": battery, "variant": variant, "ckpt": ckpt, "first_map": first,
            "n_maps": n_maps, **cols}


def selected(scoring):
    return [(r["label"].split("@")[0], r["ckpt"], r["battery"]) for r in scoring
            if "_full_seed" in r["label"] and r["label"].endswith("@sel")]


if __name__ == "__main__":
    mode, scoring = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8"))
    nets = selected(scoring)
    workers = int(os.environ.get("EVAL_WORKERS", "14"))
    t0 = time.time()
    if mode == "check":
        ref = {r["label"]: r for r in scoring}
        jobs = [(f"{name}@sel", ckpt, b, "trained", 100, 1000) for name, ckpt, b in nets]
        for size in ("small", "medium", "large"):
            jobs += [(f"{size}:AskWhenClear", "rule", size, "AskWhenClear-wait", 100, 1000),
                     (f"{size}:NeverAsk", "rule", size, "NeverAsk", 100, 1000)]
        with Pool(workers) as pool:
            out = pool.map(play, jobs, chunksize=1)
        bad = 0
        for o in out:
            r = ref[o["key"]]
            if r["first_map"] != 1000:
                raise SystemExit(f"{o['key']}: the scoring file starts at map {r['first_map']}, not 1000")
            same = o["success"] == r["per_map_success"][:100]
            bad += not same
            print(f"  {o['key']:24s} {'same' if same else 'DIFFERENT'} "
                  f"({sum(o['success'])}/100 here, {sum(r['per_map_success'][:100])}/100 in the scoring file)")
        print(f"{len(out) - bad}/{len(out)} reproduce the scoring file exactly; {time.time() - t0:.0f} s")
        sys.exit(1 if bad else 0)

    n_maps, first, out_path = int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
    jobs = [(name, ckpt, b, v, n_maps, first) for name, ckpt, b in nets for v in VARIANTS]
    for size in ("small", "medium", "large"):
        jobs += [(f"{size}:{rule}", "rule", size, rule, n_maps, first) for rule in RULES]
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["n_maps"] == n_maps and r["first_map"] == first:
                    done.add((r["key"], r["variant"]))
    todo = [j for j in jobs if (j[0], j[3]) not in done]
    print(f"{len(jobs)} jobs, {len(done)} already done, {len(todo)} to run; maps {first}-{first + n_maps - 1}",
          flush=True)
    with Pool(workers) as pool, open(out_path, "a", encoding="utf-8") as f:
        for k, r in enumerate(pool.imap_unordered(play, todo, chunksize=1), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"  [{k}/{len(todo)}] {r['key']} {r['variant']}: success {sum(r['success']) / r['n_maps']:.3f} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"all done in {(time.time() - t0) / 60:.1f} min", flush=True)
