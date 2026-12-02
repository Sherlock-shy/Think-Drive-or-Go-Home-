"""Policy surgery again, recording each episode's energy and no-clue asks (added 27 Nov, extended 28 Nov).

The first run (policy_surgery.py -> surgery_500.json) saved outcome, cause, reward, calls and edits, but not the
energy used. Its reward is the default reward, which has no energy cost. The 10k + energy cost networks were
trained with an energy cost of 1 per Wh, so their own training reward is the default reward minus the energy used
(sim2d/logic.py finish_step adds step_reward(info["energy_wh"], ...) on every step).

28 Nov: also counts noclue_asks, the asks the network itself chooses at no-clue moments (2+ frontiers, ambiguity
>= 0.9), counted before any edit. In the as_is variant that is how often the unedited network makes them. The
"edits" of no_noclue_asks overstate it: a blocked ask can be tried again at the next decision point.

Same networks, variants, maps and code path as policy_surgery.py: its make_policy and VARIANTS are imported, and
the episode loop is copied with three small additions (two counters and their output keys), none of which changes
an action. The runs must therefore reproduce surgery_500.json exactly, and the energy of the 27 Nov run of this
script if its output exists. The script checks every episode and exits with an error, writing nothing, if any
differs. It also checks that in the no_noclue_asks variant every blocked ask was counted (noclue_asks == edits).

python experiments/results/sweep_small/_analysis/surgery_energy.py   (from the repo root, tdgh env)
-> surgery_energy_500.json: the DQN rows of surgery_500.json, each episode with energy_wh and noclue_asks added
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from policy_surgery import VARIANTS, make_policy  # noqa: E402

RULES = ("NeverAsk", "AskWhenClear")


def run(job):
    name, variant, n_eps = job
    import torch
    torch.set_num_threads(1)
    from core.types import ACTION_SETS, OBS_FIELDS, Action
    from experiments.harness import episode_seed, make_env

    act_fn, meta = make_policy(name)
    size = meta["battery_size"] if meta else "small"
    env = make_env("tdgh", n_actions=4, battery_size=size)  # default world and reward
    cfg = env.unwrapped.cfg
    cap, margin, per_m = cfg.battery_wh[size], cfg.shield_margin_wh, cfg.drive_wh_per_m
    actions = ACTION_SETS[4]
    mask_noclue, mask_return, buffer_m = VARIANTS[variant]
    amb_i, front_i = OBS_FIELDS.index("llm_score_ambiguity"), OBS_FIELDS.index("frontier_count")
    batt_i, dock_i = OBS_FIELDS.index("battery_frac"), OBS_FIELDS.index("energy_to_dock")
    asks = (Action.ASK_WAIT, Action.ASK_DRIVE)
    episodes = []
    for i in range(n_eps):
        obs, _ = env.reset(seed=episode_seed(0, i, "test"))
        done, ret, calls, edits, wh, tried = False, 0.0, 0, 0, 0.0, 0
        while not done:
            act = act_fn(obs)
            two_plus = float(obs[front_i]) * 20 >= 1.5
            tried += act in asks and two_plus and float(obs[amb_i]) >= 0.9  # added: counted before any edit
            if mask_noclue and act in asks and two_plus and float(obs[amb_i]) >= 0.9:
                act, edits = Action.FOLLOW_PLANNER, edits + 1
            if mask_return and act is Action.RETURN_DOCK:
                act, edits = Action.FOLLOW_PLANNER, edits + 1
            if buffer_m is not None:
                spare_wh = (float(obs[batt_i]) - float(obs[dock_i])) * cap
                if spare_wh < margin + buffer_m * per_m:
                    act = Action.RETURN_DOCK
            obs, r, term, trunc, info = env.step(actions.index(act))
            ret += r
            calls += bool(info.get("llm_called"))
            wh += float(info["energy_wh"])  # added: per-step energy, summed
            done = term or trunc
        episodes.append({"outcome": info["outcome"], "cause": env.unwrapped.end_cause,
                         "reward": ret, "calls": calls, "edits": edits, "energy_wh": wh, "noclue_asks": tried})
    return {"policy": name, "variant": variant, "episodes": episodes}


if __name__ == "__main__":
    t0 = time.perf_counter()
    old = json.load(open(HERE / "surgery_500.json", encoding="utf-8"))
    jobs = [(r["policy"], r["variant"], len(r["episodes"])) for r in old if r["policy"] not in RULES]
    with Pool(14) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    first = {(r["policy"], r["variant"]): r["episodes"] for r in old}
    out = HERE / "surgery_energy_500.json"
    before = {(r["policy"], r["variant"]): r["episodes"] for r in json.load(open(out, encoding="utf-8"))} \
        if out.exists() else {}
    differ = energy_differ = uncounted = 0
    for r in rows:
        key = (r["policy"], r["variant"])
        for a, b in zip(r["episodes"], first[key], strict=True):
            same = all(a[k] == b[k] for k in ("outcome", "cause", "calls", "edits")) and a["reward"] == b["reward"]
            differ += not same
            if r["variant"] == "no_noclue_asks":
                uncounted += a["noclue_asks"] != a["edits"]
        if key in before:
            energy_differ += sum(a["energy_wh"] != b["energy_wh"]
                                 for a, b in zip(r["episodes"], before[key], strict=True))
    n_eps = sum(len(r["episodes"]) for r in rows)
    print(f"{len(rows)} jobs, {n_eps} episodes, {time.perf_counter() - t0:.0f} s; "
          f"episodes that differ from surgery_500.json: {differ}; energy differing from the earlier run of this "
          f"script: {energy_differ}{'' if before else ' (no earlier run)'}; no_noclue_asks episodes where "
          f"noclue_asks != edits: {uncounted}")
    if differ or energy_differ or uncounted:
        sys.exit("not reproduced: nothing written")
    out.write_text(json.dumps(rows), encoding="utf-8")
    print("wrote surgery_energy_500.json")
