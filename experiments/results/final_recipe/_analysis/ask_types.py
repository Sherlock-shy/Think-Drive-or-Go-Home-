"""Which kind of LLM call does the DQN make at each battery size: ASK_WAIT (stop and wait for the answer)
or ASK_DRIVE (keep driving while the LLM thinks)? Counts only calls that really happened (info["llm_called"]),
so a shield override or a one-frontier moment is not counted.

Run from the repo root:
  python experiments/results/final_recipe/_analysis/ask_types.py <eval_fresh.json> <n_maps> <first_map>
It takes the selected checkpoints ("<size>_full_seed<k>@sel") from the one-time scoring file and plays them
on the same maps (seed 0, test split) with the default world, as eval_ckpts.py does. On the same maps the
call totals must equal the scoring file's "calls"; the script checks that.
"""
import json
import os
import statistics as st
import sys
from multiprocessing import Pool


def run(job):
    label, ckpt, battery, n_maps, first = job
    import torch
    torch.set_num_threads(1)
    from core.policies.dqn import DQNPolicy
    from core.types import ACTION_SETS, Action
    from experiments.harness import episode_seed, make_env

    policy = DQNPolicy.from_checkpoint(ckpt, device="cpu")
    env = make_env("tdgh", n_actions=4, battery_size=battery)
    actions = ACTION_SETS[4]
    wait = drive = decisions = 0
    for i in range(first, first + n_maps):
        obs, _ = env.reset(seed=episode_seed(0, i, "test"))
        done = False
        while not done:
            act = policy.act(obs)
            obs, _, term, trunc, info = env.step(actions.index(act))
            decisions += 1
            if info["llm_called"]:
                wait += act is Action.ASK_WAIT
                drive += act is Action.ASK_DRIVE
            done = term or trunc
    return {"label": label, "battery": battery, "wait": wait / n_maps, "drive": drive / n_maps,
            "decisions": decisions / n_maps}


if __name__ == "__main__":
    rows = json.load(open(sys.argv[1], encoding="utf-8"))
    n_maps, first = int(sys.argv[2]), int(sys.argv[3])
    scored = {r["label"]: r for r in rows}
    jobs = [(r["label"], r["ckpt"], r["battery"], n_maps, first) for r in rows
            if "_full_seed" in r["label"] and r["label"].endswith("@sel")]
    with Pool(int(os.environ.get("EVAL_WORKERS", "14"))) as pool:
        out = pool.map(run, jobs, chunksize=1)
    same_maps = all(scored[o["label"]]["n_maps"] == n_maps and scored[o["label"]]["first_map"] == first for o in out)
    print(f"{len(out)} selected checkpoints, maps {first}-{first + n_maps - 1} (seed 0, test split)")
    for o in out:
        check = ""
        if same_maps:
            gap = o["wait"] + o["drive"] - scored[o["label"]]["calls"]
            check = "  (matches the scoring file)" if abs(gap) < 1e-9 else f"  (MISMATCH {gap:+.4f})"
        print(f"  {o['label']:26s} wait {o['wait']:.3f}  drive {o['drive']:.3f}  decisions {o['decisions']:.1f}{check}")
    print("\nper battery size, mean over seeds (calls per episode):")
    for size in ("small", "medium", "large"):
        mine = [o for o in out if o["battery"] == size]
        if not mine:
            continue
        calls = [o["wait"] + o["drive"] for o in mine]
        share = [o["wait"] / c for o, c in zip(mine, calls) if c > 0]
        aaw = scored.get(f"{size}:AlwaysAskWait", {}).get("calls")
        ask = {k: st.mean(scored[o["label"]]["ask_rate"][k] or 0 for o in mine) for k in ("clear", "weak", "none")}
        print(f"  {size:6s} ({len(mine)} seeds): all calls {st.mean(calls):.2f}, ask-and-wait {st.mean(o['wait'] for o in mine):.2f}, "
              f"ask-while-driving {st.mean(o['drive'] for o in mine):.2f}; share that waits {st.mean(share):.0%} "
              f"(seeds {min(share):.0%}-{max(share):.0%}); decisions per episode {st.mean(o['decisions'] for o in mine):.1f}; "
              f"asks at clear clues {ask['clear']:.0%}, weak {ask['weak']:.0%}, no clue {ask['none']:.1%}; "
              f"AlwaysAskWait makes {aaw if aaw is None else round(aaw, 2)} calls")
