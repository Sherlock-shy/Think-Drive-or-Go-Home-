import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--source", type=Path, required=True)
p.add_argument("--initial", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()

source = a.source.resolve()
sys.path.insert(0, str(source))

import numpy as np
import core.policies.baselines as baselines

from core.types import Observation
from experiments.harness import (
    episode_seed, run_episode, summarise
)
from experiments.calibrate_sim import make_policy
from sim2d.config import Sim2DConfig
from sim2d.env import TDGHEnv

assert Path(baselines.__file__).resolve().is_relative_to(source)

# The digest below was recorded on a Windows checkout (CRLF line endings),
# so hash the file with CRLF endings whatever the checkout has.
digest = hashlib.sha256(
    Path(baselines.__file__).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
).hexdigest()

expected = "69F431C21C0F1C0136AE4D834C63B63C5EC8BA481821FA394CF5820F11B6BFCE"
assert digest.lower() == expected.lower()

initial = json.loads(
    (a.initial / "small.json").read_text(encoding="utf-8-sig")
)

assert initial["split"] == "train"

cfg = Sim2DConfig.from_dict(initial["sim"])
assert cfg.shield_enabled

sizes = ["small", "medium", "large"]

policies = [
    "NeverAsk",
    "AlwaysAskWait",
    "PeriodicAsk3",
    "ConfidenceThreshold0.5",
    "HandTunedRule",
    "AlwaysAskDrive",
]

N = 50
BASE_SEED = 0
SPLIT = "test"

test_seeds = [
    episode_seed(BASE_SEED, i, SPLIT)
    for i in range(N)
]

train_seeds = {
    episode_seed(BASE_SEED, i, "train")
    for i in range(20)
}

assert len(set(test_seeds)) == N
assert not set(test_seeds).intersection(train_seeds)

a.out.mkdir(parents=True, exist_ok=False)

manifest = {
    "simulator_commit": "ced19f4425ff374232bad89e5036fea3e26e5d3d",
    "baseline_sha256": digest,
    "split": SPLIT,
    "base_seed": BASE_SEED,
    "episodes_per_group": N,
    "total_episodes": 900,
    "n_actions": 4,
    "battery_sizes": sizes,
    "policies": policies,
    "hand_tuned_margin": 0.15,
    "hand_tuned_threshold": 0.75,
    "ranker": "SimulatedRanker",
    "test_seeds": test_seeds,
    "sim": cfg.to_dict(),
    "python": sys.version,
    "numpy": np.__version__,
}

(a.out / "manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

summaries = {}
map_hashes = {}
completed = 0

with (a.out / "episodes.jsonl").open(
    "w", encoding="utf-8"
) as log:

    for size in sizes:
        for name in policies:

            print(
                f"RUN {size} / {name}",
                flush=True
            )

            env = TDGHEnv(
                cfg,
                n_actions=4,
                battery_size=size
            )

            policy = make_policy(name, cfg, size, 4)

            if name == "HandTunedRule":
                policy.battery_margin = 0.15
                policy.ambiguity_threshold = 0.75

            records = []
            causes = Counter()

            def select(obs):
                action = policy.act(
                    Observation.from_array(obs)
                )
                return env.actions.index(action)

            try:
                for i, seed in enumerate(test_seeds):

                    policy.reset()

                    record = run_episode(
                        env,
                        select,
                        seed=seed,
                        episode=i
                    )

                    map_digest = env.plan.digest()

                    assert map_hashes.setdefault(
                        i, map_digest
                    ) == map_digest, "Scenario mismatch"

                    records.append(record)
                    causes[env.end_cause] += 1

                    row = {
                        **record.to_row(),
                        "policy": name,
                        "battery": size,
                        "split": SPLIT,
                        "map_digest": map_digest,
                        "cause": env.end_cause,
                        "returned_to_dock": bool(env.pos == env.dock),
                        "object_found": bool(env.object_found)
                    }

                    log.write(json.dumps(row) + "\n")
                    log.flush()

                    completed += 1

                    if (i + 1) % 10 == 0:
                        print(
                            f"  {i+1}/{N}, total {completed}/900",
                            flush=True
                        )

                key = f"{size}/{name}"

                summaries[key] = {
                    "summary": summarise(records),
                    "causes": dict(causes)
                }

                (a.out / "summary.json").write_text(
                    json.dumps(summaries, indent=2),
                    encoding="utf-8"
                )

            finally:
                env.close()

assert completed == 900
assert len(summaries) == 18

rows = []

for key, data in summaries.items():
    size, policy = key.split("/")

    row = {
        "battery": size,
        "policy": policy
    }

    row.update({
        k: v for k, v in data["summary"].items()
        if k != "outcomes"
    })

    rows.append(row)

with (a.out / "summary.csv").open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)

print("FINAL EVALUATION COMPLETE", flush=True)
print(f"Total episodes: {completed}", flush=True)
print(f"RESULTS: {a.out.resolve()}", flush=True)
