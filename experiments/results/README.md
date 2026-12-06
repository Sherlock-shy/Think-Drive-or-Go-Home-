# Results: what is in git and how to rebuild it

Everything behind the DQN results in the report lives in three folders here. Git keeps only these, all of which are small:

- the analysis code;
- the run configs;
- the summary outputs and the figures;
- the trained networks that the final tables score.

The training runs themselves stay out of git:
- every other checkpoint;
- each run's `config.json`, `episodes.csv`, `evals.csv` and `summary.json`;
- the logs and the per-episode files;
- four large per-map score files.

The commands below re-make them. Read "Retraining on a fresh clone" first.

| Folder | What it holds | Report |
|---|---|---|
| `sweep_small/` | Small-battery development: sweeps 1 and 2, policy surgery, batches 1 and 2, then the pre-registered final small-battery test on 3,000 fresh maps | small-battery results, and why the first DQN fell short |
| `final_recipe/` | The frozen recipe on every battery size, the battery-blind ablation, 3 actions vs 4, waiting or driving while asking, and figures 1-7 | all battery sizes, ablation, 3 actions, waiting or driving |
| `real_llm_small/` | The small battery retrained with the simulated LLM set to the measured llama3.2:3b numbers, and figure 8 | the measured LLM numbers |
| `real_llm_ml/` | The medium and large batteries retrained the same way, 5 seeds each; the live-LLM DQN's medium and large networks in Gazebo come from it | the measured LLM numbers |
| `gazebo/` | Our 282 Gazebo runs of 4 and 5 December: every run's files, settings and scripts; its own README says how they were made | the Gazebo results |
| `kidnap_return/` | The kidnapped robot on its way home: plain MCL, fixed injection, Augmented MCL (Table 8.3 and our variant) and an informed reset, over 500 paired runs; its own README says how it was made | the kidnapped robot |

Each folder has one run folder per training run (`<name>_seed<k>/`, out of git except the networks listed below) and an `_analysis/` folder with the scripts and their outputs.

`sweep_small/_analysis/reviewers/` holds the scripts of the 26 Nov review of the small-battery results. That review looked at them through three lenses: training dynamics, reward and environment, and statistics.
- Most of these scripts are kept for the record. They use the absolute paths of the PC they ran on.
- One is part of the pipeline: `reviewers/rl_dyn/probe.py` made the value probes that `dev_crossed.py`, figure 5 and the final test's mechanism check use.

Some script comments point to `REPORT_NOTES.md`. These are the authors' research notes and are not in the repo; the plans and results they hold are in the report.

## Setup

- **Python:** 3.12, with numpy 1.26.4, torch 2.5.1 (CPU), gymnasium 1.4.0 and pytest 7.4.4. The figures also need matplotlib 3.10.9. These are the versions the results in `sweep_small/`, `final_recipe/` and `real_llm_small/` were made with. `kidnap_return/` records its own in its `config.json` (numpy 2.5.4).
- **Install first:** install the repo into the environment, `pip install -e .` from the repo root. The scripts import `core`, `sim2d` and `experiments`.
- **Where to run:** every command runs from the repo root, in bash (Git Bash on Windows).
- **Which Python:** the `.sh` scripts take it from `PY`, and use `python` if `PY` is not set. For example: `PY=/path/to/env/bin/python bash experiments/results/final_recipe/_analysis/run_all.sh`.
- **Parallel jobs:** the training scripts run 5 to 15 runs at once (both `run_all.sh` scripts use `xargs -P 14` and `-P 8`; the others start every run in the background). On a smaller machine, run fewer at a time.
- **Memory:** `dev_crossed.py` needs about 1 GB and `mc_check.py` about 3 GB.
- **Platforms:** every result in `sweep_small/`, `final_recipe/` and `real_llm_small/` was made on one Windows PC, where each seed reproduces exactly. On another platform the same network or rule on the same maps does not give exactly the same episodes:
  - On macOS (Apple M2, the versions above), never-ask on test maps 1000-3999 ends differently on 116 of the 3,000 small-battery maps, on 85 of the medium ones and on none of the large ones. Its successes are 1930 against 1940 in the table's run, and 2601 against 2596. The other rules and the networks that were re-scored differ on 3 to 5 % of the small-battery maps, with success rates within 0.7 points of the tables.
  - The cause is the simulated range sensor (`_ray` in `sim2d/sensor.py`). Its four diagonal rays pass exactly through cell corners, so the next column boundary and the next row boundary are equally far, and the last bit of `cos` and `sin` decides which neighbour the ray enters first. That bit depends on the platform's maths library. With the 45 degree ray made to enter the row neighbour first, macOS gives the committed per-map results exactly.
  - Exact reproduction of the tables therefore needs the Windows PC.
- **Paths inside JSON files:** every JSON file here that names checkpoints (the specs, `selection.json` and the per-map score files) was written on Windows, with backslashes. On Linux or macOS, convert them all before running anything:

```
find experiments/results -name '*.json' -exec sed -i.bak 's#\\\\#/#g' {} + && find experiments/results -name '*.json.bak' -delete
```

## Maps, seeds and battery sizes

- Every episode's floor plan comes from `experiments/harness.py:episode_seed(seed, index, split)`, with the splits `train`, `valid` and `test`.
- Training uses the `train` split.
- Checkpoints and the rules' go-home buffers are chosen on one shared valid set: seed 0, `valid` maps 0-299.
- Each final number is scored once, on seed-0 `test` maps that nothing had used before:

| Maps | Used for |
|---|---|
| 1000-3999 | the first final small-battery test, and all battery sizes |
| 4000-6999 | waiting or driving while asking |
| 7000-9999 | the measured LLM numbers |

Any new test needs maps from 10000 on. Development work (sweeps, policy surgery, batch 1 and the review) used maps below 1000, and sometimes other seeds' maps.

Battery sizes: small 1.1 Wh, medium 1.55 Wh, large 2.4 Wh.

The scorer is `sweep_small/_analysis/eval_ckpts.py`:

```
python experiments/results/sweep_small/_analysis/eval_ckpts.py <spec.json> <n_maps> <first_map> <out.json> [split]
```

- **The spec:** a JSON list of entries, each `{"label", "ckpt", "battery"}` plus an optional `"sim"` world. `ckpt` is a checkpoint path or a rule name such as `NeverAsk` or `baseline:AlwaysAskWait`.
- **The reward:** scoring always uses the default reward.
- **Version 2 (30 Nov)** adds a world per entry and more per-map fields. On the old specs, every field that version 1 wrote comes out identical. Version 1 is kept as `eval_ckpts_v1.py`.

## Retraining on a fresh clone

- **The networks in git block retraining at first.** They sit in their run folders, 47 runs in all: `sweep_small/huber10_seed0-7` and `10k_energy_seed0-2`, every `final_recipe` run and every `real_llm_small` run.
  - `experiments/train_dqn.py` refuses an `--out` folder that already holds a run, and exits with code 2.
  - The launch scripts run their jobs in the background, so the refusal shows only in that run's log.
  - To retrain one of these runs, first delete its tracked `.pt` files (`best.pt`, `final.pt`, `checkpoints/*.pt`). Training re-makes them.
- **Check every log after training:** each one should have a `done: <N> episodes` line.
- **Order matters for some scripts.** `eval_sweep.py` scores every `sweep_small/*/final.pt` it finds, and `make_spec.py` picks run folders by name. Run them in the order below, when only the runs made before them exist. Otherwise their outputs will not match git.

## How to rebuild each result

Training runs write to `experiments/results/<folder>/<run name>/`:
- `config.json`, `episodes.csv`, `evals.csv` and `summary.json`;
- `best.pt` and `final.pt`;
- a `checkpoints/episode_XXXXXX.pt` every 500 episodes (every 1,000 in sweeps 1 and 2).

A 20,000-episode run took about 25 minutes with 8 running at once on a 16-thread CPU.

### `sweep_small/`: small-battery development and the first final test

In the order they ran, with `A=experiments/results/sweep_small/_analysis` and `R=experiments/results/sweep_small`:

```
# Sweep 1: {4k, 10k} episodes x {no energy cost, 1 per Wh} x seeds 0-2
bash $A/launch.sh
python $A/eval_sweep.py $R 300 $A/eval_sweep_300.json            # 300 test maps; only the 12 sweep-1 runs may exist in $R
python $A/read_run.py $R/4k_base_seed0                            # "Run 1" in the notes is byte-identical to 4k_base_seed0
python $A/when_ask.py $R/4k_base_seed0/final.pt 100               # when it asks, by clue type
python -m experiments.calibrate_sim --episodes 300 --split test --sizes small --policies NeverAsk AlwaysAskWait PeriodicAsk3 \
  ConfidenceThreshold0.5 HandTunedRule AlwaysAskDrive AskWhenClear AskWhenClear+return AskWhenClear+ideal \
  --json $A/baselines_test300.json > $A/baselines_test300.txt     # the rules on 300 test maps

# Sweep 2: 10k episodes, energy cost 1 per Wh, home without object -4 or shield -2, seeds 0-2
bash $A/launch2.sh
python $A/eval_sweep.py $R 300 $A/eval_sweep_300_round2.json     # only the 18 sweep runs may exist in $R
for r in 10k_energy_seed0 10k_home4_seed0 10k_shield2_seed0 10k_shield2_seed2; do python $A/when_ask.py $R/$r/final.pt 300; done
for r in 10k_energy_seed0 10k_home4_seed0 10k_shield2_seed2 10k_base_seed0; do
  python $A/reviewers/rl_dyn/probe.py $R/$r 300; done             # value probes -> reviewers/rl_dyn/probe_<run>_final.json

# Policy surgery: each network with one habit edited out, test maps 0-499
python $A/policy_surgery.py 500 $A/surgery_500.json $R/10k_energy_seed0/final.pt $R/10k_energy_seed1/final.pt $R/10k_energy_seed2/final.pt \
  $R/10k_base_seed0/final.pt $R/10k_base_seed1/final.pt $R/10k_base_seed2/final.pt NeverAsk AskWhenClear > $A/surgery_500.txt 2>&1
python $A/surgery_stats.py $A/surgery_500.json > $A/surgery_stats_rerun.txt

# Batch 1: 5 configs (in batch1/) x seeds 0-2
bash $A/batch1/launch_batch1.sh
python $A/make_spec.py $A/batch1/spec_dev500.json huber10 huber10_stable reward_x0.1 huber10_no_energy huber10_home4 10k_energy 10k_base 10k_home4 --rules
python $A/eval_ckpts.py $A/batch1/spec_dev500.json 500 0 $A/batch1/eval_dev500.json > $A/batch1/eval_dev500.txt 2>&1
python $A/eval_ckpts.py $A/batch1/spec_commonvalid.json 300 0 $A/batch1/eval_commonvalid300.json valid > $A/batch1/eval_commonvalid300.txt 2>&1
python $A/eval_ckpts.py $A/batch1/spec_csel_dev500.json 500 0 $A/batch1/eval_csel_dev500.json test > $A/batch1/eval_csel_dev500.txt 2>&1
python $A/compare.py $A/batch1/eval_csel_dev500.json "huber10@csel" "10k_energy@csel" "huber10_stable@csel" "huber10@csel" \
  "reward_x0.1@csel" "huber10@csel" "huber10_no_energy@csel" "huber10@csel" "huber10@csel" "NeverAsk" "huber10@csel" "AskWhenClear" \
  "huber10_stable@csel" "NeverAsk" "huber10_stable@csel" "AskWhenClear" "10k_energy@csel" "NeverAsk"   # batch 1's published first (nested) gaps
python $A/compare.py $A/batch1/eval_csel_dev500.json "huber10@csel" "10k_energy@csel" "huber10@csel" "NeverAsk" "huber10@csel" "AskWhenClear" \
  "huber10_no_energy@csel" "huber10@csel" "huber10_stable@csel" "huber10@csel" "reward_x0.1@csel" "huber10@csel" \
  > $A/batch1/compare_rerun.txt                                   # the 27 Nov re-run: other pairs, so within 0.3 points of the published ones
for r in huber10_seed0 huber10_seed2 reward_x0.1_seed1 huber10_no_energy_seed0 huber10_home4_seed2; do
  python $A/reviewers/rl_dyn/probe.py $R/$r 300 final.pt > $A/batch1/probe_$r.txt 2>&1; done

# Batch 2 (the frozen recipe, seeds 3-7) and the final small-battery test
bash $A/batch2/launch_batch2.sh
python $A/eval_ckpts.py $A/batch2/spec_rules_valid.json 300 0 $A/batch2/eval_rules_valid300.json valid   # chose the rules' 0 m go-home buffer
bash $A/batch2/final_test.sh                                     # select on valid maps 0-299, score once on test maps 1000-3999, verdict.txt
for j in 0:020000 1:015500 2:018000 3:011000 4:015000 5:013500 6:010500 7:020000; do s=${j%%:*}; e=${j#*:}
  python $A/reviewers/rl_dyn/probe.py $R/huber10_seed$s 300 checkpoints/episode_$e.pt > $A/batch2/probes/probe_huber10_seed$s.txt 2>&1; done

# Re-analysis, 27-28 Nov
python $A/surgery_energy.py                                       # the surgery again, with energy recorded -> surgery_energy_500.json
python $A/dev_crossed.py > $A/dev_crossed.txt                     # the development intervals with the crossed bootstrap
```

Notes on this folder:
- **Batch 2 reuses batch 1's seeds.** Training is deterministic for each seed, so batch 2 reuses seeds 0-2 from batch 1's `huber10` arm.
- **`probe.py` overwrites its JSON.** Besides its printout, it rewrites `reviewers/rl_dyn/probe_<run>_<checkpoint>.json` next to itself.
- **Kept as files, with no script:** some specs were written by inline code and are kept as they are: `batch1/spec_commonvalid.json`, `batch1/spec_csel_dev500.json`, `batch2/spec_rules_valid.json`, `batch2/spec_smoke.json` and `batch2/spec_baselines_check.json`. The same goes for the batch 1 configs and the four sweep configs.
- **Two optional checks** of the new scorer:
  - `eval_ckpts.py` on `batch2/spec_smoke.json` with 20 valid maps from 0;
  - `eval_ckpts.py` on `batch2/spec_baselines_check.json` with 300 test maps from 0.
- **`calib_user.json` and `calib_user.txt`** are a check of the sim code on 100 valid episodes: `python -m experiments.calibrate_sim --episodes 100 --split valid --sizes small large --json $A/calib_user.json > $A/calib_user.txt`.

### `final_recipe/`: all battery sizes, the ablation and 3 actions

```
bash experiments/results/final_recipe/_analysis/run_all.sh       # the 28 runs in jobs.txt: medium/large full, small/medium/large blind, small 3 actions
bash experiments/results/final_recipe/_analysis/final_eval.sh    # select on valid maps 0-299, score once on test maps 1000-3999, verdict_all.txt
```

The small-battery full DQN in these tables is batch 2's (`sweep_small/huber10_seed0-7`), so `sweep_small/` has to be rebuilt first.

After `final_eval.sh`, with `FR=experiments/results/final_recipe/_analysis`:

```
python $FR/verdict_crossed.py $FR/eval_fresh3000.json > $FR/verdict_crossed.txt   # the paired gaps with the crossed bootstrap (the published intervals)
python $FR/ask_types.py $FR/eval_fresh3000.json 3000 1000 > $FR/ask_types.txt     # replays the 18 selected networks: ask-and-wait vs ask-while-driving
python $FR/wait_drive_test.py check $FR/eval_fresh3000.json > $FR/wait_drive_check.txt         # checks the replay reproduces the scoring file
python $FR/wait_drive_test.py run $FR/eval_fresh3000.json 3000 4000 $FR/wait_drive_4000.jsonl # waiting or driving while asking: 81 jobs on test maps 4000-6999
python $FR/wait_drive_stats.py $FR/wait_drive_4000.jsonl > $FR/wait_drive_stats.txt          # its statistics (wait_drive_stats_v1.py is the first, nested version)
python $FR/agreement.py $FR/wait_drive_4000.jsonl > $FR/agreement.txt                        # LLM-planner agreement per call (added 1 Dec, descriptive)
python $FR/mc_check.py > $FR/mc_check.txt                                         # the main and the wait-or-drive verdicts again at 100,000 replicates
python $FR/plots.py                                                               # figures 1-7 in figures/
```

`plots.py` writes figures 1-3 first. Figure 4 reads the `evals.csv` of `sweep_small/huber10_seed0-7` and `10k_energy_seed0-2`, so without those runs it skips figure 4, says so, and goes on to figures 5-7.

`handtuned_29nov/` re-scores Kun's tuned HandTunedRule from PR #31 (margin 0.15, threshold 0.75) on test maps 1000-3999.
- `scripts/run_jobs.py <checkout> <out.jsonl> <jobset> [workers]` runs on any checkout, and sets the rule's margin and threshold itself.
- `scripts/analyse.py <dir>` and `scripts/extra.py <dir>` need:
  - `<dir>/out/{train1000,test50,valid100,test300,fresh}.jsonl`, made with `run_jobs.py`;
  - PR #31's `baseline-train-initial` and `baseline-train-tuning` zips, from `docs/baseline_evaluation/data/` at `8d55277`, extracted into `<dir>/data/initial/` and `<dir>/data/tuning/`.
- The per-episode files (`out/*.jsonl`) are not in git, so the tuned rule's numbers can be recomputed only by running `run_jobs.py` again.

The HandTunedRule rows in every table use the rule's old defaults: margin 0.05 and threshold 0.5. PR #31 (merged 2 Dec) changed the defaults in `core/policies/baselines.py` to margin 0.15 and threshold 0.75, so re-scoring now gives the tuned rule. To re-make the rows as they are, set `HandTunedRule.battery_margin = 0.05` and `HandTunedRule.ambiguity_threshold = 0.5` before scoring.

### `real_llm_small/`: the measured LLM numbers

```
bash experiments/results/real_llm_small/_analysis/run_all.sh     # 8 runs, cfg_real_llm.json, seeds 0-7
bash experiments/results/real_llm_small/_analysis/final_eval.sh  # select in the measured world, score once on test maps 7000-9999, verdict_real.txt
python experiments/results/real_llm_small/_analysis/posthoc_real.py experiments/results/real_llm_small/_analysis/eval_fresh3000.json \
  > experiments/results/real_llm_small/_analysis/posthoc_real.txt
python experiments/results/real_llm_small/_analysis/plot_real.py          # figure 8
```

- **`cfg_real_llm.json`** is the frozen recipe plus five LLM settings:
  - `llm_latency_base_s` 0.49;
  - `llm_latency_per_frontier_s` 0.095;
  - `llm_latency_jitter` 0.193;
  - `llm_call_wh` 0.003206;
  - `acc_clear` 0.506.
- **Where the settings come from:** llama3.2:3b's recorded answers. `sim_overrides.json` and `recording_summary.json` were made by the `record_llm analyse` command on the `llm-sim2d-recording` branch at `937e11f`.
- **The energy per call was not measured.** `llm_call_wh` assumes 15 W times the mean latency.
- **Waiting and driving are the same action here.** With these latencies (under 1 s) the robot covers less than one 0.5 m cell while the answer is pending, so in sim2d ask-while-driving does exactly what ask-and-wait does (`_lead_drive` in `sim2d/env.py`). The last line of `verdict_real.txt` checks this map by map. In Gazebo the two still differ, because the robot really moves while it waits.
- **One battery size.** This folder has the small battery only; `real_llm_ml/` below has the medium and large batteries.
- **Post hoc only:** `posthoc_real.txt` holds comparisons added after the one-time results were seen, so they are descriptive only.
- **Its first selection** is kept in `first_pick/`. It ran before the 30 Nov pre-scoring amendment and chose the same checkpoints and buffers; its spec lacks the `acc|` and `cost|` AskWhenClear rows.

### `real_llm_ml/`: the measured LLM numbers on the medium and large batteries

```
bash experiments/results/real_llm_ml/_analysis/run_night.sh   # 5 runs per size, select on the shared-valid maps, score once on test maps 7000-9999: table_ml.txt
```

- The same five LLM settings as `real_llm_small/`, on the medium and large batteries, seeds 0-4.
- `selection.txt` lists each run's selected checkpoint and, for each size, the network used in Gazebo.
- `run_night.sh` is copied as it ran on the Windows PC that trained the networks, with that PC's folder paths replaced by `<scratch>` and `<conda-env>`, so it does not run elsewhere as it is.

## The trained networks in git

Git holds the 99 checkpoints (8.5 MB) that the three one-time scoring specs point at, at their original paths:
- `final_recipe/_analysis/spec_fresh.json`;
- `sweep_small/_analysis/batch2/spec_fresh.json`;
- `real_llm_small/_analysis/spec_fresh.json`;
- `real_llm_ml/_analysis/spec_test.json` (10 more checkpoints, added with the Gazebo runs).

So every final table can be re-scored without training again. The development tables, such as the policy surgery and batch 1, need networks that are not in git.

| Runs | Files |
|---|---|
| `sweep_small/huber10_seed0-7` (frozen recipe, small battery) | selected checkpoint, `final.pt` and `best.pt` of each |
| `sweep_small/10k_energy_seed0-2` (old recipe) | `final.pt` |
| `final_recipe/{medium,large}_full_seed0-4`, `{small,medium,large}_blind_seed0-4`, `small_3a_seed0-2` | selected checkpoint and `final.pt` of each |
| `real_llm_small/small_real_seed0-7` | selected checkpoint and `final.pt` of each |
| `real_llm_ml/{medium,large}_real_seed0-4` | selected checkpoint and `final.pt` of each |

**The selection:**
- Each run's selected checkpoint is listed in its folder's `selection.txt` (`batch2/selection.txt` for `huber10`).
- For `sweep_small` and `final_recipe`, the selection itself re-runs from the scores in git:
  - `python experiments/results/sweep_small/_analysis/batch2/select_batch2.py pick experiments/results/sweep_small/_analysis/batch2/eval_valid_sel300.json /tmp/spec_fresh.json`
  - `python experiments/results/final_recipe/_analysis/select_final.py pick experiments/results/final_recipe/_analysis/eval_valid300.json /tmp/spec_fresh.json`

  Each prints its `selection.txt`, convergence included.
- Two things need every checkpoint from episode 10,500 on, which is not in git: re-making those shared-valid scores, and re-running the `real_llm_small` selection (its `eval_valid300.json` is not in git).

**In Gazebo:** `ros2_ws/src/tdgh_ros/launch/tdgh_nodes.launch.py` loads a network with `policy:=dqn checkpoint:=<path>`. With the stand-in LLM, our Gazebo runs use the networks below, one per battery size. Each is the full-input network with the highest shared-valid success, with ties going to the later checkpoint, then to the lower seed:

| Battery | Checkpoint | Shared-valid success |
|---|---|---|
| small | `experiments/results/sweep_small/huber10_seed3/checkpoints/episode_011000.pt` | 0.723 |
| medium | `experiments/results/final_recipe/medium_full_seed4/checkpoints/episode_017500.pt` | 0.897 |
| large | `experiments/results/final_recipe/large_full_seed1/checkpoints/episode_019500.pt` | 1.000 |

With the live llama3.2:3b on the small battery, they use `experiments/results/real_llm_small/small_real_seed2/checkpoints/episode_012500.pt`, with `llm_latency_base_s: 0.49` and `llm_latency_per_frontier_s: 0.095` in `tdgh.yaml`. On the medium and large batteries, they use `experiments/results/real_llm_ml/medium_real_seed3/checkpoints/episode_018500.pt` and `experiments/results/real_llm_ml/large_real_seed3/checkpoints/episode_020000.pt`. Our 282 Gazebo runs with all of these: [gazebo/README.md](gazebo/README.md).

These networks know only sim2d's battery and inputs:
- **Battery:** `ros2_ws/src/tdgh_ros/config/tdgh.yaml` has sim2d's small battery: a capacity of 1.1 Wh, 0.01 Wh/m driving, 4 W idle and a 0.15 Wh shield margin. For the other two sizes, set `capacity_wh` to 1.55 or 2.4.
- **LLM calls:** a call costs 0.05 Wh in the sim (placeholder LLM). In Gazebo, an answer costs the energy that `llm_node` reports for it (live: measured latency x 15 W), or `llm_call_wh` (0.0032 Wh) with the stub.
- **Clue score:** `mission_node` computes it as sim2d does (`core.features.score_ambiguity` of the frontiers shown to the LLM, from the objects seen near each one).

## Not in git

- **The other checkpoints, and each run's `config.json`, `episodes.csv`, `evals.csv` and `summary.json`.** Re-make them with the launch scripts above. `make_spec.py` also needs `evals.csv` and `summary.json`.
- **Logs** (`_analysis/**/logs/`, `*.log`).
- **Per-episode files** (`*.jsonl`).
- **Six per-map score files over 1 MB.** They are needed only to re-run the statistics.
  - `real_llm_ml/_analysis/eval_test3000.json` (3.7 MB) is what `table_ml.py` reads. Its networks are in git, so it can be re-made from git alone: `python experiments/results/sweep_small/_analysis/eval_ckpts.py experiments/results/real_llm_ml/_analysis/spec_test.json 3000 7000 experiments/results/real_llm_ml/_analysis/eval_test3000.json test`.
  - `real_llm_ml/_analysis/eval_valid300.json` (3.3 MB) was the input to the selection. Re-making it needs the checkpoints in `spec_valid.json`, which are not in git (`run_night.sh`).
  - `real_llm_small/_analysis/eval_fresh3000.json` (13 MB) is all that `verdict_real.py` and `plot_real.py` need. It can be re-made from git alone, because its networks are in git: `python experiments/results/sweep_small/_analysis/eval_ckpts.py experiments/results/real_llm_small/_analysis/spec_fresh.json 3000 7000 experiments/results/real_llm_small/_analysis/eval_fresh3000.json test`.
  - `real_llm_small/_analysis/eval_valid300.json` (4.8 MB) was the input to the selection. `posthoc_real.py` reads it too, together with each run's `checkpoints/episode_020000.pt`. Neither is in git, so `posthoc_real.py` needs `run_all.sh`, then `final_eval.sh`.
  - `sweep_small/_analysis/surgery_500.json` and `surgery_energy_500.json` (2.4 and 3.1 MB) are needed by `surgery_stats.py`, `dev_crossed.py` and `reviewers/stats/surgery_asis.py`. Re-making them needs sweep 1's `10k_base` and `10k_energy` networks: run `launch.sh`, then `policy_surgery.py` and `surgery_energy.py`.
- **`sweep_small/_analysis/reviewers/workflow_result.json`**, the review's raw output.

## Changes made when these files were added to git

The 9 `.sh` scripts were made runnable from any clone. Before, each one started with a `cd` to the repo on the PC that ran it, and called that PC's Python. Now:
- each one moves to the repo root from its own location, and takes the Python from `PY`;
- the six training scripts (`launch.sh`, `launch2.sh`, `batch1/launch_batch1.sh`, `batch2/launch_batch2.sh` and both `run_all.sh`) also create their `logs/` folder;
- both `run_all.sh` scripts now print each run's real exit code. Before, they always printed 0.

Three scripts used a temporary folder outside the repo:
- `sweep_small/_analysis/launch.sh` and `launch2.sh` used it for their configs and logs. They now use `sweep_small/_analysis/`, which holds the same four configs, byte for byte.
- `sweep_small/_analysis/reviewers/stats/vs_safe_rule.py` read its two inputs from it. It now reads the identical copies next to it, and its output is unchanged.

Nothing else was changed. Every other file is exactly as it ran.
