# Rule-Based Baseline Evaluation (Issue #8)

## Objective

Evaluate six rule-based policies for deciding when a robot
should follow its planner, query an LLM, continue driving
during a query, or return to the charging dock.

## Policies

- NeverAsk
- AlwaysAskWait
- PeriodicAsk3
- ConfidenceThreshold0.5
- HandTunedRule
- AlwaysAskDrive

## Experimental Protocol

The experiments used a pinned 2D simulator snapshot:

ced19f4425ff374232bad89e5036fea3e26e5d3d

The initial comparison included 360 training episodes.
An additional 480 training episodes were used for parameter
search, with the original candidate results reused.

The selected HandTunedRule parameters were:

- Battery margin: 0.15
- Ambiguity threshold: 0.75

These parameters were frozen before test evaluation.

The final evaluation consisted of six policies, three
battery capacities and 50 test scenarios, giving 900 episodes.

Battery capacities were 1.10, 1.55 and 2.40 Wh.

All policies used the four-action space, simulated LLM
ranking and an enabled safety shield.

## Main Results

| Policy | Success (%) | Mean return | Dock return (%) |
|---|---:|---:|---:|
| NeverAsk | 87.33 | 8.100 | 87.33 |
| PeriodicAsk3 | 73.33 | 5.967 | 73.33 |
| AlwaysAskDrive | 68.67 | 5.100 | 68.67 |
| AlwaysAskWait | 63.33 | 4.333 | 63.33 |
| ConfidenceThreshold0.5 | 58.00 | 3.500 | 58.00 |
| HandTunedRule | 57.33 | 5.247 | 99.33 |

NeverAsk achieved the highest task success rate and mean
return under the evaluated simulator configuration.

HandTunedRule achieved the highest dock return rate,
with zero observed shield interventions, but a lower
task success rate.

These results demonstrate a trade-off between task
completion and prioritising return to the dock.

## Figures

### Task Success Rate

![Success rate](figures/01_success_by_battery.png)

### Mean Return

![Mean return](figures/02_mean_return.png)

### Dock Return Rate

![Dock return](figures/03_dock_return.png)

### Energy Consumption

![Energy](figures/04_energy.png)

### Mission Duration

![Duration](figures/05_duration.png)

### LLM Calls and Shield Interventions

![Calls and shield](figures/06_calls_and_shield.png)

### Training Parameter Search

![Parameter search](figures/07_training_search.png)

## Statistical Analysis

Confidence intervals were estimated using 20,000 bootstrap
resamples. Scenario-level resampling preserves the matched
battery configurations for aggregate estimates.

Detailed estimates are provided in:

tables/test_metrics_bootstrap.csv

## Implementation Verification

The updated baseline implementation passed all 29 tests
in tests/test_baselines.py, including parameter and
decision-boundary tests.

## Limitations

- LLM latency and energy costs are simulated.
- The results are specific to the pinned simulator
  version and experimental configuration.
- Complete map-level independence between training and
  test scenarios has not been established.
- Shorter mission duration does not necessarily indicate
  better performance because failed missions may end early.
- Zero observed shield interventions does not establish
  a general safety guarantee.
- No formal paired significance test is reported here.
- These results do not replace ROS 2 or Gazebo validation.

## Reproducibility

The training, evaluation and plotting scripts are provided
in the experiments directory.

The original simulator snapshot and experimental inputs
must be preserved to reproduce the reported results.

The simulator runs use the pinned snapshot `ced19f4` as
`--source`, not the current tree: the scripts check a hash
of that snapshot's `core/policies/baselines.py`, and the
tuned parameters were written into the file afterwards.
From the repository root, in bash:

```bash
mkdir -p baseline_rerun/src baseline_rerun/initial baseline_rerun/tuning baseline_rerun/final
git archive ced19f4 | tar -x -C baseline_rerun/src
unzip -q docs/baseline_evaluation/data/baseline-train-initial-20261127-114753.zip -d baseline_rerun/initial
unzip -q docs/baseline_evaluation/data/baseline-train-tuning-20261127-115709.zip -d baseline_rerun/tuning
unzip -q docs/baseline_evaluation/data/baseline-test-final-20261127-120655.zip -d baseline_rerun/final

# figures and tables from the archived episodes
python experiments/plot_baseline_evaluation.py --final baseline_rerun/final --train baseline_rerun/tuning --out baseline_rerun/plots

# the training-only search and the final 900 test episodes, run again
python experiments/tune_baseline_train.py --source baseline_rerun/src --initial baseline_rerun/initial --out baseline_rerun/tune_again
python experiments/run_baseline_final_eval.py --source baseline_rerun/src --initial baseline_rerun/initial --out baseline_rerun/eval_again
```

The archived runs were made on Windows with Python 3.11.9
and numpy 2.4.6 (`manifest.json` in each zip). On macOS the
same commands build the same 900 maps, but 321 of the 900
episodes differ in some field and 59 in their outcome, and
the success rates move by up to 2.7 percentage points (for
example NeverAsk 88.67 % instead of 87.33 %). The simulated
range sensor (`sim2d/sensor.py`) decides ties on its
diagonal rays by the last bit of `cos` and `sin`, which
differs between platforms. NeverAsk stays the best rule on
success and mean return, and HandTunedRule keeps its
99.33 % dock return rate.
