"""Tests for experiments/kidnapping.py (the kidnapped-robot experiment runner)."""
import csv
import json

import pytest

from experiments import kidnapping
from experiments.kidnapping import (KIDNAP_STEP, NOISES, POSES, Trial, bootstrap_median, main, mcnemar_exact,
                                    paired_test, run_trial, summarise, wilson)


def test_wilson_interval():
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(6, 0) == mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert mcnemar_exact(3, 3) == 1.0


def test_bootstrap_median_of_identical_values_is_that_value():
    assert bootstrap_median([7, 7, 7]) == (7.0, 7.0)


def test_paired_test_counts_only_discordant_runs():
    # one run per seed: the sign test over seeds is the exact McNemar test
    rows = [{"method": m, "pose": "A", "noise": 0.02, "seed": s, "recovered": r}
            for s, (aug, fix) in enumerate([(True, True), (True, False), (False, False)])
            for m, r in (("augmented", aug), ("fixed", fix))]
    assert paired_test(rows) == {"pairs": 3, "seeds": 3, "augmented_better": 1, "fixed_better": 0,
                                 "p_value": 1.0}


def scenario_rows(recovered):
    """Every scenario of each seed: recovered(method, pose, noise, seed) -> bool."""
    return [{"method": m, "pose": p, "noise": n, "seed": s, "recovered": recovered(m, p, n, s),
             "observations_to_recover": 10 + s, "injected_before_kidnap": 0, "injected_after_kidnap": 0}
            for m in kidnapping.METHODS for p in POSES for n in NOISES for s in range(4)]


def test_the_paired_test_takes_the_seed_as_the_unit():
    # The scenarios of a seed share its filter, starting particles and noise draws until the kidnap,
    # so they are not independent runs. Augmented alone recovers in all 6 scenarios of seed 0 and fixed
    # alone in one scenario of seed 1: 6 against 1 over runs, but 1 seed against 1.
    def recovered(method, pose, noise, seed):
        return (method == "augmented" and seed == 0) or (
            method == "fixed" and seed == 1 and (pose, noise) == ("A", NOISES[0]))
    test = paired_test(scenario_rows(recovered))
    assert (test["pairs"], test["seeds"], test["augmented_better"], test["fixed_better"]) == (24, 4, 1, 1)
    assert test["p_value"] == 1.0


def test_the_pooled_rate_interval_takes_the_seed_as_the_unit():
    # augmented recovers in every scenario of seeds 0 and 1 and in none of seeds 2 and 3
    rows = scenario_rows(lambda method, pose, noise, seed: seed < 2)
    summary = {(s["method"], s["pose"], s["noise"]): s for s in summarise(rows)}
    pooled = summary[("augmented", "all", "all")]
    assert pooled["runs"] == 24 and pooled["recovered"] == 12
    # n is the 4 seeds, not the 24 runs
    assert (pooled["rate_ci_low"], pooled["rate_ci_high"]) == pytest.approx(
        tuple(round(v, 3) for v in wilson(2, 4)))
    # one scenario has one run per seed, so its interval is the usual one
    one = summary[("augmented", "A", NOISES[0])]
    assert (one["rate_ci_low"], one["rate_ci_high"]) == pytest.approx(tuple(round(v, 3) for v in wilson(2, 4)))


def test_the_pooled_median_interval_resamples_whole_seeds(monkeypatch):
    calls = []
    monkeypatch.setattr(kidnapping, "cluster_bootstrap_median",
                        lambda groups: calls.append(sorted(len(g) for g in groups)) or (0.0, 1.0))
    summarise(scenario_rows(lambda method, pose, noise, seed: method != "none"))
    # fixed and augmented: one group of 6 runs per seed when pooled, one run per seed in a scenario
    assert calls.count([6] * 4) == 2 and calls.count([1] * 4) == 2 * len(POSES) * len(NOISES)


class RecordingPool:
    """Stands in for ProcessPoolExecutor: records its context and runs the work in this process."""
    contexts = []

    def __init__(self, max_workers=None, mp_context=None):
        RecordingPool.contexts.append(mp_context)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, *iterables, **kwargs):
        return map(fn, *iterables)


def test_workers_are_spawned_not_forked(tmp_path, monkeypatch):
    # fork() copies a process that may already run threads (numpy's, torch's) and can deadlock; spawn is
    # also what macOS uses, so every platform runs the work the same way
    RecordingPool.contexts.clear()
    monkeypatch.setattr(kidnapping, "ProcessPoolExecutor", RecordingPool)
    assert main(["--seeds", "0", "--particles", "100", "--steps", "25", "--workers", "2",
                 "--out", str(tmp_path)]) == 0
    assert len(RecordingPool.contexts) == 1 and RecordingPool.contexts[0].get_start_method() == "spawn"


def test_injection_counts_per_method():
    none = run_trial(Trial("none", "A", 0.02, 0, 300, 30))
    fixed = run_trial(Trial("fixed", "A", 0.02, 0, 300, 30))
    augmented = run_trial(Trial("augmented", "A", 0.02, 0, 300, 30))
    assert none["injected_before_kidnap"] == none["injected_after_kidnap"] == 0
    assert fixed["injected_before_kidnap"] == KIDNAP_STEP * 15  # ceil(5 % of 300) per update
    assert augmented["injected_before_kidnap"] == 0             # nothing while localised
    assert augmented["error_before_kidnap_m"] < 0.1


def test_trials_are_reproducible():
    trial = Trial("augmented", "C", 0.05, 3, 300, 40)
    assert run_trial(trial) == run_trial(trial)


def test_too_few_steps_are_rejected():
    with pytest.raises(ValueError):
        run_trial(Trial("none", "A", 0.02, 0, 100, KIDNAP_STEP))


def test_runs_end_to_end(tmp_path, capsys):
    assert main(["--seeds", "0", "--particles", "200", "--steps", "30",
                 "--out", str(tmp_path)]) == 0
    with open(tmp_path / "trials.csv") as f:
        trials = list(csv.DictReader(f))
    with open(tmp_path / "summary.csv") as f:
        summary = list(csv.DictReader(f))
    assert len(trials) == 3 * 3 * 2  # methods x poses x noise levels, one seed
    assert {s["method"] for s in summary if s["pose"] == "all"} == {"none", "fixed", "augmented"}
    assert json.loads((tmp_path / "config.json").read_text())["particles"] == 200
    assert "Paired exact sign test over seeds" in (tmp_path / "summary.md").read_text()
    assert "augmented vs fixed" in capsys.readouterr().out
