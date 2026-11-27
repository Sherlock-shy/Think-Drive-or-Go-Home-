"""Tests for experiments/kidnapping.py (the kidnapped-robot experiment runner)."""
import csv
import json

import pytest

from experiments.kidnapping import (KIDNAP_STEP, Trial, bootstrap_median, main, mcnemar_exact,
                                    paired_test, run_trial, wilson)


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
    rows = [{"method": m, "pose": "A", "noise": 0.02, "seed": s, "recovered": r}
            for s, (aug, fix) in enumerate([(True, True), (True, False), (False, False)])
            for m, r in (("augmented", aug), ("fixed", fix))]
    assert paired_test(rows) == {"pairs": 3, "only_augmented": 1, "only_fixed": 0,
                                 "p_value": 1.0}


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
    assert "Paired exact McNemar test" in (tmp_path / "summary.md").read_text()
    assert "augmented vs fixed" in capsys.readouterr().out
