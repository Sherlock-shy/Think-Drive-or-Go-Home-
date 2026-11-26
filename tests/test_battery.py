from dataclasses import FrozenInstanceError

import pytest

from core.battery import BATTERY_PRESETS, Battery, BatteryParams


def params(**overrides):
    values = {
        "capacity_wh": 1.0,
        "drive_wh_per_m": 0.1,
        "idle_w": 3.6,
        "llm_call_wh": 0.05,
    }
    values.update(overrides)
    return BatteryParams(**values)


def test_battery_starts_full_and_zero_usage_is_a_no_op():
    battery = Battery(params())

    battery.drain_drive(0.0)
    battery.drain_idle(0.0)

    assert battery.remaining_wh == pytest.approx(1.0)
    assert battery.fraction == pytest.approx(1.0)
    assert not battery.depleted


def test_all_activity_draws_from_one_battery():
    battery = Battery(params())

    battery.drain_drive(2.0)
    battery.drain_idle(10.0)
    battery.drain_llm_call()

    assert battery.remaining_wh == pytest.approx(0.74)
    assert battery.fraction == pytest.approx(0.74)
    assert not battery.depleted


def test_drive_energy_is_distance_times_rate():
    battery = Battery(params())

    assert battery.drain_drive(2.5) is None
    assert battery.remaining_wh == pytest.approx(0.75)


def test_idle_power_is_converted_from_watt_seconds_to_watt_hours():
    battery = Battery(params())

    assert battery.drain_idle(10.0) is None
    assert battery.remaining_wh == pytest.approx(0.99)


def test_each_llm_call_has_a_fixed_energy_cost():
    battery = Battery(params())

    assert battery.drain_llm_call() is None
    assert battery.remaining_wh == pytest.approx(0.95)


def test_llm_call_uses_the_measured_energy_when_given():
    battery = Battery(params())

    assert battery.drain_llm_call(0.012) is None
    assert battery.remaining_wh == pytest.approx(0.988)


def test_llm_call_without_a_measurement_uses_the_configured_cost():
    battery = Battery(params())

    battery.drain_llm_call(None)
    assert battery.remaining_wh == pytest.approx(0.95)


def test_measured_llm_call_of_zero_energy_costs_nothing():
    # The ranker reports 0 Wh when no query is sent (fewer than two frontiers).
    battery = Battery(params())

    battery.drain_llm_call(0.0)
    assert battery.remaining_wh == pytest.approx(1.0)


@pytest.mark.parametrize("wh", [-0.01, float("nan"), float("inf")])
def test_invalid_measured_llm_energy_does_not_change_charge(wh):
    battery = Battery(params())

    with pytest.raises(ValueError):
        battery.drain_llm_call(wh)

    assert battery.remaining_wh == pytest.approx(1.0)


def test_energy_for_distance_does_not_drain_battery():
    battery = Battery(params())

    assert battery.energy_for_distance(2.5) == pytest.approx(0.25)
    assert battery.remaining_wh == pytest.approx(1.0)


def test_drain_is_clamped_at_zero():
    battery = Battery(params())

    battery.drain_drive(20.0)
    battery.drain_idle(100.0)

    assert battery.remaining_wh == 0.0
    assert battery.fraction == 0.0
    assert battery.depleted


def test_exact_drain_marks_battery_depleted():
    battery = Battery(params())

    battery.drain_drive(10.0)

    assert battery.remaining_wh == 0.0
    assert battery.depleted


@pytest.mark.parametrize("drain_count", [10, 13, 49, 997, 10_000])
def test_repeated_drains_do_not_leave_a_floating_point_residue(drain_count):
    battery = Battery(params(drive_wh_per_m=1.0 / drain_count))

    for _ in range(drain_count):
        battery.drain_drive(1.0)

    assert battery.remaining_wh == 0.0
    assert battery.fraction == 0.0
    assert battery.depleted


@pytest.mark.parametrize("drain_count", [1, 100, 10_000])
def test_small_real_remainder_is_not_mistaken_for_rounding_error(drain_count):
    battery = Battery(
        params(drive_wh_per_m=(1.0 - 5e-13) / drain_count)
    )

    for _ in range(drain_count):
        battery.drain_drive(1.0)

    assert battery.remaining_wh > 0.0
    assert battery.remaining_wh == pytest.approx(5e-13, rel=0.05, abs=0.0)
    assert not battery.depleted


def test_zero_rates_do_not_deplete_a_very_small_battery():
    battery = Battery(
        params(
            capacity_wh=1e-15,
            drive_wh_per_m=0.0,
            idle_w=0.0,
            llm_call_wh=0.0,
        )
    )

    battery.drain_drive(100.0)
    battery.drain_idle(100.0)
    battery.drain_llm_call()

    assert battery.remaining_wh == pytest.approx(1e-15)
    assert battery.fraction == pytest.approx(1.0)
    assert not battery.depleted


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("capacity_wh", 0.0),
        ("capacity_wh", -1.0),
        ("drive_wh_per_m", -0.1),
        ("idle_w", -1.0),
        ("llm_call_wh", -0.1),
        ("capacity_wh", float("inf")),
        ("idle_w", float("nan")),
    ],
)
def test_invalid_parameters_are_rejected(field, value):
    with pytest.raises(ValueError):
        params(**{field: value})


def test_parameters_cannot_change_after_battery_construction():
    battery = Battery(params())

    with pytest.raises(FrozenInstanceError):
        battery.p.capacity_wh = 2.0

    assert battery.remaining_wh == pytest.approx(1.0)
    assert battery.fraction == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("method", "value"),
    [
        ("drain_drive", -1.0),
        ("drain_drive", float("inf")),
        ("drain_idle", -1.0),
        ("drain_idle", float("nan")),
        ("energy_for_distance", -1.0),
    ],
)
def test_invalid_distance_or_time_does_not_change_charge(method, value):
    battery = Battery(params())

    with pytest.raises(ValueError):
        getattr(battery, method)(value)

    assert battery.remaining_wh == pytest.approx(1.0)


def test_evaluation_presets_have_expected_placeholder_values():
    assert set(BATTERY_PRESETS) == {"small", "medium", "large"}
    assert {
        size: preset.capacity_wh for size, preset in BATTERY_PRESETS.items()
    } == {"small": 0.6, "medium": 0.8, "large": 1.2}

    for preset in BATTERY_PRESETS.values():
        assert preset.drive_wh_per_m == pytest.approx(0.01)
        assert preset.idle_w == pytest.approx(4.0)
        assert preset.llm_call_wh == pytest.approx(0.05)
