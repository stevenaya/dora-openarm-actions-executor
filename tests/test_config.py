"""Settings come from the `EXECUTOR` environment variable and fail early."""

# ruff: noqa: D103

import json
from unittest.mock import AsyncMock

import pytest

from dora_openarm_actions_executor import config
from dora_openarm_actions_executor import main as executor


def load(**raw):
    return config.load({"EXECUTOR": json.dumps(raw)})


def test_settings_are_the_defaults_overridden_by_the_json_object():
    defaults = {
        "arms": ["right", "left"],
        "control_hz": 250.0,
        "mode": "blend",
        "blend_duration_ms": None,
        "filter_mode": "causal",
        "filter_cutoff_hz": 15.0,
        "filter_q": 0.5,
        "filter_grippers": True,
        "one_euro_min_cutoff_hz": 1.0,
        "one_euro_beta": 0.0,
        "one_euro_d_cutoff_hz": 1.0,
        "ewa_alpha": 0.5,
    }
    assert (
        config.load({}).model_dump()
        == config.load({"EXECUTOR": ""}).model_dump()
        == defaults
    )
    values = {
        "arms": ["left"],
        "control_hz": 500.0,
        "mode": "switch",
        "blend_duration_ms": 0.0,
        "filter_mode": "one-euro",
        "filter_cutoff_hz": 8.0,
        "filter_q": 0.6,
        "filter_grippers": False,
        "one_euro_min_cutoff_hz": 5.0,
        "one_euro_beta": 0.5,
        "one_euro_d_cutoff_hz": 2.0,
        "ewa_alpha": 0.2,
    }
    assert set(values) == set(defaults)
    assert load(**values).model_dump() == values


def test_bad_settings_stop_the_node_before_it_starts(monkeypatch):
    # An unknown key is an error that names it, not a silently ignored setting.
    run = AsyncMock()
    monkeypatch.setattr(executor, "_main_async", run)
    monkeypatch.setattr("sys.argv", ["executor"])
    monkeypatch.setenv("EXECUTOR", '{"upsample": true}')
    with pytest.raises(SystemExit, match="EXECUTOR.upsample"):
        executor.main()
    run.assert_not_called()
    # causal and one-euro are designed for a fixed rate; without one only ewa and off remain.
    for filter_mode in ("causal", "one-euro"):
        with pytest.raises(config.ConfigError, match="needs control_hz"):
            load(control_hz=None, filter_mode=filter_mode)
    for filter_mode in ("ewa", "off"):
        assert load(control_hz=None, filter_mode=filter_mode).control_hz is None
    # An arm named twice matches no chunk: every one would be rejected.
    with pytest.raises(config.ConfigError, match="once each"):
        load(arms=["right", "right"])
    # The biquad cutoff has to stay below half the command rate.
    with pytest.raises(config.ConfigError, match="less than half control_hz"):
        load(filter_cutoff_hz=125)
    assert load(filter_cutoff_hz=125, control_hz=500)
