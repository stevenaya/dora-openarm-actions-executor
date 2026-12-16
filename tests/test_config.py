"""Settings come from the `EXECUTOR` environment variable and fail early."""

# ruff: noqa: D103

import json
from unittest.mock import AsyncMock

import pytest

from dora_openarm_actions_executor import config
from dora_openarm_actions_executor import main as executor

DEFAULTS = {
    "arms": ["right", "left"],
    "upsample": True,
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


@pytest.mark.parametrize("environ", [{}, {"EXECUTOR": ""}, {"EXECUTOR": " "}, {"EXECUTOR": "{}"}])
def test_unset_or_empty_gives_defaults(environ):
    assert config.load(environ).model_dump() == DEFAULTS


def test_every_key_is_read_from_the_json_object():
    values = {
        "arms": ["left"],
        "upsample": True,
        "control_hz": 500,
        "mode": "switch",
        "blend_duration_ms": 0,
        "filter_mode": "one-euro",
        "filter_cutoff_hz": 8,
        "filter_q": 0.6,
        "filter_grippers": False,
        "one_euro_min_cutoff_hz": 5,
        "one_euro_beta": 0.5,
        "one_euro_d_cutoff_hz": 2,
        "ewa_alpha": 0.2,
    }
    assert set(values) == set(DEFAULTS)
    settings = config.load({"EXECUTOR": json.dumps(values)})
    assert settings.model_dump() == values
    assert isinstance(settings.control_hz, float)


def test_load_reads_the_process_environment(monkeypatch):
    monkeypatch.setenv("EXECUTOR", '{"filter_mode": "off"}')
    assert config.load().filter_mode == "off"
    monkeypatch.delenv("EXECUTOR")
    assert config.load().filter_mode == "causal"


@pytest.mark.parametrize("name", ["ARMS", "ACTION_FILTER_MODE", "ACTION_EXECUTION_MODE", "ACTION_TIME_SCALE"])
def test_old_per_key_variables_are_not_read(monkeypatch, name):
    monkeypatch.delenv("EXECUTOR", raising=False)
    monkeypatch.setenv(name, "left")
    assert config.load().model_dump() == DEFAULTS


@pytest.mark.parametrize(
    "raw,key",
    [
        ('{"filter_mod": "off"}', "filter_mod"),  # Misspelt key.
        ('{"time_scale": 2.0}', "time_scale"),  # Scaling now happens upstream.
        ('{"filter": true}', "filter"),  # Replaced by filter_mode.
        ('{"control_hz": "250"}', "control_hz"),
        ('{"control_hz": 0}', "control_hz"),
        ('{"control_hz": Infinity}', "control_hz"),
        ('{"upsample": "yes"}', "upsample"),
        ('{"upsample": 1}', "upsample"),
        ('{"arms": "right,left"}', "arms"),
        ('{"arms": ["both"]}', "arms.0"),
        ('{"arms": []}', "arms"),
        ('{"mode": "mix"}', "mode"),
        ('{"blend_duration_ms": -1}', "blend_duration_ms"),
        ('{"filter_mode": true}', "filter_mode"),
        ('{"filter_mode": "none"}', "filter_mode"),
        ('{"filter_cutoff_hz": NaN}', "filter_cutoff_hz"),
        ('{"filter_q": 0}', "filter_q"),
        ('{"filter_grippers": "false"}', "filter_grippers"),
        ('{"one_euro_min_cutoff_hz": 0}', "one_euro_min_cutoff_hz"),
        ('{"one_euro_beta": -1}', "one_euro_beta"),
        ('{"one_euro_d_cutoff_hz": null}', "one_euro_d_cutoff_hz"),
    ],
)
def test_wrong_key_or_type_names_the_variable_and_the_key(raw, key):
    with pytest.raises(config.ConfigError) as error:
        config.load({"EXECUTOR": raw})
    assert f"EXECUTOR.{key}:" in str(error.value)


@pytest.mark.parametrize("raw", ["{", "upsample=true", "[]", '"causal"'])
def test_non_object_values_name_the_variable(raw):
    with pytest.raises(config.ConfigError, match="EXECUTOR"):
        config.load({"EXECUTOR": raw})


def test_biquad_cutoff_must_be_below_half_the_control_rate():
    raw = {"upsample": True, "filter_mode": "causal", "filter_cutoff_hz": 125}
    with pytest.raises(config.ConfigError, match="less than half control_hz"):
        config.load({"EXECUTOR": json.dumps(raw)})
    raw["control_hz"] = 500
    assert config.load({"EXECUTOR": json.dumps(raw)}).filter_cutoff_hz == 125


@pytest.mark.parametrize(
    "raw",
    [
        {"upsample": True, "filter_mode": "one-euro", "filter_cutoff_hz": 999},
        {"upsample": True, "filter_mode": "off", "filter_cutoff_hz": 999},
        {"upsample": False, "filter_mode": "ewa", "filter_cutoff_hz": 999},
    ],
)
def test_cutoff_limit_applies_only_to_the_biquad(raw):
    assert config.load({"EXECUTOR": json.dumps(raw)}).filter_cutoff_hz == 999


def test_main_passes_validated_settings(monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr(executor, "_main_async", run)
    monkeypatch.setattr("sys.argv", ["executor"])
    monkeypatch.setenv("EXECUTOR", '{"upsample": true, "filter_mode": "off"}')
    executor.main()
    (settings,) = run.await_args.args
    assert settings.upsample is True and settings.filter_mode == "off"


def test_main_fails_before_node_start_on_invalid_settings(monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr(executor, "_main_async", run)
    monkeypatch.setattr("sys.argv", ["executor"])
    monkeypatch.setenv("EXECUTOR", '{"filter_mod": "off"}')
    with pytest.raises(SystemExit) as error:
        executor.main()
    assert "EXECUTOR.filter_mod" in str(error.value.code)
    run.assert_not_called()


def test_main_refuses_command_line_arguments(monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr(executor, "_main_async", run)
    monkeypatch.setattr("sys.argv", ["executor", "--upsample"])
    monkeypatch.delenv("EXECUTOR", raising=False)
    with pytest.raises(SystemExit, match="EXECUTOR"):
        executor.main()
    run.assert_not_called()


@pytest.mark.parametrize("filter_mode", ["causal", "one-euro"])
def test_fixed_rate_filters_need_upsampling(filter_mode):
    raw = {"upsample": False, "filter_mode": filter_mode}
    with pytest.raises(config.ConfigError, match="needs upsample; without it use ewa or off"):
        config.load({"EXECUTOR": json.dumps(raw)})
    for allowed in ("ewa", "off"):
        raw["filter_mode"] = allowed
        assert config.load({"EXECUTOR": json.dumps(raw)}).filter_mode == allowed
