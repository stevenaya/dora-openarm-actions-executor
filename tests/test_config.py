"""Settings come from arguments, environment or the experiment file, and fail early."""

# ruff: noqa: D103

import os
from unittest.mock import AsyncMock

import pytest
import yaml

from dora_openarm_actions_executor import config
from dora_openarm_actions_executor import main as executor


@pytest.fixture(autouse=True)
def _no_outside_settings(monkeypatch):
    for name in os.environ:
        if name.startswith("EXECUTOR_") or name in (
            "OPENARM_CONFIG",
            "DORA_NODE_CONFIG",
        ):
            monkeypatch.delenv(name)


def run(monkeypatch, tmp_path, args=(), env=None, experiment=None):
    """Start the executor; return the settings it would run with."""
    started = AsyncMock()
    monkeypatch.setattr(executor, "_main_async", started)
    monkeypatch.setenv("DORA_NODE_CONFIG", "node_id: actions-executor\n")
    if experiment is not None:
        path = tmp_path / "experiment.yaml"
        path.write_text(yaml.safe_dump({"nodes": experiment}))
        monkeypatch.setenv("OPENARM_CONFIG", str(path))
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    executor.main(list(args))
    ((settings,), _) = started.call_args
    return settings


def test_arguments_then_variables_then_the_experiment_file(monkeypatch, tmp_path):
    defaults = config.Settings()
    assert run(monkeypatch, tmp_path) == defaults
    settings = run(
        monkeypatch,
        tmp_path,
        args=["--filter-mode", "ewa"],
        env={"EXECUTOR_FILTER_MODE": "off", "EXECUTOR_CONTROL_HZ": "100"},
        experiment={
            "actions-executor": {
                "arms": ["left"],
                "control_hz": 200.0,
                "mode": "switch",
            },
            "observer": {"arms": ["right"]},
        },
    )
    assert (settings.filter_mode, settings.control_hz) == ("ewa", 100.0)
    assert (settings.arms, settings.mode) == (["left"], "switch")
    assert settings.filter_q == defaults.filter_q


@pytest.mark.parametrize(
    "experiment, message",
    [
        # An unknown key is an error that names it, not a silently ignored setting.
        ({"upsample": True}, "upsample: unknown setting"),
        # causal and one-euro are designed for a fixed rate.
        ({"control_hz": None, "filter_mode": "causal"}, "needs control_hz"),
        ({"control_hz": None, "filter_mode": "one-euro"}, "needs control_hz"),
        ({"control_hz": 250.0, "filter_cutoff_hz": 125.0}, "less than half control_hz"),
        # An arm named twice matches no chunk: every one would be rejected.
        ({"arms": ["right", "right"]}, "once each"),
        ({"control_hz": float("inf")}, "control_hz"),
    ],
)
def test_bad_settings_stop_the_node_before_it_starts(
    monkeypatch, tmp_path, experiment, message
):
    with pytest.raises(SystemExit, match=message):
        run(monkeypatch, tmp_path, experiment={"actions-executor": experiment})
    assert not executor._main_async.called


def test_an_unquoted_off_in_the_experiment_file_is_off(monkeypatch, tmp_path):
    """YAML reads it as false, and the launcher writes that into the run's file."""
    experiment = yaml.safe_load("actions-executor: {filter_mode: off}")
    assert experiment == {"actions-executor": {"filter_mode": False}}
    assert run(monkeypatch, tmp_path, experiment=experiment).filter_mode == "off"


def test_without_a_fixed_rate_ewa_and_off_remain(monkeypatch, tmp_path):
    for filter_mode in ("ewa", "off"):
        settings = run(
            monkeypatch,
            tmp_path,
            args=["--control-hz", "null", "--filter-mode", filter_mode],
        )
        assert settings.control_hz is None
