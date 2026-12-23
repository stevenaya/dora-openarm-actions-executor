"""Shared handoff tests, without a robot or Dora daemon."""
# ruff: noqa: D103

import asyncio
import json
import time

import numpy as np
import pyarrow as pa
import pytest

from dora_openarm_actions_executor.main import (
    BiquadLowpass,
    _main_executor,
    _zero_phase_commands,
)
from dora_openarm_actions_executor.trajectory import Chunk, TrajectoryScheduler, _upsample_trajectory


def event(values=(0, 1, 2), **metadata):
    return {
        "value": pa.array(
            [[float(value)] * 16 for value in values], type=pa.list_(pa.float32())
        ),
        "metadata": {"interval": 100, "chunk_id": "new", **metadata},
    }


@pytest.mark.parametrize("mode", ["blend", "switch"])
@pytest.mark.parametrize("timed", [False, True])
def test_same_control_grid_for_both_handoff_modes(mode, timed):
    scheduler = TrajectoryScheduler()
    old = Chunk.from_event(event((0, 1, 2, 3, 4), chunk_id="old"))
    scheduler.adopt(old, 1000, 50, mode, 100, True)
    scheduler.cursor = 3
    metadata = {"action_origin_timestamp_ns": 1050} if timed else {"timestamp": 10**18}
    new = Chunk.from_event(event((11, 21, 31), **metadata))
    assert new.start_ns == (1050 if timed else 0)
    scheduler.submit(new)
    assert scheduler.take(1150) == (new, None)
    scheduler.adopt(new, 1150, 50, mode, 100, True)
    result = scheduler.active.positions[:, 0]
    if mode == "blend":
        np.testing.assert_allclose(
            result[:3], [1.5, 14 if timed else 9, 31 if timed else 21]
        )
        assert scheduler.blended_chunk_id == "old"
    else:
        assert result[0] == (21 if timed else 11)
        assert scheduler.blend_steps == 0 and scheduler.blended_chunk_id is None


@pytest.mark.parametrize("mode", ["blend", "switch"])
@pytest.mark.parametrize("lateness_ns", [0, 12_000_000])
def test_takeover_between_action_knots_resamples_without_replaying_prefix(mode, lateness_ns):
    scheduler = TrajectoryScheduler()
    origin, interval = 1_800_000_000_000_000_001, 33_333_333
    full = np.arange(8, dtype=np.float64) * interval / 1e9
    scheduler.adopt(
        Chunk.from_event(event(full, interval=interval, chunk_id="old")),
        origin, 4_000_000, mode, None, True,
    )
    new = Chunk.from_event(event(
        full[2:6], interval=interval, action_origin_timestamp_ns=origin,
        action_window_start=2, takeover_timestamp_ns=origin + 85_000_000,
        max_lateness_ns=50_000_000, based_on_chunk_id="old",
    ))
    assert new.start_ns == origin + 2 * interval
    assert scheduler.submit(new) is None
    assert scheduler.take(new.takeover_ns - 1) == (None, None)
    now = new.takeover_ns + lateness_ns
    assert scheduler.take(now) == (new, None)
    scheduler.adopt(new, now, 4_000_000, mode, None, True)
    assert scheduler.active.start_ns == scheduler.next_timestamp_ns == now
    np.testing.assert_allclose(scheduler.active.positions[0], (now - origin) / 1e9, atol=1e-7)
    assert scheduler.active.positions[0, 0] > new.positions[0, 0]
    assert scheduler.active.positions[0, 0] < new.positions[1, 0]


def test_optional_references_early_late_and_expired_leave_old_trajectory_active():
    scheduler = TrajectoryScheduler()
    scheduler.clear({"episode_attempt_id": "a"})
    old = Chunk.from_event(event(chunk_id="old"))
    scheduler.adopt(old, 1000, 50, "switch", None, True)
    new = Chunk.from_event(
        event(
            takeover_timestamp_ns=1100,
            based_on_chunk_id="old",
            max_lateness_ns=20,
            episode_attempt_id="a",
        )
    )
    assert scheduler.submit(new) is None
    assert scheduler.take(1099) == (None, None)
    assert scheduler.take(1115) == (new, None)
    scheduler.submit(new)
    assert scheduler.take(1121)[1] == "late beyond tolerance"
    expired = Chunk.from_event(event((1, 2), action_origin_timestamp_ns=1000))
    scheduler.submit(expired)
    assert scheduler.take(1200)[1] == "selected window expired"
    assert scheduler.active.metadata["chunk_id"] == "old" and scheduler.cursor == 0
    assert (
        scheduler.submit(Chunk.from_event(event(based_on_chunk_id="stale")))
        == "execution plan changed"
    )
    assert scheduler.submit(Chunk.from_event(event(episode_attempt_id="b", based_on_chunk_id=""))) is None
    new, reason = scheduler.take(1200)
    assert reason is None and new.metadata["reset"]
    scheduler.adopt(new, 1200, 50, "blend", None, True)
    assert scheduler.attempt_id == "b" and scheduler.blend_steps == 0
    scheduler.clear({"episode_attempt_id": "c"})
    assert scheduler.active is scheduler.pending is None
    assert scheduler.submit(Chunk.from_event(event(episode_attempt_id="b", reset=True))) == "episode changed"


def test_blend_uses_raw_trajectory():
    scheduler = TrajectoryScheduler()
    old = Chunk.from_event(event((0, 1, 2, 3, 4), chunk_id="old"))
    scheduler.adopt(old, 1000, 50, "blend", 100, True)
    scheduler.cursor = 3
    scheduler.adopt(Chunk.from_event(event((5, 6, 7))), 1150, 50, "blend", 100, True)
    assert (
        scheduler.active.positions[0, 0] == 1.5
    )  # Raw old point, not its filtered preview.
    scheduler.adopt(
        Chunk.from_event(event((9, 10), reset=True)), 1160, 50, "blend", 100, True
    )
    assert scheduler.active.positions[0, 0] == 9 and scheduler.blend_steps == 0


@pytest.mark.parametrize("mode", ["switch", "blend"])
def test_cursor_handoff_waits_for_progress_and_does_not_catch_up(mode):
    scheduler = TrajectoryScheduler()
    old = Chunk.from_event(event(range(10), interval=20, chunk_id="old", execution_clock="cursor"))
    scheduler.adopt(old, 1000, 10, mode, None, True)
    scheduler.advance(1000)
    scheduler.advance(1010)
    assert scheduler.cursor == 2
    new = Chunk.from_event(event(
        (4, 5, 6, 7), interval=20, action_window_start=3,
        based_on_chunk_id="old", execution_clock="cursor",
        reference_origin_ns=20, reference_takeover_ns=80, max_lateness_ns=20,
    ))
    assert scheduler.submit(new) is None
    assert scheduler.take(5000) == (None, None)  # Wall time cannot advance the plan.
    scheduler.advance(5000)
    assert scheduler.next_timestamp_ns == 5010  # No burst of overdue targets.
    for t in range(5010, 5060, 10):
        scheduler.advance(t)
    assert scheduler.cursor == 8
    assert scheduler.take(5059) == (None, None)
    assert scheduler.take(5060) == (new, None)
    scheduler.adopt(new, 5060, 10, mode, None, True)
    assert scheduler.active.positions[0, 0] == 4
    scheduler.advance(5060)
    assert scheduler.next_timestamp_ns == 5070


def test_cursor_lateness_and_exhausted_reference_do_not_deadlock():
    scheduler = TrajectoryScheduler()
    scheduler.adopt(Chunk.from_event(event(range(10), interval=20, chunk_id="old",
                                           execution_clock="cursor")), 1000, 10, "switch", None, True)
    new = Chunk.from_event(event((4, 5, 6), interval=20, action_window_start=3,
                                based_on_chunk_id="old", execution_clock="cursor",
                                reference_origin_ns=20, reference_takeover_ns=80, max_lateness_ns=20))
    for i in range(12):
        scheduler.advance(1000 + i * 10)
    scheduler.submit(new)
    assert scheduler.take(1200)[1] == "progress late beyond tolerance"
    while scheduler.cursor < len(scheduler.active.positions):
        scheduler.advance(1200)
    new.metadata["reference_takeover_ns"] = 10_000
    scheduler.submit(new)
    assert scheduler.take(20_000)[1] == "reference plan exhausted"
    assert scheduler.pending is None and scheduler.active.metadata["chunk_id"] == "old"
    new.metadata.update(reference_takeover_ns=80, inference_started_timestamp_ns=1000)
    scheduler.cursor = 2  # A paused cursor must not keep a stale result alive forever.
    scheduler.submit(new)
    assert scheduler.take(1081)[1] == "cursor result expired"
    assert scheduler.pending is None


@pytest.mark.parametrize("mode", ["blend", "switch"])
@pytest.mark.parametrize("timed", [False, True])
def test_executor_handoff_feedback_and_stop(mode, timed, monkeypatch, capsys):
    monkeypatch.setenv("ACTION_HANDOFF_DIAGNOSTICS", "true")
    async def run():
        actions, commands = asyncio.Queue(maxsize=1), asyncio.Queue()
        done = asyncio.Event()
        plans, sent = [], []
        target = None
        queued = False

        class Node:
            def send_output(self, name, value, metadata):
                nonlocal queued, target
                if name == "execution_plan":
                    plan = value[0].as_py()
                    if plan is None:
                        return
                    plans.append(plan)
                    assert "inference_started_timestamp_ns" not in plan
                elif name == "move_position_right":
                    sent.append((metadata, value[0].as_py()["qpos"]))
                    if not queued:
                        queued = True
                        target = time.time_ns() + 25_000_000 if timed else 0
                        extra = (
                            {
                                "action_origin_timestamp_ns": target,
                                "based_on_chunk_id": "first",
                            }
                            if timed
                            else {}
                        )
                        actions.put_nowait(
                            event(
                                (1,) * 20,
                                interval=10_000_000,
                                chunk_id="second",
                                **extra,
                            )
                        )
                    if metadata.get("chunk_id") == "second" and sent[-1][1][0] >= 0.999:
                        commands.put_nowait(
                            {"value": pa.array(["stop"]), "metadata": {}}
                        )
                        done.set()

        commands.put_nowait({"value": pa.array(["start"]), "metadata": {}})
        task = asyncio.create_task(
            _main_executor(
                Node(),
                actions,
                commands,
                ["right", "left"],
                True,
                False,
                250,
                12,
                mode=mode,
            )
        )
        try:
            await asyncio.sleep(0)
            extra = {"based_on_chunk_id": ""} if timed else {}
            actions.put_nowait(
                event((0,) * 20, interval=10_000_000, chunk_id="first", **extra)
            )
            await asyncio.wait_for(done.wait(), 2)
            await asyncio.sleep(0.01)
            second = [(meta, pos) for meta, pos in sent if meta["chunk_id"] == "second"]
            assert second[0][1][0] == (0 if mode == "blend" else 1)
            assert ("blended_chunk_id" in second[0][0]) == (mode == "blend")
            if timed:
                assert len(plans) == 2 and second[0][0]["timestamp"] >= target
                assert plans[1]["positions"][0][0] == (0 if mode == "blend" else 1)
                assert sum(meta["chunk_id"] == "first" for meta, _ in sent) >= 2
            else:
                assert not plans  # Legacy streams need no execution_plan output.
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    rows = [json.loads(line.removeprefix("executor_handoff "))
            for line in capsys.readouterr().out.splitlines() if line.startswith("executor_handoff ")]
    assert len(rows) == 1
    row = rows[0]
    assert row["chunk_id"] == "second" and row["old_chunk_id"] == "first"
    assert 0 < row["old_cursor"] < row["old_steps"]
    assert row["old_next_target_timestamp_ns"] - row["old_last_target_timestamp_ns"] == 4_000_000
    assert row["next_point_lateness_ms"] == (
        row["handoff_timestamp_ns"] - row["old_next_target_timestamp_ns"]
    ) / 1e6
    assert row["raw_jump_rad"] == row["output_jump_rad"] == (0 if mode == "blend" else 1)
    assert row["command_gap_ms"] >= 0


def test_stop_clears_a_future_handoff():
    async def run():
        actions, commands = asyncio.Queue(maxsize=1), asyncio.Queue()
        started, stopped = asyncio.Event(), asyncio.Event()
        ids = []

        class Node:
            def send_output(self, name, value, metadata):
                if name == "execution_plan":
                    if value[0].as_py() is None:
                        stopped.set()
                    else:
                        started.set()
                elif name == "move_position_right":
                    ids.append(metadata["chunk_id"])

        commands.put_nowait({"value": pa.array(["start"]), "metadata": {}})
        task = asyncio.create_task(
            _main_executor(
                Node(),
                actions,
                commands,
                ["right"],
                True,
                False,
                250,
                None,
                mode="switch",
            )
        )
        try:
            await asyncio.sleep(0)
            actions.put_nowait(
                event(
                    (0,) * 20, interval=10_000_000, chunk_id="old", based_on_chunk_id=""
                )
            )
            await asyncio.wait_for(started.wait(), 1)
            actions.put_nowait(
                event(
                    (1,) * 20,
                    interval=10_000_000,
                    based_on_chunk_id="old",
                    takeover_timestamp_ns=time.time_ns() + 10_000_000_000,
                )
            )
            await asyncio.sleep(0.01)
            commands.put_nowait({"value": pa.array(["stop"]), "metadata": {}})
            await asyncio.wait_for(stopped.wait(), 1)
            assert set(ids) == {"old"}
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_zero_phase_has_no_interior_phase_shift_or_repeated_filtering():
    lowpass = BiquadLowpass(250, 15)
    t = np.arange(400) / 250
    positions = np.sin(2 * np.pi * 2 * t)[:, None].astype(np.float32)
    original = positions.copy()
    expected = _zero_phase_commands(positions, lowpass, [])
    parts = []
    for start in range(0, 250, 50):
        future = _zero_phase_commands(positions[start:], lowpass,
                                      list(positions[max(0, start - 50):start]))
        parts.append(future[:50])
    np.testing.assert_allclose(np.concatenate(parts), expected[:250], atol=2e-6)
    np.testing.assert_array_equal(positions, original)
    assert lowpass.x1 is lowpass.y1 is None
    correlations = [np.corrcoef(expected[60:340,0],positions[60+s:340+s,0])[0,1] for s in range(-10,11)]
    assert np.argmax(correlations) == 10
    for count in (1, 2):
        np.testing.assert_allclose(_zero_phase_commands(np.ones((count,16)),lowpass,[]),1)


@pytest.mark.parametrize("filter_mode", ["causal", "zero-phase", "one-euro"])
@pytest.mark.parametrize("filter_grippers", [True, False])
@pytest.mark.parametrize("arms", [["right"], ["left"], ["right", "left"]])
def test_feedback_stays_raw_while_final_output_is_filtered(filter_mode, filter_grippers, arms):
    from dora_openarm_actions_executor.main import OneEuroLowpass

    async def run():
        actions, commands = asyncio.Queue(maxsize=1), asyncio.Queue()
        done, plans = asyncio.Event(), []
        sent = {side: [] for side in arms}

        class Node:
            def send_output(self, name, value, metadata):
                if name == "execution_plan":
                    plans.append(value[0].as_py())
                elif name.startswith("move_position_"):
                    side = name.removeprefix("move_position_")
                    sent[side].append(value[0].as_py()["qpos"])
                    if side == arms[0] and len(sent[side]) == 8:
                        done.set()

        commands.put_nowait({"value": pa.array(["start"]), "metadata": {}})
        task = asyncio.create_task(_main_executor(Node(), actions, commands, arms,
            True, True, 250, None, mode="switch", filter_mode=filter_mode,
            filter_cutoff_hz=8, filter_q=0.6,
            one_euro_min_cutoff_hz=5, one_euro_beta=0.5, one_euro_d_cutoff_hz=1,
            filter_grippers=filter_grippers))
        try:
            await asyncio.sleep(0)
            incoming = event((0, 1, 1, 0, 0), interval=33_333_333, reset=True,
                             based_on_chunk_id="", cutoff_hz=80)
            incoming["value"] = pa.array(
                [row[:8 * len(arms)] for row in incoming["value"].to_pylist()],
                type=pa.list_(pa.float32()),
            )
            actions.put_nowait(incoming)
            await asyncio.wait_for(done.wait(), 2)
            raw = _upsample_trajectory(Chunk.from_event(incoming).positions,33_333_333,4_000_000)
            np.testing.assert_array_equal(plans[0]["positions"],raw)
            output = np.concatenate([sent[side] for side in arms], axis=1)
            assert not np.allclose(output[:,0],raw[:len(output),0])
            reference = (OneEuroLowpass(250, min_cutoff=5, beta=0.5, d_cutoff=1)
                         if filter_mode == "one-euro" else BiquadLowpass(250, 8, Q=0.6))
            expected = (
                _zero_phase_commands(raw, reference, [])[:len(output)]
                if filter_mode == "zero-phase"
                else np.asarray([reference.step(point) for point in raw[:len(output)]])
            )
            if not filter_grippers:
                expected[:, 7::8] = raw[:len(output), 7::8]
                np.testing.assert_array_equal(output[:, 7::8], raw[:len(output), 7::8])
            np.testing.assert_allclose(output, expected, atol=1e-6)
        finally:
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)

    asyncio.run(run())


def test_task_switch_clears_pending_old_chunk_without_arm_restart(capsys):
    async def run():
        actions, commands = asyncio.Queue(maxsize=1), asyncio.Queue()
        first, accepted, restarted, next_accepted = (asyncio.Event() for _ in range(4))
        outputs, plans = [], []

        class Node:
            def send_output(self, name, value, metadata):
                if name == "execution_plan":
                    plans.append((value[0].as_py(), metadata))
                    if value[0].as_py() is None and metadata.get("episode_attempt_id") == "c":
                        restarted.set()
                elif name == "move_position_right":
                    outputs.append(metadata["chunk_id"])
                    {"a": first, "b": accepted, "c": next_accepted}[metadata["chunk_id"]].set()

        commands.put_nowait({"id": "command", "value": pa.array(["start"]),
                             "metadata": {"episode_attempt_id": "a"}})
        task = asyncio.create_task(_main_executor(Node(), actions, commands, ["right"],
            True, False, 250, None, mode="blend"))
        try:
            await asyncio.sleep(0)
            actions.put_nowait(event((0,)*100, interval=10_000_000, chunk_id="a",
                                    based_on_chunk_id="", reset=True, episode_attempt_id="a"))
            await asyncio.wait_for(first.wait(), 1)
            actions.put_nowait(event(chunk_id="old-pending", based_on_chunk_id="a",
                                    episode_attempt_id="a", takeover_timestamp_ns=time.time_ns()+40_000_000))
            await asyncio.sleep(.01)
            actions.put_nowait(event((1,)*20, interval=10_000_000, chunk_id="b",
                                    based_on_chunk_id="", episode_attempt_id="b",
                                    takeover_timestamp_ns=time.time_ns()+150_000_000))
            await asyncio.sleep(.06)
            assert set(outputs) == {"a"}  # Keep the active plan, never adopt old pending work.
            await asyncio.wait_for(accepted.wait(), 1)
            assert set(outputs) == {"a", "b"}
            assert plans[-1][0]["chunk_id"] == "b" and plans[-1][1]["episode_attempt_id"] == "b"
            assert plans[-1][0]["positions"][0][0] == 1  # New task is reset, not blended with A.
            commands.put_nowait({"value": pa.array(["start"]), "metadata": {"episode_attempt_id": "c"}})
            await asyncio.wait_for(restarted.wait(), 1)
            count = len(outputs)
            actions.put_nowait(event(chunk_id="old-late", based_on_chunk_id="", reset=True,
                                    episode_attempt_id="b"))
            await asyncio.sleep(.01)
            assert len(outputs) == count
            actions.put_nowait(event((2,)*20, interval=10_000_000, chunk_id="c",
                                    based_on_chunk_id="", reset=True, episode_attempt_id="c"))
            await asyncio.wait_for(next_accepted.wait(), 1)
            assert plans[-1][0]["chunk_id"] == "c" and plans[-1][1]["episode_attempt_id"] == "c"
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
    assert "old-late: episode changed" in capsys.readouterr().out
