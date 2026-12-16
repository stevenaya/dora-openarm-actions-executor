"""Chunk parsing, timing and handoff arithmetic, without the executor loop."""

# ruff: noqa: D103

import numpy as np
import pyarrow as pa
import pytest
from scipy.interpolate import PchipInterpolator

from dora_openarm_actions_executor.trajectory import (
    Chunk,
    ChunkError,
    TrajectoryScheduler,
    _blend_trajectories,
    _control_grid,
    _interpolate,
    _policy_rows,
)
from harness import T0, actions


def chunk(values=(0, 1, 2), times=(0, 100, 200), **metadata):
    return Chunk.from_event(actions(values, times, **metadata))


def joint(positions):
    return np.asarray(positions)[:, 0]


# --- input contract ---------------------------------------------------------


def test_untimed_chunk_starts_at_zero_and_is_due_immediately():
    parsed = chunk((5, 6, 7), (0, 30, 100))
    assert not parsed.timed and parsed.takeover_ns == 0
    assert parsed.positions.shape == (3, 16) and parsed.positions.dtype == np.float32
    np.testing.assert_array_equal(parsed.times_ns, [0, 30, 100])
    assert parsed.times_ns.dtype == np.int64


def test_absolute_chunk_keeps_exact_epoch_nanoseconds():
    times = [T0 + 1, T0 + 33_333_334, T0 + 66_666_667]
    parsed = chunk(times=times, takeover_deadline_ns=T0 + 90)
    assert parsed.timed and parsed.deadline_ns == T0 + 90
    assert parsed.times_ns.tolist() == times
    # The chunk may take over from its first row's time on; a deadline does not move that.
    assert parsed.takeover_ns == T0 + 1
    assert chunk(times=times).deadline_ns is None


@pytest.mark.parametrize(
    "times,message",
    [
        (None, "missing row_timestamps_ns"),
        ([0, 100], "2 entries for 3 action rows"),
        ([0, 100, 200, 300], "4 entries for 3 action rows"),
        ([], "0 entries for 3 action rows"),
        ([0, 100, 100], "strictly increasing"),
        ([T0, T0 + 200, T0 + 100], "strictly increasing"),
        ([-1, 100, 200], "must not be negative"),
        ([0.0, 0.1, 0.2], "must be integers"),
        (7, "must be a list"),
    ],
)
def test_invalid_time_points_are_chunk_errors(times, message):
    event = actions((0, 1, 2), (0, 1, 2))
    if times is None:
        del event["metadata"]["row_timestamps_ns"]
    else:
        event["metadata"]["row_timestamps_ns"] = times
    with pytest.raises(ChunkError, match=message):
        Chunk.from_event(event)


def test_deadline_needs_absolute_time_points():
    with pytest.raises(ChunkError, match="requires absolute"):
        chunk(takeover_deadline_ns=T0)


def test_malformed_rows_are_chunk_errors():
    empty = {"value": pa.array([], type=pa.list_(pa.float32())),
             "metadata": {"row_timestamps_ns": []}}
    ragged = {"value": pa.array([[0.0, 1.0], [2.0]], type=pa.list_(pa.float32())),
              "metadata": {"row_timestamps_ns": [0, 1]}}
    flat = {"value": pa.array([0.0, 1.0], type=pa.float32()),
            "metadata": {"row_timestamps_ns": [0, 1]}}
    for event in (empty, ragged, flat):
        with pytest.raises(ChunkError):
            Chunk.from_event(event)


def test_record_only_metadata_does_not_change_timing():
    plain = chunk((0, 1, 2), (0, 100, 300))
    recorded = chunk((0, 1, 2), (0, 100, 300), action_window_start=5, interval=999,
                     execution_interval_ns=7, action_time_scale=3.0)
    for parsed in (plain, recorded):
        scheduler = TrajectoryScheduler()
        scheduler.adopt(parsed, 1000, "switch", None)
        assert scheduler.active.times_ns.tolist() == [1000, 1100, 1300]


# --- resampling -------------------------------------------------------------


def test_pchip_knots_are_the_row_times_not_row_indices():
    positions = np.array([[0.0], [1.0], [3.0]], dtype=np.float32)
    times = np.array([0, 8, 24], dtype=np.int64) * 1_000_000 + T0

    sample_ns, output = _control_grid(times, positions, T0, 4_000_000)

    assert sample_ns.tolist() == [T0 + k * 4_000_000 for k in range(7)]
    np.testing.assert_allclose(output[[0, 2, 6], 0], [0, 1, 3], atol=1e-6)
    reference = PchipInterpolator([0, 0.008, 0.024], [0.0, 1.0, 3.0])
    np.testing.assert_allclose(output[:, 0], reference(np.arange(7) * 0.004), atol=1e-6)
    assert np.all(np.diff(output[:, 0]) > 0)


def test_grid_includes_final_pose_without_extrapolation():
    positions = np.array([[0.0], [0.1], [0.2]], dtype=np.float32)
    times = np.array([0, 33_333_333, 66_666_666], dtype=np.int64)

    sample_ns, output = _control_grid(times, positions, 0, 4_000_000)

    assert len(output) == 18 and sample_ns[-1] == 68_000_000
    np.testing.assert_array_equal(output[[0, -1]], positions[[0, -1]])


def test_grid_skips_the_part_already_in_the_past():
    positions = np.arange(5, dtype=np.float32)[:, None]
    times = T0 + np.arange(5, dtype=np.int64) * 100

    sample_ns, output = _control_grid(times, positions, T0 + 250, 50)

    assert sample_ns.tolist() == [T0 + 250, T0 + 300, T0 + 350, T0 + 400]
    np.testing.assert_allclose(output[:, 0], [2.5, 3, 3.5, 4], atol=1e-6)


def test_interpolation_holds_both_end_poses_and_single_rows():
    positions = np.array([[1.0], [2.0]], dtype=np.float32)
    times = np.array([100, 200], dtype=np.int64)
    np.testing.assert_allclose(_interpolate(times, positions, [0, 100, 150, 200, 999])[:, 0],
                               [1, 1, 1.5, 2, 2])
    np.testing.assert_array_equal(_interpolate(times[:1], positions[:1], [0, 500]), [[1], [1]])


def test_policy_rows_keep_their_own_time_points():
    positions = np.array([[0.0], [1.0], [2.0], [4.0]], dtype=np.float32)
    times = np.array([0, 100, 200, 400], dtype=np.int64) + T0

    # Exactly on a row: that row now, the rest at their own times.
    sample_ns, output = _policy_rows(times, positions, T0)
    assert sample_ns.tolist() == times.tolist()
    np.testing.assert_array_equal(output, positions)
    # Between rows: one interpolated point now, past rows skipped.
    sample_ns, output = _policy_rows(times, positions, T0 + 300)
    assert sample_ns.tolist() == [T0 + 300, T0 + 400]
    np.testing.assert_allclose(output[:, 0], [3, 4], atol=1e-6)
    # Before the first row: hold the first pose until its time.
    sample_ns, output = _policy_rows(times, positions, T0 - 50)
    assert sample_ns.tolist() == [T0 - 50, *times.tolist()]
    np.testing.assert_array_equal(output[:, 0], [0, 0, 1, 2, 4])


# --- blending ---------------------------------------------------------------


def old_trajectory(values, times):
    return Chunk(np.asarray(values, dtype=np.float32)[:, None],
                 np.asarray(times, dtype=np.int64), True, {})


def test_blend_starts_on_the_old_trajectory_and_ends_on_the_new_chunk():
    old = old_trajectory([1, 2, 3], [0, 100, 200])
    sample_ns = np.array([0, 100, 200, 300], dtype=np.int64)
    current = np.array([[10.0], [20.0], [30.0], [40.0]], dtype=np.float32)

    blended, count = _blend_trajectories(old, sample_ns, current)

    np.testing.assert_allclose(blended, [[1.0], [11.0], [30.0], [40.0]])
    assert count == 3
    np.testing.assert_array_equal(current[:, 0], [10, 20, 30, 40])


def test_blend_limits_transition_to_configured_duration():
    old = old_trajectory([1, 2, 3, 4], [0, 100, 200, 300])
    sample_ns = np.array([0, 100, 200, 300], dtype=np.int64)
    current = np.array([[10.0], [20.0], [30.0], [40.0]], dtype=np.float32)

    blended, count = _blend_trajectories(old, sample_ns, current, duration_ns=200)
    np.testing.assert_allclose(blended, [[1.0], [11.0], [30.0], [40.0]])
    assert count == 3
    # A duration between points rounds up to the next new point.
    assert _blend_trajectories(old, sample_ns, current, duration_ns=101)[1] == 3
    assert _blend_trajectories(old, sample_ns, current, duration_ns=0)[1] == 0


def test_blend_reads_the_old_trajectory_by_time_not_by_index():
    # Old: 0.01 per ns. New rows are unequally spaced and off the old grid.
    old = old_trajectory([0, 2, 4, 6], [0, 200, 400, 600])
    sample_ns = np.array([300, 400, 700], dtype=np.int64)
    current = np.full((3, 1), 10.0, dtype=np.float32)

    blended, count = _blend_trajectories(old, sample_ns, current)

    # Weights follow elapsed time (1, 0.75, 0); old values are read at 300 and 400.
    assert count == 3
    np.testing.assert_allclose(blended[:, 0], [3.0, 0.75 * 4 + 0.25 * 10, 10.0], atol=1e-6)


def test_no_blend_once_the_old_trajectory_is_over():
    old = old_trajectory([0, 1], [0, 100])
    sample_ns = np.array([101, 201], dtype=np.int64)
    current = np.full((2, 1), 10.0, dtype=np.float32)
    blended, count = _blend_trajectories(old, sample_ns, current)
    assert count == 0 and blended is current


# --- scheduler --------------------------------------------------------------


@pytest.mark.parametrize("mode", ["blend", "switch"])
@pytest.mark.parametrize("timed", [False, True])
def test_same_control_grid_for_both_handoff_modes(mode, timed):
    scheduler = TrajectoryScheduler()
    old = chunk((0, 1, 2, 3, 4), (0, 100, 200, 300, 400), chunk_id="old")
    scheduler.adopt(old, T0, mode, 100, 50)
    assert scheduler.active.times_ns.tolist() == [T0 + k * 50 for k in range(9)]
    scheduler.cursor = 3
    times = (T0 + 50, T0 + 150, T0 + 250) if timed else (0, 100, 200)
    new = chunk((11, 21, 31), times)
    assert scheduler.submit(new) is None
    assert scheduler.take(T0 + 150) == (new, None)
    scheduler.adopt(new, T0 + 150, mode, 100, 50)
    result = joint(scheduler.active.positions)
    # Timed rows before now are skipped; untimed rows start at now.
    assert scheduler.active.times_ns[0] == T0 + 150
    assert len(result) == (3 if timed else 5)
    if mode == "blend":
        np.testing.assert_allclose(
            result[:3], [1.5, 14 if timed else 9, 31 if timed else 21], atol=1e-5
        )
        assert scheduler.blended_chunk_id == "old" and scheduler.blend_steps == 3
        assert scheduler.blend_duration_ns == 100
        # Policy time points of the new chunk inside [now, now + 100].
        assert scheduler.blend_policy_points == 2
    else:
        # The plan leaves the old one at its position (1.5 at 150) for the next row.
        np.testing.assert_allclose(result[[0, 2]], [1.5, 31 if timed else 21], atol=1e-5)
        assert 1.5 < result[1] < result[2]
        assert scheduler.blend_steps == 0 and scheduler.blended_chunk_id is None
        assert scheduler.blend_duration_ns == scheduler.blend_policy_points == 0


@pytest.mark.parametrize("now, lead, start", [
    (110, 0, 150),  # the next grid point
    (110, 45, 200),  # the plan is not ready by 150
    (100, 0, 150),  # 100 is on the grid but already commanded
])
def test_plan_starts_on_a_grid_point_it_can_make(now, lead, start):
    scheduler = TrajectoryScheduler()
    scheduler.adopt(chunk(times=(0, 100, 400), chunk_id="old"), T0, "switch", None, 50)
    scheduler.cursor = 3  # Grid points 0, 50 and 100 are out.
    scheduler.adopt(chunk((5, 6, 7)), T0 + now, "switch", None, 50, lead)
    assert scheduler.active.times_ns[:2].tolist() == [T0 + start, T0 + start + 50]


def test_chunk_waits_for_a_command_its_plan_would_delay():
    scheduler = TrajectoryScheduler()
    scheduler.adopt(chunk(chunk_id="old"), T0, "switch", None, 50)
    scheduler.cursor = 1  # The next command is due at 50.
    new = chunk((5, 6, 7))
    scheduler.submit(new)
    assert scheduler.take(T0 + 40, 20) == (None, None) and scheduler.pending is new
    assert scheduler.take(T0 + 40, 5) == (new, None)


def test_blend_policy_points_counts_time_points_inside_the_blend():
    scheduler = TrajectoryScheduler()
    scheduler.adopt(chunk((0, 1), (0, 1000), chunk_id="old"), T0, "blend", None, 50)
    new = chunk((5, 6, 7, 8, 9), (0, 30, 60, 100, 400))
    scheduler.adopt(new, T0, "blend", 100, 50)
    assert scheduler.blend_steps == 3 and scheduler.blend_duration_ns == 100
    assert scheduler.blend_policy_points == 4  # Offsets 0, 30, 60 and 100.


def test_waiting_late_and_expired_leave_the_old_trajectory_active():
    scheduler = TrajectoryScheduler()
    scheduler.clear({"episode_attempt_id": "a"})
    old = chunk(chunk_id="old", episode_attempt_id="a")
    assert scheduler.submit(old) is None
    scheduler.adopt(scheduler.take(T0)[0], T0, "switch", None, 50)
    new = chunk(
        times=(T0 + 100, T0 + 200, T0 + 300),
        takeover_deadline_ns=T0 + 120,
        based_on_chunk_id="old",
        episode_attempt_id="a",
    )
    assert scheduler.submit(new) is None
    assert scheduler.take(T0 + 99) == (None, None)
    assert scheduler.pending is new
    assert scheduler.take(T0 + 115) == (new, None)
    scheduler.submit(new)
    assert scheduler.take(T0 + 121) == (new, "late beyond tolerance")
    assert scheduler.active.metadata["chunk_id"] == "old" and scheduler.cursor == 0
    assert scheduler.pending is None


def test_expiry_uses_the_last_time_point():
    scheduler = TrajectoryScheduler()
    # Unequal spacing: three rows end at +500, not at 2 * (first interval).
    timed = chunk(times=(T0, T0 + 100, T0 + 500))
    scheduler.submit(timed)
    assert scheduler.take(T0 + 500) == (timed, None)
    scheduler.submit(timed)
    assert scheduler.take(T0 + 501) == (timed, "selected window expired")
    # An untimed chunk has no wall-clock window to miss.
    untimed = chunk()
    scheduler.submit(untimed)
    assert scheduler.take(T0 + 10**12) == (untimed, None)


def test_absolute_chunk_without_takeover_waits_for_its_first_row():
    scheduler = TrajectoryScheduler()
    future = chunk(times=(T0 + 100, T0 + 200, T0 + 300))
    scheduler.submit(future)
    assert scheduler.take(T0 + 99) == (None, None)
    assert scheduler.take(T0 + 100) == (future, None)


def test_dependency_gate_and_episode_fences():
    scheduler = TrajectoryScheduler()
    scheduler.clear({"episode_attempt_id": "a"})
    scheduler.adopt(chunk(chunk_id="old", episode_attempt_id="a"), T0, "switch", None, 50)
    assert scheduler.submit(chunk(based_on_chunk_id="stale")) == "execution plan changed"
    assert scheduler.submit(chunk(based_on_chunk_id="old")) is None
    # A new attempt on the ordered action stream is an in-place task switch.
    assert scheduler.submit(chunk(episode_attempt_id="b", based_on_chunk_id="")) is None
    new, reason = scheduler.take(T0 + 200)
    assert reason is None and new.metadata["reset"]
    scheduler.adopt(new, T0 + 200, "blend", None, 50)
    assert scheduler.attempt_id == "b" and scheduler.blend_steps == 0
    scheduler.clear({"episode_attempt_id": "c"})
    assert scheduler.active is scheduler.pending is None
    stale = chunk(episode_attempt_id="b", reset=True)
    assert scheduler.episode_changed(stale.metadata)
    assert scheduler.submit(stale) == "episode changed"
    assert scheduler.submit(chunk(episode_attempt_id="c")) is None


def test_blend_uses_raw_trajectory_and_reset_discards_it():
    scheduler = TrajectoryScheduler()
    old = chunk((0, 1, 2, 3, 4), (0, 100, 200, 300, 400), chunk_id="old")
    scheduler.adopt(old, T0, "blend", 100, 50)
    scheduler.cursor = 3
    scheduler.adopt(chunk((5, 6, 7)), T0 + 150, "blend", 100, 50)
    assert scheduler.active.positions[0, 0] == 1.5  # The old point at that instant.
    scheduler.adopt(chunk((9, 10), (0, 100), reset=True), T0 + 160, "blend", 100, 50)
    assert scheduler.active.positions[0, 0] == 9 and scheduler.blend_steps == 0


def test_finished_trajectory_is_not_blended():
    scheduler = TrajectoryScheduler()
    scheduler.adopt(chunk(chunk_id="old"), T0, "blend", None)
    scheduler.cursor = 3  # All three rows sent; the final pose is being held.
    scheduler.adopt(chunk((7, 8, 9)), T0 + 200, "blend", None)
    assert scheduler.blend_steps == 0 and scheduler.active.positions[0, 0] == 7


def test_next_timestamp_follows_unequal_row_times():
    scheduler = TrajectoryScheduler()
    assert scheduler.next_timestamp_ns is None
    scheduler.adopt(chunk((0, 1, 2), (0, 10, 500)), T0, "switch", None)
    seen = []
    while scheduler.next_timestamp_ns is not None:
        seen.append(scheduler.next_timestamp_ns)
        scheduler.cursor += 1
    assert seen == [T0, T0 + 10, T0 + 500]
    assert all(isinstance(value, int) for value in seen)
