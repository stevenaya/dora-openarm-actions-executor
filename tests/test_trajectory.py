"""How long building a plan takes decides when it starts; the simulated clock cannot show that."""

# ruff: noqa: D103

import pyarrow as pa
import pytest

from dora_openarm_actions_executor.trajectory import (
    Chunk,
    ChunkError,
    TrajectoryScheduler,
)
from harness import T0, actions


def chunk(values=(0, 1, 2), times=(0, 100, 200), **metadata):
    return Chunk.from_event(actions(values, times, **metadata))


def test_plan_starts_on_a_grid_point_it_can_make():
    for now, lead, start in (
        (110, 0, 150),  # the next grid point
        (110, 45, 200),  # the plan is not ready by 150
        (100, 0, 150),  # 100 is on the grid but already commanded
    ):
        scheduler = TrajectoryScheduler()
        scheduler.adopt(
            chunk(times=(0, 100, 400), chunk_id="old"), T0, "switch", None, 50
        )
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


def test_a_value_that_is_not_timed_action_rows_is_refused():
    rows = pa.array([[0.0] * 16, [1.0] * 16], type=pa.list_(pa.float32()))
    with pytest.raises(ChunkError, match="not rows of {timestamp_ns, action}"):
        Chunk.from_event({"value": rows, "metadata": {}})

    def value(times, **fields):
        action = pa.StructArray.from_arrays(list(fields.values()), names=list(fields))
        return pa.StructArray.from_arrays(
            [pa.array(times, type=pa.int64()), action], names=["timestamp_ns", "action"]
        )

    parts = {"action_parts": ["right", "left"], "action_part_sizes": [8, 8]}
    # A row without a time has no place in the plan.
    with pytest.raises(ChunkError, match="timestamp_ns must be integers"):
        Chunk.from_event({"value": value([0, None], qpos=rows), "metadata": parts})
    # The arms are commanded from qpos: an action without it cannot be played.
    with pytest.raises(ChunkError, match="action needs a qpos field"):
        Chunk.from_event({"value": value([0, 1], qvel=rows), "metadata": {}})
    # Without the parts nobody knows which values are which arm's.
    with pytest.raises(ChunkError, match="metadata needs action_parts"):
        Chunk.from_event({"value": value([0, 1], qpos=rows), "metadata": {}})
    with pytest.raises(ChunkError, match="metadata needs action_parts"):
        Chunk.from_event(
            {
                "value": value([0, 1], qpos=rows),
                "metadata": {**parts, "action_part_sizes": [8]},
            }
        )
    # A value that is no number would be commanded as it is, and stay in the filter.
    for bad in (float("nan"), float("inf"), None):
        broken = pa.array([[0.0] * 16, [bad] + [1.0] * 15], type=pa.list_(pa.float32()))
        with pytest.raises(ChunkError, match="action.qpos must hold finite values"):
            Chunk.from_event({"value": value([0, 1], qpos=broken), "metadata": parts})
    # No row at all: there is no first time to place the chunk by.
    with pytest.raises(ChunkError, match="no action rows"):
        Chunk.from_event({"value": value([], qpos=rows[:0]), "metadata": parts})
    with pytest.raises(ChunkError, match="must not be negative"):
        Chunk.from_event({"value": value([-1, 1], qpos=rows), "metadata": parts})
    # Offsets are played from arrival: no instant on the clock can be too late for them.
    with pytest.raises(ChunkError, match="requires absolute times"):
        Chunk.from_event(
            {
                "value": value([0, 1], qpos=rows),
                "metadata": {**parts, "takeover_deadline_ns": T0},
            }
        )
    ragged = pa.array([[0.0] * 16, [1.0] * 15], type=pa.list_(pa.float32()))
    with pytest.raises(ChunkError, match="action.qvel rows must hold 16 values"):
        Chunk.from_event(
            {"value": value([0, 1], qpos=rows, qvel=ragged), "metadata": parts}
        )
