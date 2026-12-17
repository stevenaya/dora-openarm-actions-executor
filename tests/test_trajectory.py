"""How long building a plan takes decides when it starts; the simulated clock cannot show that."""

# ruff: noqa: D103

from dora_openarm_actions_executor.trajectory import Chunk, TrajectoryScheduler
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
