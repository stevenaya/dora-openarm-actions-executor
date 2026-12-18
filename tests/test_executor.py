"""What the executor has to do, run as the real loop on a simulated clock."""

# ruff: noqa: D103

import numpy as np
import pyarrow as pa
import pytest

from dora_openarm_actions_executor.filters import (
    BiquadLowpass,
    ExponentialSmoothing,
    OneEuroLowpass,
)
from harness import MS, T0, actions, command, first_joint, run

START = (T0, "command", command("start"))
ROWS = [T0 + t * MS for t in (0, 10, 20, 30, 40)]


def offsets(run_, chunk_id=None):
    """Command send times in milliseconds after T0."""
    return [(t - T0) / MS for t, _ in run_.commands(chunk_id=chunk_id)]


def values(run_, chunk_id=None, arm="right"):
    return [value for _, value in run_.commands(arm, chunk_id)]


def adopted_plan(run_, chunk_id="new"):
    """First joint of the plan the executor reported for this chunk."""
    (receipt,) = (
        r
        for r in run_.receipts
        if r["chunk_id"] == chunk_id and r["status"] == "adopted"
    )
    return first_joint(receipt)


# --- playing one chunk --------------------------------------------------------


def test_without_a_control_rate_rows_are_commanded_at_their_own_times(monkeypatch):
    # Offsets from zero are played from arrival, however unevenly they are spaced.
    result = run(
        monkeypatch,
        [
            START,
            (
                T0 + 5 * MS,
                "actions",
                actions((0, 1, 2, 3), (0, 10 * MS, 30 * MS, 35 * MS)),
            ),
        ],
    )
    assert offsets(result) == [5, 15, 35, 40]
    assert values(result) == values(result, arm="left") == [0, 1, 2, 3]
    # Absolute times with no plan before them: played whole, from the first row, on arrival.
    result = run(
        monkeypatch, [START, (T0 + 25 * MS, "actions", actions((0, 1, 2, 3, 4), ROWS))]
    )
    assert offsets(result) == [25, 35, 45, 55, 65]
    np.testing.assert_allclose(values(result), [0, 1, 2, 3, 4], atol=1e-6)


def test_with_a_control_rate_the_chunk_is_resampled_on_its_grid(monkeypatch):
    result = run(
        monkeypatch,
        [
            START,
            (T0, "actions", actions((0, 1, 3), (0, 8 * MS, 24 * MS))),
        ],
        control_hz=250,
        filter_mode="off",
    )
    # A fixed 4 ms period; the curve passes through the rows at 0, 8 and 24 ms.
    assert offsets(result) == [0, 4, 8, 12, 16, 20, 24]
    sent = values(result)
    np.testing.assert_allclose([sent[0], sent[2], sent[6]], [0, 1, 3], atol=1e-6)
    assert np.all(np.diff(sent) > 0)
    # A chunk arriving between grid points starts on the next one.
    result = run(
        monkeypatch,
        [START, (T0 + 25 * MS, "actions", actions((0, 1, 2, 3, 4), ROWS))],
        control_hz=250,
        filter_mode="off",
    )
    assert offsets(result) == list(range(28, 69, 4))
    np.testing.assert_allclose(values(result)[::5], [0, 2, 4], atol=1e-5)


# --- handing over to the next chunk ------------------------------------------


@pytest.mark.parametrize("mode", ["blend", "switch"])
def test_handoff_keeps_the_command_period_and_joins_the_old_plan(monkeypatch, mode):
    result = run(
        monkeypatch,
        [
            START,
            (T0, "actions", actions((0, 4), (0, 40 * MS), chunk_id="old")),
            (T0 + 10 * MS, "actions", actions((10, 10), (0, 40 * MS))),
        ],
        mode=mode,
        control_hz=250,
        filter_mode="off",
        blend_duration_ms=8,
    )

    # The new chunk arrives between two old commands (8 and 12 ms) and takes the next one.
    assert offsets(result, "old") == [0, 4, 8]
    assert offsets(result, "new")[:3] == [12, 16, 20]
    new = values(result, "new")
    first = result.named("move_position_right")[3][1]
    if mode == "blend":
        # The old plan, read at 12 and 16 ms (1.2 and 1.6), fades out over 8 ms.
        np.testing.assert_allclose(new[:3], [1.2, 0.5 * 1.6 + 0.5 * 10, 10], atol=1e-5)
        assert (
            first["blended_chunk_id"] == "old" and first["blend_duration_ns"] == 8 * MS
        )
    else:
        # The curve starts on the old plan's point at 12 ms and goes on to the new rows.
        np.testing.assert_allclose([new[0], new[-1]], [1.2, 10], atol=1e-5)
        assert all(a <= b for a, b in zip(new, new[1:]))
        assert "blended_chunk_id" not in first


def test_chunk_waits_for_its_first_row_while_the_old_plan_continues(monkeypatch):
    result = run(
        monkeypatch,
        [
            START,
            (
                T0,
                "actions",
                actions((100,) * 9, [8 * MS * i for i in range(9)], chunk_id="old"),
            ),
            (
                T0 + 2 * MS,
                "actions",
                actions(
                    (2, 3, 4),
                    [T0 + t * MS for t in (20, 30, 40)],
                    based_on_chunk_id="old",
                ),
            ),
        ],
        mode="switch",
        control_hz=250,
        filter_mode="off",
    )
    # The command due at 20 ms is still the old plan's; the new one starts a period later.
    assert max(offsets(result, "old")) == 20
    assert offsets(result, "new") == [24, 28, 32, 36, 40]
    assert values(result, "new")[-1] == 4


@pytest.mark.parametrize("mode", ["blend", "switch"])
def test_reset_chunk_blends_in_from_the_last_command_held(monkeypatch, mode):
    # The policy marks a chunk that was not computed from the old plan, here a new episode.
    events = [
        (T0, "command", command("start", episode_attempt_id="a")),
        (
            T0,
            "actions",
            actions((0, 4), (0, 40 * MS), chunk_id="old", episode_attempt_id="a"),
        ),
        (
            T0 + 10 * MS,
            "actions",
            actions((10, 10), (0, 40 * MS), episode_attempt_id="b", reset=True),
        ),
    ]
    result = run(
        monkeypatch,
        events,
        mode=mode,
        control_hz=250,
        filter_mode="off",
        blend_duration_ms=8,
    )
    # The old plan stops at its last command (0.8 at 8 ms) instead of going on to 1.2 and 1.6.
    assert values(result, "old")[-1] == pytest.approx(0.8)
    np.testing.assert_allclose(
        values(result, "new")[:3], [0.8, 0.5 * 0.8 + 0.5 * 10, 10], atol=1e-5
    )
    # The receipt reports that blended plan.
    np.testing.assert_allclose(adopted_plan(result), values(result, "new"), atol=1e-6)
    # The filter keeps its state, so the command does not jump even without blending.
    result = run(
        monkeypatch,
        events,
        mode=mode,
        control_hz=250,
        filter_mode="ewa",
        ewa_alpha=0.5,
        blend_duration_ms=0,
    )
    before = values(result, "old")[-1]
    assert values(result, "new")[0] == pytest.approx(0.5 * before + 0.5 * 10)
    # A new episode alone does not make a reset chunk: unmarked, it joins the old plan
    # like a chunk of the same episode and may name that plan as its base.
    events[2] = (
        T0 + 10 * MS,
        "actions",
        actions(
            (10, 10), (0, 40 * MS), episode_attempt_id="b", based_on_chunk_id="old"
        ),
    )
    result = run(
        monkeypatch,
        events,
        mode="blend",
        control_hz=250,
        filter_mode="off",
        blend_duration_ms=8,
    )
    np.testing.assert_allclose(
        values(result, "new")[:3], [1.2, 0.5 * 1.6 + 0.5 * 10, 10], atol=1e-5
    )
    assert result.named("receipt")[-1][1] == {"episode_attempt_id": "b"}


def test_chunk_after_a_finished_plan_starts_as_it_is_from_the_arm_at_rest(monkeypatch):
    # Stop-and-go: every chunk is a reset chunk and arrives after the old plan has finished.
    events = [
        START,
        (T0, "actions", actions((0, 4), (0, 40 * MS), chunk_id="old", reset=True)),
        (T0 + 100 * MS, "actions", actions((10, 12), (0, 40 * MS), reset=True)),
    ]
    result = run(monkeypatch, events, control_hz=250, filter_mode="causal")
    # Nothing of the finished plan is blended in, even with the whole chunk as the window.
    plan = adopted_plan(result)
    np.testing.assert_allclose(plan, np.linspace(10, 12, len(plan)), atol=1e-5)
    # The filter restarts at rest on the last command sent: no jump, no leftover motion.
    reference = BiquadLowpass(250, 15, Q=0.5)
    reference.reset_state([values(result, "old")[-1]])
    np.testing.assert_allclose(
        values(result, "new"), [reference.step([point])[0] for point in plan], atol=1e-5
    )


def test_timed_chunk_is_taken_up_where_the_arm_is_on_its_rows(monkeypatch):
    def play(old_end, arrival, **settings):
        return run(
            monkeypatch,
            [
                START,
                (T0, "actions", actions((0, 4), (0, old_end * MS), chunk_id="old")),
                (
                    T0 + arrival * MS,
                    "actions",
                    actions(
                        (2, 3, 4, 5, 6), [T0 + t * MS for t in (20, 30, 40, 50, 60)]
                    ),
                ),
            ],
            **settings,
        )

    # The old plan still runs: the rows keep their times and the past is skipped.
    result = play(40, 34)
    assert offsets(result, "new") == [34, 40, 50, 60]
    np.testing.assert_allclose(values(result, "new"), [3.4, 4, 5, 6], atol=1e-6)
    # The old plan ended at 40 ms and the arm has waited since. The chunk goes on from
    # its 40 ms row, moved later as a whole; being past its last row does not expire it.
    result = play(40, 70)
    assert offsets(result, "new") == [70, 80, 90]
    np.testing.assert_allclose(values(result, "new"), [4, 5, 6], atol=1e-6)
    # On the control grid the same, from the first grid point after arrival.
    result = play(40, 70, control_hz=250, filter_mode="off")
    assert offsets(result, "new") == list(range(72, 93, 4))
    np.testing.assert_allclose(values(result, "new")[::5], [4, 6], atol=1e-5)
    # An old plan that ended before the first row leaves nothing to skip.
    result = play(10, 70)
    assert offsets(result, "new") == [70, 80, 90, 100, 110]
    assert values(result, "new") == [2, 3, 4, 5, 6]


def test_rejected_chunks_get_a_receipt_and_change_nothing(monkeypatch):
    result = run(
        monkeypatch,
        [
            START,
            (T0 + 20 * MS, "actions", actions((0, 1), (0, 0), chunk_id="invalid")),
            (
                T0 + 22 * MS,
                "actions",
                actions((0, 1), (0, 5), chunk_id="stale", based_on_chunk_id="gone"),
            ),
            (T0 + 23 * MS, "actions", actions((5, 6), (0, 5 * MS), chunk_id="good")),
            # The plan runs and every row is already in the past.
            (
                T0 + 26 * MS,
                "actions",
                actions((0, 1), (T0, T0 + 5 * MS), chunk_id="expired"),
            ),
            # The plan runs and the chunk may be taken over at its 20 ms point at the latest.
            (
                T0 + 27 * MS,
                "actions",
                actions(
                    (0, 1, 2),
                    [T0 + t * MS for t in (10, 30, 50)],
                    chunk_id="late",
                    takeover_deadline_ns=T0 + 20 * MS,
                ),
            ),
            # The plan ended at 28 ms, so this chunk would go on from its 28 ms point:
            # at 48 ms that is in time for a 30 ms deadline, but not for a 25 ms one.
            (
                T0 + 48 * MS,
                "actions",
                actions(
                    (0, 1, 2),
                    [T0 + t * MS for t in (10, 30, 50)],
                    chunk_id="late at rest",
                    takeover_deadline_ns=T0 + 25 * MS,
                ),
            ),
            # The plan ended after this chunk's last row: nothing of it is left to play.
            (
                T0 + 49 * MS,
                "actions",
                actions((0, 1), (T0, T0 + 5 * MS), chunk_id="expired at rest"),
            ),
            (
                T0 + 50 * MS,
                "actions",
                actions(
                    (7, 8, 9),
                    [T0 + t * MS for t in (10, 28, 38)],
                    chunk_id="in time",
                    takeover_deadline_ns=T0 + 30 * MS,
                ),
            ),
        ],
    )
    assert [
        (r["chunk_id"], r["status"], r.get("rejection_reason")) for r in result.receipts
    ] == [
        (
            "invalid",
            "rejected",
            "invalid chunk: row_timestamps_ns must be strictly increasing",
        ),
        ("stale", "rejected", "execution plan changed"),
        ("good", "adopted", None),
        ("expired", "rejected", "selected window expired"),
        ("late", "rejected", "late beyond tolerance"),
        ("good", "completed", None),
        ("late at rest", "rejected", "late beyond tolerance"),
        ("expired at rest", "rejected", "selected window expired"),
        ("in time", "adopted", None),
        ("in time", "completed", None),
    ]
    # Only the two valid chunks moved the arms.
    assert values(result) == [5, 6, 8, 9] and offsets(result) == [23, 28, 50, 60]


# --- reporting back -----------------------------------------------------------


def test_receipts_report_the_adopted_plan_and_the_completion(monkeypatch):
    result = run(
        monkeypatch,
        [
            (T0, "command", command("start", episode_attempt_id="attempt")),
            (
                T0,
                "actions",
                actions(
                    (0, 1, 2),
                    (0, 10 * MS, 20 * MS),
                    chunk_id="chunk",
                    episode_attempt_id="attempt",
                ),
            ),
        ],
        mode="switch",
        control_hz=250,
        filter_mode="off",
    )

    # Each receipt follows the command it reports, so building it delays nothing.
    names = [name for name, _, _ in result.outputs]
    command_names = ["move_position_right", "move_position_left"]
    assert names[:3] == names[-3:] == [*command_names, "receipt"]
    (adopted, metadata), (completed, _) = result.named("receipt")
    sent = result.commands()
    assert metadata == {"episode_attempt_id": "attempt"}
    assert adopted == {
        "chunk_id": "chunk",
        "status": "adopted",
        "timestamp_ns": T0,
        "received_timestamp_ns": T0,
        "control_period_ns": 4 * MS,
        "plan_timestamps_ns": [when for when, _ in sent],
        "plan_positions": adopted["plan_positions"],
        "blend_policy_points": 0,
    }
    np.testing.assert_allclose(
        first_joint(adopted), [value for _, value in sent], atol=1e-6
    )
    # Every plan played to its end reports completion: once its final commands are out.
    assert completed == {
        "chunk_id": "chunk",
        "status": "completed",
        "timestamp_ns": sent[-1][0],
        "received_timestamp_ns": T0,
        "control_period_ns": 4 * MS,
    }
    # One recorder table holds every receipt: a shared key never changes its type.
    types = [
        {field.name: field.type for field in value.type}
        for name, value in result.arrays
        if name == "receipt"
    ]
    common = {
        "chunk_id": pa.string(),
        "status": pa.string(),
        "timestamp_ns": pa.int64(),
        "received_timestamp_ns": pa.int64(),
        "control_period_ns": pa.int64(),
    }
    assert types == [
        {
            **common,
            "plan_timestamps_ns": pa.list_(pa.int64()),
            "plan_positions": pa.list_(pa.list_(pa.float64())),
            "blend_policy_points": pa.int64(),
        },
        common,
    ]


# --- episodes -----------------------------------------------------------------


def test_stop_ends_the_plan_and_other_episodes_are_fenced_off(monkeypatch):
    # Nothing runs before Start.
    assert (
        run(monkeypatch, [(T0, "actions", actions((0, 1), (0, 5 * MS)))]).outputs == []
    )
    # Stop: no further command, no completion, and the waiting chunk is dropped.
    result = run(
        monkeypatch,
        [
            START,
            (
                T0,
                "actions",
                actions(
                    (0,) * 5,
                    [10 * MS * i for i in range(5)],
                    chunk_id="old",
                ),
            ),
            (
                T0 + 5 * MS,
                "actions",
                actions(
                    (9, 9), [T0 + 500 * MS, T0 + 510 * MS], based_on_chunk_id="old"
                ),
            ),
            (T0 + 25 * MS, "command", command("stop")),
        ],
    )
    assert offsets(result) == [0, 10, 20]
    assert [(r["chunk_id"], r["status"]) for r in result.receipts] == [
        ("old", "adopted")
    ]
    # After Start a chunk of the previous episode is ignored without a receipt. A new
    # episode arriving on the action stream is taken as it is; its receipt names it.
    result = run(
        monkeypatch,
        [
            (T0, "command", command("start", episode_attempt_id="a")),
            (
                T0 + MS,
                "actions",
                actions(
                    (0, 1), (0, 5 * MS), chunk_id="stale", episode_attempt_id="previous"
                ),
            ),
            (
                T0 + 2 * MS,
                "actions",
                actions(
                    (0,) * 5,
                    [10 * MS * i for i in range(5)],
                    chunk_id="a",
                    episode_attempt_id="a",
                ),
            ),
            (
                T0 + 15 * MS,
                "actions",
                actions(
                    (1, 2), (T0, T0 + 5 * MS), chunk_id="b", episode_attempt_id="b"
                ),
            ),
        ],
    )
    assert [(r["chunk_id"], r["status"], m) for r, m in result.named("receipt")] == [
        ("a", "adopted", {"episode_attempt_id": "a"}),
        ("b", "rejected", {"episode_attempt_id": "b"}),
        ("a", "completed", {"episode_attempt_id": "a"}),
    ]


# --- filters ------------------------------------------------------------------


@pytest.mark.parametrize("filter_mode", ["causal", "one-euro", "ewa"])
def test_commands_are_filtered_but_the_reported_plan_is_not(monkeypatch, filter_mode):
    result = run(
        monkeypatch,
        [
            START,
            (
                T0,
                "actions",
                actions(
                    (0, 1, 1, 0, 0), [33_333_333 * i for i in range(5)], reset=True
                ),
            ),
        ],
        control_hz=250,
        mode="switch",
        filter_mode=filter_mode,
        filter_cutoff_hz=8,
        filter_q=0.6,
        one_euro_min_cutoff_hz=5,
        one_euro_beta=0.5,
        one_euro_d_cutoff_hz=1,
        ewa_alpha=0.25,
        filter_grippers=False,
    )

    plan = np.asarray(result.receipts[0]["plan_positions"], dtype=np.float32)
    output = np.concatenate(
        [
            [value["qpos"] for value, _ in result.named(f"move_position_{arm}")]
            for arm in ("right", "left")
        ],
        axis=1,
    )
    reference = {
        "causal": BiquadLowpass(250, 8, Q=0.6),
        "one-euro": OneEuroLowpass(250, min_cutoff=5, beta=0.5, d_cutoff=1),
        "ewa": ExponentialSmoothing(0.25),
    }[filter_mode]
    expected = np.asarray([reference.step(point) for point in plan])
    expected[:, 7::8] = plan[
        :, 7::8
    ]  # filter_grippers: false leaves both grippers as planned
    assert not np.allclose(output[:, 0], plan[:, 0])
    np.testing.assert_allclose(output, expected, atol=1e-6)


def test_filters_smooth_as_specified(monkeypatch):
    # ewa moves a fixed share of the way to each new point; it needs no control rate.
    result = run(
        monkeypatch,
        [START, (T0, "actions", actions((0, 8, 8), (0, 10 * MS, 30 * MS)))],
        filter_mode="ewa",
        ewa_alpha=0.25,
    )
    np.testing.assert_allclose(values(result), [0, 2, 3.5])
    # one-euro without speed term is first-order smoothing at its base cutoff; with it, faster.
    fixed, adaptive = (
        OneEuroLowpass(250, min_cutoff=5, beta=0),
        OneEuroLowpass(250, 5, beta=0.5),
    )
    alpha = 1 / (1 + 250 / (2 * np.pi * 5))
    assert fixed.step([0.0]) == adaptive.step([0.0]) == 0
    np.testing.assert_allclose(fixed.step([1.0]), [alpha], atol=1e-7)
    assert alpha < adaptive.step([1.0])[0] < 1
    # The biquad settles on a constant input without overshoot at the default Q.
    lowpass = BiquadLowpass(fs=250, fc=15)
    lowpass.step([0.0])
    response = np.array([lowpass.step([1.0])[0] for _ in range(200)])
    assert np.all(np.diff(response) >= -1e-6) and response[-1] == pytest.approx(
        1, abs=1e-4
    )
