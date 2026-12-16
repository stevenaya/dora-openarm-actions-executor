"""Executor loop: command timing, handoff, receipts, filters and lifecycle."""

# ruff: noqa: D103

import asyncio
import time

import numpy as np
import pyarrow as pa
import pytest

from dora_openarm_actions_executor.config import Settings
from dora_openarm_actions_executor.main import (
    QPOS_TYPE,
    BiquadLowpass,
    OneEuroLowpass,
    _apply_command,
    _main_executor,
    _next_input,
    _put_latest,
    _qpos_output,
    _zero_phase_commands,
)
from harness import MS, T0, actions, command, first_joint, run

START = (T0, "command", command("start"))


def offsets(run_, chunk_id=None, origin=T0):
    """Command send times in milliseconds after `origin`."""
    return [(t - origin) / MS for t, _ in run_.commands(chunk_id=chunk_id)]


def values(run_, chunk_id=None, arm="right"):
    return [value for _, value in run_.commands(arm, chunk_id)]


# --- untimed chunks -----------------------------------------------------------


def test_untimed_rows_are_commanded_at_their_own_offsets(monkeypatch):
    # Unequal spacing, no upsampling: row i goes out at adopt time + offset i.
    result = run(monkeypatch, [
        START,
        (T0 + 5 * MS, "actions", actions((0, 1, 2, 3), (0, 10 * MS, 30 * MS, 35 * MS))),
    ], mode="switch")

    assert offsets(result) == [5, 15, 35, 40]
    assert values(result) == [0, 1, 2, 3]
    assert values(result, arm="left") == [0, 1, 2, 3]
    (plan,) = result.receipts
    assert plan["plan_timestamps_ns"] == [T0 + t * MS for t in (5, 15, 35, 40)]
    assert plan["timestamp_ns"] == T0 + 5 * MS
    assert first_joint(plan).tolist() == [0, 1, 2, 3]


def test_untimed_upsampling_interpolates_over_the_row_times(monkeypatch):
    result = run(monkeypatch, [
        START,
        (T0, "actions", actions((0, 1, 3), (0, 8 * MS, 24 * MS))),
    ], mode="switch", upsample=True, filter_mode="off")

    # A fixed 4 ms command period; the knots sit at 0, 8 and 24 ms, not at 0, 12, 24.
    assert offsets(result) == [0, 4, 8, 12, 16, 20, 24]
    sent = values(result)
    np.testing.assert_allclose([sent[0], sent[2], sent[6]], [0, 1, 3], atol=1e-6)
    assert np.all(np.diff(sent) > 0)
    (plan,) = result.receipts
    assert plan["plan_timestamps_ns"] == [T0 + k * 4 * MS for k in range(7)]
    np.testing.assert_array_equal(first_joint(plan), np.asarray(sent, dtype=np.float32))


def test_single_row_chunk_is_commanded_once(monkeypatch):
    for upsample in (False, True):
        result = run(monkeypatch, [START, (T0, "actions", actions((7,), (0,)))],
                     upsample=upsample)
        assert result.commands() == [(T0, 7)]
        assert result.receipts[0]["plan_timestamps_ns"] == [T0]


# --- absolute time points -----------------------------------------------------


@pytest.mark.parametrize("upsample", [False, True])
def test_timed_takeover_waits_while_the_old_trajectory_continues(monkeypatch, upsample):
    rows = [T0 + t * MS for t in (0, 10, 20, 30, 40)]
    result = run(monkeypatch, [
        START,
        (T0, "actions", actions((100,) * 9, [8 * MS * i for i in range(9)], chunk_id="old")),
        (T0 + 2 * MS, "actions", actions((0, 1, 2, 3, 4), rows, based_on_chunk_id="old",
                                         takeover_timestamp_ns=T0 + 20 * MS)),
    ], mode="switch", upsample=upsample, filter_mode="off")

    # The old plan keeps running until the takeover instant.
    assert max(offsets(result, "old")) < 20 and len(offsets(result, "old")) >= 3
    new = result.commands(chunk_id="new")
    # Rows before the takeover are skipped; the rest keep their absolute times.
    if upsample:
        assert offsets(result, "new") == [20, 24, 28, 32, 36, 40]
        np.testing.assert_allclose([v for _, v in new], [2, 2.4, 2.8, 3.2, 3.6, 4], atol=1e-5)
    else:
        assert offsets(result, "new") == [20, 30, 40]
        assert [v for _, v in new] == [2, 3, 4]
    old_plan, new_plan = result.receipts
    assert (old_plan["chunk_id"], new_plan["chunk_id"]) == ("old", "new")
    assert new_plan["status"] == "adopted"
    assert new_plan["timestamp_ns"] == T0 + 20 * MS
    assert new_plan["received_timestamp_ns"] == T0 + 2 * MS
    assert new_plan["plan_timestamps_ns"] == [t for t, _ in new]


@pytest.mark.parametrize("upsample", [False, True])
def test_absolute_rows_without_takeover_start_on_receipt_and_skip_the_past(monkeypatch, upsample):
    rows = [T0 + t * MS for t in (0, 10, 20, 30, 40)]
    result = run(monkeypatch, [
        START,
        (T0 + 25 * MS, "actions", actions((0, 1, 2, 3, 4), rows)),
    ], mode="switch", upsample=upsample, filter_mode="off")

    if upsample:
        # The last command lands one period after 37 ms and holds the final pose.
        assert offsets(result) == [25, 29, 33, 37, 41]
        np.testing.assert_allclose(values(result), [2.5, 2.9, 3.3, 3.7, 4], atol=1e-5)
    else:
        # One interpolated point on receipt, then each remaining row at its own time.
        assert offsets(result) == [25, 30, 40]
        np.testing.assert_allclose(values(result), [2.5, 3, 4], atol=1e-6)
    (plan,) = result.receipts
    assert plan["plan_timestamps_ns"] == [t for t, _ in result.commands()]
    np.testing.assert_allclose(first_joint(plan), values(result), atol=1e-6)


def test_absolute_rows_in_the_future_wait_for_their_first_row(monkeypatch):
    rows = [T0 + t * MS for t in (50, 60, 70)]
    result = run(monkeypatch, [START, (T0 + 5 * MS, "actions", actions((1, 2, 3), rows))])
    assert offsets(result) == [50, 60, 70] and values(result) == [1, 2, 3]


@pytest.mark.parametrize("upsample", [False, True])
def test_takeover_before_the_first_row_holds_its_pose_until_its_time(monkeypatch, upsample):
    rows = [T0 + t * MS for t in (20, 28, 36)]
    result = run(monkeypatch, [
        START,
        (T0, "actions", actions((1, 2, 3), rows, takeover_timestamp_ns=T0 + 12 * MS)),
    ], upsample=upsample, filter_mode="off")
    if upsample:
        assert offsets(result) == [12, 16, 20, 24, 28, 32, 36]
        sent = values(result)
        np.testing.assert_allclose([sent[0], sent[1], sent[2], sent[4], sent[6]],
                                   [1, 1, 1, 2, 3], atol=1e-6)
    else:
        assert offsets(result) == [12, 20, 28, 36] and values(result) == [1, 1, 2, 3]


def test_unequal_absolute_spacing_keeps_each_row_time(monkeypatch):
    rows = [T0 + t * MS for t in (10, 13, 40, 41)]
    result = run(monkeypatch, [START, (T0, "actions", actions((1, 2, 3, 4), rows))])
    assert offsets(result) == [10, 13, 40, 41] and values(result) == [1, 2, 3, 4]


# --- blending -----------------------------------------------------------------


def test_blend_without_upsampling_reads_the_old_trajectory_by_time(monkeypatch):
    # Old: 0.1 per ms on rows 20 ms apart. New: unequal rows arriving between old rows.
    result = run(monkeypatch, [
        START,
        (T0, "actions", actions((0, 2, 4, 6), [t * MS for t in (0, 20, 40, 60)], chunk_id="old")),
        (T0 + 30 * MS, "actions", actions((10, 10, 10), [t * MS for t in (0, 10, 40)])),
    ], mode="blend")

    assert offsets(result, "old") == [0, 20]
    assert offsets(result, "new") == [30, 40, 70]
    # Old values at 30 and 40 ms are 3 and 4; weights by elapsed time are 1, 0.75, 0.
    # Pairing indices would instead mix the old rows at 40 and 60 ms (4 and 6).
    np.testing.assert_allclose(values(result, "new"), [3, 0.75 * 4 + 0.25 * 10, 10], atol=1e-6)
    new = [metadata for _, metadata in result.named("move_position_right")
           if metadata["chunk_id"] == "new"]
    assert [m.get("blended_chunk_id") for m in new] == ["old", "old", "old"]
    assert {m["blend_duration_ns"] for m in new} == {40 * MS}
    assert {m["blend_policy_points"] for m in new} == {3}
    assert first_joint(result.receipts[-1]).tolist() == values(result, "new")


def test_blend_duration_limits_the_window(monkeypatch):
    result = run(monkeypatch, [
        START,
        (T0, "actions", actions((0, 2, 4, 6), [t * MS for t in (0, 20, 40, 60)], chunk_id="old")),
        (T0 + 30 * MS, "actions", actions((10, 10, 10), [t * MS for t in (0, 10, 40)])),
    ], mode="blend", blend_duration_ms=10)

    np.testing.assert_allclose(values(result, "new"), [3, 10, 10], atol=1e-6)
    new = [metadata for _, metadata in result.named("move_position_right")
           if metadata["chunk_id"] == "new"]
    assert [m.get("blended_chunk_id") for m in new] == ["old", "old", None]
    assert new[0]["blend_duration_ns"] == 10 * MS and new[0]["blend_policy_points"] == 2


@pytest.mark.parametrize("mode", ["blend", "switch"])
def test_upsampled_handoff_on_the_control_grid(monkeypatch, mode):
    result = run(monkeypatch, [
        START,
        (T0, "actions", actions((0, 4), (0, 40 * MS), chunk_id="old")),
        (T0 + 10 * MS, "actions", actions((10, 10), (0, 40 * MS))),
    ], mode=mode, upsample=True, filter_mode="off", blend_duration_ms=8)

    # The new chunk arrives between two old ticks (8 and 12 ms) and takes over at once.
    assert offsets(result, "old") == [0, 4, 8]
    assert offsets(result, "new")[:3] == [10, 14, 18]
    new = values(result, "new")
    if mode == "blend":
        # Old is read at 10 and 14 ms (1.0 and 1.4), not at its next unsent tick.
        np.testing.assert_allclose(new[:3], [1.0, 0.5 * 1.4 + 0.5 * 10, 10], atol=1e-5)
    else:
        assert new[0] == 10
    metadata = [m for _, m in result.named("move_position_right") if m["chunk_id"] == "new"]
    assert ("blended_chunk_id" in metadata[0]) == (mode == "blend")
    assert metadata[0]["blend_duration_ns"] == (8 * MS if mode == "blend" else 0)


# --- receipts -----------------------------------------------------------------


def test_every_adopted_chunk_publishes_its_plan_and_receipt(monkeypatch):
    # A plain chunk: no dependency field and not stop-and-go.
    result = run(monkeypatch, [
        (T0, "command", command("start", episode_attempt_id="attempt")),
        (T0 + MS, "actions", actions((0, 1), (0, 10 * MS), chunk_id="a",
                                     episode_attempt_id="attempt")),
        (T0 + 50 * MS, "actions", actions((2, 3), (0, 10 * MS), chunk_id="b",
                                      episode_attempt_id="attempt")),
    ])

    receipts = result.named("receipt")
    assert [receipt["chunk_id"] for receipt, _ in receipts] == ["a", "b"]
    for (receipt, metadata), received in zip(receipts, (T0 + MS, T0 + 50 * MS)):
        assert receipt == {
            "chunk_id": receipt["chunk_id"],
            "status": "adopted",
            "timestamp_ns": received,
            "received_timestamp_ns": received,
            "plan_timestamps_ns": [received, received + 10 * MS],
            "plan_positions": receipt["plan_positions"],
            "blend_policy_points": 0,
        }
        assert np.asarray(receipt["plan_positions"]).shape == (2, 16)
        assert metadata == {"episode_attempt_id": "attempt"}
    # The receipt precedes the first command of its chunk.
    names = [name for name, _, _ in result.outputs]
    assert names[:3] == ["receipt", "move_position_right", "move_position_left"]


def test_chunk_without_an_id_still_gets_a_receipt(monkeypatch):
    event = actions((0, 1), (0, 5 * MS))
    del event["metadata"]["chunk_id"]
    result = run(monkeypatch, [START, (T0, "actions", event)])
    (receipt,) = result.receipts
    assert receipt["chunk_id"] == "" and receipt["status"] == "adopted"
    (_, metadata), _ = result.named("move_position_right")
    assert set(metadata) == {"timestamp"}


def test_receipt_arrow_types(monkeypatch):
    result = run(monkeypatch, [
        START,
        # Expired: rejected while nothing has been adopted yet.
        (T0 + MS, "actions", actions((0, 1), (T0 - 100, T0 - 50))),
        (T0 + 2 * MS, "actions", actions((0, 1), (0, 10 * MS), inference_mode="stop-and-go")),
        (T0 + 50 * MS, "command", command("stop")),
    ])
    sent = [value for name, value in result.arrays if name == "receipt"]

    # A lifecycle command publishes nothing.
    rejected, adopted, completed = sent
    assert all(len(value) == 1 for value in sent)
    common = {
        "chunk_id": pa.string(),
        "status": pa.string(),
        "timestamp_ns": pa.int64(),
        "received_timestamp_ns": pa.int64(),
    }

    def fields(value):
        return {field.name: field.type for field in value.type}

    # One recorder table holds all three: a shared key never changes its type.
    assert fields(adopted) == {
        **common,
        "plan_timestamps_ns": pa.list_(pa.int64()),
        "plan_positions": pa.list_(pa.list_(pa.float64())),
        "blend_policy_points": pa.int64(),
    }
    assert fields(completed) == common
    assert fields(rejected) == {**common, "rejection_reason": pa.string()}
    # No key is ever present with a null value.
    for value in sent:
        assert None not in value.to_pylist()[0].values()


def test_adopted_receipt_counts_the_blended_policy_points(monkeypatch):
    result = run(monkeypatch, [
        START,
        (T0, "actions", actions((0, 2, 4, 6), [t * MS for t in (0, 20, 40, 60)], chunk_id="old")),
        (T0 + 30 * MS, "actions", actions((10, 10, 10), [t * MS for t in (0, 10, 40)])),
    ], mode="blend", blend_duration_ms=10)

    old, new = result.receipts
    assert (old["blend_policy_points"], new["blend_policy_points"]) == (0, 2)
    (metadata,) = [m for _, m in result.named("move_position_right")
                   if m["chunk_id"] == "new"][:1]
    assert metadata["blend_policy_points"] == 2


def test_rejections_publish_a_receipt_and_keep_the_node_running(monkeypatch):
    late = [T0 + t * MS for t in (40, 50, 60)]
    result = run(monkeypatch, [
        START,
        # Expired window: every row is already in the past.
        (T0 + 10 * MS, "actions", actions((0, 1), (T0, T0 + 5 * MS), chunk_id="expired")),
        (T0 + 20 * MS, "actions", actions((0, 1), (0, 0), chunk_id="not-increasing")),
        (T0 + 21 * MS, "actions", actions((0, 1), (0, 5, 9), chunk_id="wrong-count")),
        (T0 + 22 * MS, "actions", actions((0, 1), (0, 5), chunk_id="stale",
                                      based_on_chunk_id="gone")),
        (T0 + 23 * MS, "actions", actions((5, 6), (0, 5 * MS), chunk_id="good")),
        # Due at 40 ms but arriving at 48 ms with 5 ms of tolerance.
        (T0 + 48 * MS, "actions", actions((0, 1, 2), late, chunk_id="late", max_lateness_ns=5 * MS,
                                      takeover_timestamp_ns=T0 + 40 * MS)),
    ])

    receipts = [(r["chunk_id"], r["status"], r.get("rejection_reason"))
                for r in result.receipts]
    assert receipts == [
        ("expired", "rejected", "selected window expired"),
        ("not-increasing", "rejected",
         "invalid chunk: row_timestamps_ns must be strictly increasing"),
        ("wrong-count", "rejected",
         "invalid chunk: row_timestamps_ns has 3 entries for 2 action rows"),
        ("stale", "rejected", "execution plan changed"),
        ("good", "adopted", None),
        ("late", "rejected", "late beyond tolerance"),
    ]
    # A rejection names its own chunk and repeats no plan.
    expired, late = result.receipts[0], result.receipts[-1]
    assert expired["timestamp_ns"] == expired["received_timestamp_ns"] == T0 + 10 * MS
    assert late["timestamp_ns"] == late["received_timestamp_ns"] == T0 + 48 * MS
    for receipt in (expired, late):
        assert "plan_positions" not in receipt and "plan_timestamps_ns" not in receipt
    assert first_joint(result.receipts[-2]).tolist() == [5, 6]
    # Only the valid chunk moved the arms.
    assert values(result) == [5, 6] and offsets(result) == [23, 28]


def test_receipt_names_the_episode_of_its_own_chunk(monkeypatch):
    # A task change arrives on the action stream; its first chunk is rejected before
    # anything of the new attempt was adopted. The policy node only accepts receipts
    # of its current attempt, so this one must not carry the executor's old attempt.
    result = run(monkeypatch, [
        (T0, "command", command("start", episode_attempt_id="a")),
        (T0, "actions", actions((0,) * 5, [10 * MS * i for i in range(5)], chunk_id="a",
                                episode_attempt_id="a")),
        (T0 + 15 * MS, "actions", actions((1, 2), (T0, T0 + 5 * MS), chunk_id="b",
                                          episode_attempt_id="b")),
    ])
    assert [(r["chunk_id"], r["status"], m) for r, m in result.named("receipt")] == [
        ("a", "adopted", {"episode_attempt_id": "a"}),
        ("b", "rejected", {"episode_attempt_id": "b"}),
    ]


def test_episode_changed_rejection_sends_nothing(monkeypatch, capsys):
    result = run(monkeypatch, [
        (T0, "command", command("start", episode_attempt_id="current")),
        (T0 + MS, "actions", actions((0, 1), (0, 5 * MS), chunk_id="old-late",
                                     episode_attempt_id="previous")),
        # Even an invalid chunk of another episode stays silent.
        (T0 + 2 * MS, "actions", actions((0, 1), (5, 5), chunk_id="old-invalid",
                                         episode_attempt_id="previous")),
    ])
    assert result.outputs == []
    printed = capsys.readouterr().out
    assert "old-late: episode changed" in printed and "old-invalid: episode changed" in printed


def test_disabled_executor_ignores_actions(monkeypatch):
    result = run(monkeypatch, [(T0, "actions", actions((0, 1), (0, 5 * MS)))])
    assert result.outputs == []


# --- stop-and-go --------------------------------------------------------------


@pytest.mark.parametrize("points", [1, 3])
@pytest.mark.parametrize("upsample", [False, True])
def test_stop_and_go_completion_follows_the_final_commands(monkeypatch, points, upsample):
    result = run(monkeypatch, [
        (T0, "command", command("start", episode_attempt_id="attempt")),
        (T0, "actions", actions(range(points), [10 * MS * i for i in range(points)],
                                chunk_id="chunk", episode_attempt_id="attempt",
                                inference_mode="stop-and-go")),
    ], mode="switch", upsample=upsample, filter_mode="off")

    assert [r["status"] for r in result.receipts] == ["adopted", "completed"]
    name, done, metadata = result.outputs[-1]
    assert name == "receipt" and metadata == {"episode_attempt_id": "attempt"}
    assert [output[0] for output in result.outputs[-3:-1]] == [
        "move_position_right", "move_position_left"]
    last_command_ns = result.commands()[-1][0]
    # Completion repeats no plan: only when the final commands went out.
    assert done == {"chunk_id": "chunk", "status": "completed",
                    "timestamp_ns": last_command_ns, "received_timestamp_ns": T0}
    assert last_command_ns - T0 >= (points - 1) * 10 * MS
    assert result.receipts[0]["timestamp_ns"] == T0
    for arm in ("right", "left"):
        np.testing.assert_allclose(values(result, arm=arm)[-1], points - 1)


def test_only_stop_and_go_reports_completion(monkeypatch):
    result = run(monkeypatch, [START, (T0, "actions", actions((0, 1), (0, 5 * MS)))])
    assert [r["status"] for r in result.receipts] == ["adopted"]


def test_expired_stop_and_go_chunk_rejects_instead_of_deadlocking(monkeypatch):
    result = run(monkeypatch, [
        (T0, "command", command("start", episode_attempt_id="attempt")),
        (T0 + MS, "actions", actions((0, 1, 2), (1, 2, 3), chunk_id="chunk",
                                     takeover_timestamp_ns=1, episode_attempt_id="attempt",
                                     inference_mode="stop-and-go")),
    ])
    ((name, receipt, metadata),) = result.outputs
    assert name == "receipt" and metadata == {"episode_attempt_id": "attempt"}
    assert receipt["status"] == "rejected" and receipt["chunk_id"] == "chunk"
    assert receipt["rejection_reason"] == "selected window expired"


@pytest.mark.parametrize("name", ["stop", "intervene", "quit"])
def test_cancel_mid_chunk_does_not_report_completion(monkeypatch, name):
    result = run(monkeypatch, [
        START,
        (T0, "actions", actions((0, 1, 2), (0, 10 * MS, 20 * MS), inference_mode="stop-and-go")),
        (T0 + 5 * MS, "command", command(name)),
    ])
    assert [r["status"] for r in result.receipts] == ["adopted"]
    assert values(result) == [0]


def test_stop_clears_a_future_handoff(monkeypatch):
    rows = [T0 + t * MS for t in (500, 510)]
    result = run(monkeypatch, [
        START,
        (T0, "actions", actions((0,) * 5, [10 * MS * i for i in range(5)], chunk_id="old")),
        (T0 + 5 * MS, "actions", actions((9, 9), rows, based_on_chunk_id="old",
                                         takeover_timestamp_ns=T0 + 500 * MS)),
        (T0 + 100 * MS, "command", command("stop")),
    ])
    assert {metadata["chunk_id"] for _, metadata in result.named("move_position_right")} == {"old"}
    assert [(r["chunk_id"], r["status"]) for r in result.receipts] == [("old", "adopted")]


# --- filters ------------------------------------------------------------------


def test_filter_mode_off_sends_the_plan_unchanged(monkeypatch):
    result = run(monkeypatch, [
        START, (T0, "actions", actions((0, 1, 1, 0, 0), [33_333_333 * i for i in range(5)])),
    ], upsample=True, filter_mode="off")
    (plan,) = result.receipts
    sent = np.asarray([value["qpos"] for value, _ in result.named("move_position_right")],
                      dtype=np.float32)
    assert len(sent) > 5
    np.testing.assert_array_equal(sent, np.asarray(plan["plan_positions"], dtype=np.float32)[:, :8])


def test_filter_without_upsampling_is_disabled_with_a_warning(monkeypatch, capsys):
    result = run(monkeypatch, [START, (T0, "actions", actions((0, 5), (0, 10 * MS)))],
                 filter_mode="causal")
    assert values(result) == [0, 5]
    assert "filter requires upsample; disabling filter" in capsys.readouterr().out


@pytest.mark.parametrize("filter_mode", ["causal", "zero-phase", "one-euro"])
@pytest.mark.parametrize("filter_grippers", [True, False])
@pytest.mark.parametrize("arms", [["right"], ["left"], ["right", "left"]])
def test_feedback_stays_raw_while_final_output_is_filtered(
    monkeypatch, filter_mode, filter_grippers, arms
):
    result = run(monkeypatch, [
        START,
        (T0, "actions", actions((0, 1, 1, 0, 0), [33_333_333 * i for i in range(5)],
                                width=8 * len(arms), reset=True, cutoff_hz=80)),
    ], arms=arms, upsample=True, mode="switch", filter_mode=filter_mode, filter_cutoff_hz=8,
        filter_q=0.6, one_euro_min_cutoff_hz=5, one_euro_beta=0.5, one_euro_d_cutoff_hz=1,
        filter_grippers=filter_grippers)

    raw = np.asarray(result.receipts[0]["plan_positions"], dtype=np.float32)
    assert raw.shape == (35, 8 * len(arms))
    output = np.concatenate(
        [[value["qpos"] for value, _ in result.named(f"move_position_{arm}")] for arm in arms],
        axis=1,
    )
    for arm in {"right", "left"} - set(arms):
        assert not result.named(f"move_position_{arm}")
    assert not np.allclose(output[:, 0], raw[:, 0])
    reference = (OneEuroLowpass(250, min_cutoff=5, beta=0.5, d_cutoff=1)
                 if filter_mode == "one-euro" else BiquadLowpass(250, 8, Q=0.6))
    expected = (
        _zero_phase_commands(raw, reference, [])
        if filter_mode == "zero-phase"
        else np.asarray([reference.step(point) for point in raw])
    )
    if not filter_grippers:
        expected[:, 7::8] = raw[:, 7::8]
        np.testing.assert_array_equal(output[:, 7::8], raw[:, 7::8])
    np.testing.assert_allclose(output, expected, atol=1e-6)


def test_lowpass_reset_starts_at_new_pose():
    lowpass = BiquadLowpass(fs=250.0, fc=15.0)
    lowpass.step(np.array([0.0, 0.0], dtype=np.float32))
    new_pose = np.array([1.0, -1.0], dtype=np.float32)

    lowpass.reset_state(new_pose)

    np.testing.assert_allclose(lowpass.step(new_pose), new_pose, atol=1e-6)


def test_one_euro_fixed_cutoff_and_adaptive_response():
    fixed = OneEuroLowpass(250, min_cutoff=5, beta=0)
    adaptive = OneEuroLowpass(250, min_cutoff=5, beta=0.5)
    for lowpass in (fixed, adaptive):
        np.testing.assert_array_equal(lowpass.step([0.0]), [0.0])
    alpha = 1 / (1 + 250 / (2 * np.pi * 5))
    np.testing.assert_allclose(fixed.step([1.0]), [alpha], atol=1e-7)
    assert alpha < adaptive.step([1.0])[0] < 1
    values_ = np.array([adaptive.step([1.0])[0] for _ in range(100)])
    assert np.all(np.diff(values_) >= 0) and np.all(values_ <= 1)


def test_one_euro_joint_independence_and_reset():
    lowpass = OneEuroLowpass(250, beta=0.5)
    initial = np.array([0.0, 2.0], dtype=np.float32)
    lowpass.step(initial)
    lowpass.step([1.0, 2.0])
    assert lowpass.filtered[1] == 2 and lowpass.derivative[1] == 0
    np.testing.assert_array_equal(initial, [0.0, 2.0])
    lowpass.reset_state([3.0, -1.0])
    np.testing.assert_array_equal(lowpass.derivative, [0.0, 0.0])
    np.testing.assert_array_equal(lowpass.step([3.0, -1.0]), [3.0, -1.0])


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
    correlations = [np.corrcoef(expected[60:340, 0], positions[60 + s:340 + s, 0])[0, 1]
                    for s in range(-10, 11)]
    assert np.argmax(correlations) == 10
    for count in (1, 2):
        np.testing.assert_allclose(_zero_phase_commands(np.ones((count, 16)), lowpass, []), 1)


# --- inputs and outputs -------------------------------------------------------


def test_latest_queue_replaces_pending_action():
    queue = asyncio.Queue(maxsize=1)
    _put_latest(queue, "old")

    _put_latest(queue, "new")

    assert queue.qsize() == 1
    assert queue.get_nowait() == "new"


def test_command_has_priority_and_clears_pending_action():
    action_queue = asyncio.Queue(maxsize=1)
    command_queue = asyncio.Queue(maxsize=1)
    action_queue.put_nowait("stale action")
    stop_event = command("stop")
    command_queue.put_nowait(stop_event)

    event_id, event = asyncio.run(_next_input(action_queue, command_queue))

    assert event_id == "command"
    assert event is stop_event
    assert _apply_command(event, action_queue) is False
    assert action_queue.empty()


def test_start_command_enables_executor():
    action_queue = asyncio.Queue(maxsize=1)

    enabled = _apply_command(command("start"), action_queue)

    assert enabled is True


def test_qpos_output_uses_canonical_arm_payload():
    output = _qpos_output(np.array([1.0, 2.0], dtype=np.float32))

    assert output.type == QPOS_TYPE
    assert output.to_pylist() == [{"qpos": [1.0, 2.0]}]


# --- wall clock ---------------------------------------------------------------


def test_task_switch_clears_pending_old_chunk_without_arm_restart(capsys):
    """Run on the real clock and real queues: in-place task switch and restart fence."""
    def steady(value, count, **metadata):
        return actions((value,) * count, [10 * MS * i for i in range(count)], **metadata)

    def timed(value, takeover_ns, **metadata):
        return actions((value,) * 20, [takeover_ns + 10 * MS * i for i in range(20)],
                       takeover_timestamp_ns=takeover_ns, **metadata)

    async def scenario():
        action_queue, command_queue = asyncio.Queue(maxsize=1), asyncio.Queue()
        first, accepted, next_accepted = (asyncio.Event() for _ in range(3))
        outputs, receipts = [], []

        class Node:
            def send_output(self, name, value, metadata):
                if name == "receipt":
                    receipts.append((value[0].as_py(), metadata))
                elif name == "move_position_right":
                    outputs.append(metadata["chunk_id"])
                    {"a": first, "b": accepted, "c": next_accepted}[metadata["chunk_id"]].set()

        command_queue.put_nowait(command("start", episode_attempt_id="a"))
        task = asyncio.create_task(_main_executor(
            Node(), action_queue, command_queue,
            Settings(arms=["right"], upsample=True, filter_mode="off", mode="blend")))
        try:
            await asyncio.sleep(0)
            action_queue.put_nowait(steady(0, 100, chunk_id="a", based_on_chunk_id="",
                                           reset=True, episode_attempt_id="a"))
            await asyncio.wait_for(first.wait(), 1)
            action_queue.put_nowait(timed(5, time.time_ns() + 40 * MS, chunk_id="old-pending",
                                          based_on_chunk_id="a", episode_attempt_id="a"))
            await asyncio.sleep(.01)
            action_queue.put_nowait(timed(1, time.time_ns() + 150 * MS, chunk_id="b",
                                          based_on_chunk_id="", episode_attempt_id="b"))
            await asyncio.sleep(.06)
            assert set(outputs) == {"a"}  # Keep the active plan, never adopt old pending work.
            await asyncio.wait_for(accepted.wait(), 1)
            assert set(outputs) == {"a", "b"}
            receipt, metadata = receipts[-1]
            assert receipt["chunk_id"] == "b" and metadata["episode_attempt_id"] == "b"
            assert receipt["plan_positions"][0][0] == 1  # New task is reset, not blended with A.
            command_queue.put_nowait(command("start", episode_attempt_id="c"))
            await asyncio.sleep(.02)  # Start publishes nothing; give the loop time to apply it.
            count = len(outputs)
            action_queue.put_nowait(steady(3, 3, chunk_id="old-late", based_on_chunk_id="",
                                           reset=True, episode_attempt_id="b"))
            await asyncio.sleep(.01)
            assert len(outputs) == count
            action_queue.put_nowait(steady(2, 20, chunk_id="c", based_on_chunk_id="",
                                           reset=True, episode_attempt_id="c"))
            await asyncio.wait_for(next_accepted.wait(), 1)
            assert receipts[-1][1]["episode_attempt_id"] == "c"
            assert [receipt["chunk_id"] for receipt, _ in receipts] == ["a", "b", "c"]
            assert {receipt["status"] for receipt, _ in receipts} == {"adopted"}
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert "old-late: episode changed" in capsys.readouterr().out
