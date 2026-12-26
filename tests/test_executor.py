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
    # Absolute times: one interpolated point on arrival, the past skipped, the rest as given.
    result = run(
        monkeypatch, [START, (T0 + 25 * MS, "actions", actions((0, 1, 2, 3, 4), ROWS))]
    )
    assert offsets(result) == [25, 30, 40]
    np.testing.assert_allclose(values(result), [2.5, 3, 4], atol=1e-6)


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
    # A chunk arriving between grid points starts on the next one; the past is skipped.
    result = run(
        monkeypatch,
        [START, (T0 + 25 * MS, "actions", actions((0, 1, 2, 3, 4), ROWS))],
        control_hz=250,
        filter_mode="off",
    )
    assert offsets(result) == [28, 32, 36, 40]
    np.testing.assert_allclose(values(result), [2.8, 3.2, 3.6, 4], atol=1e-5)


def test_each_arm_gets_the_qpos_of_its_part(monkeypatch):
    def sent(parts, **settings):
        width = sum(size for _, size in parts)
        row = pa.array([[float(i) for i in range(width)]], type=pa.list_(pa.float32()))
        chunk = actions((0,), (0,), parts=parts)
        chunk["value"] = pa.StructArray.from_arrays(
            [
                pa.array([0], type=pa.int64()),
                pa.StructArray.from_arrays([row], names=["qpos"]),
            ],
            names=["timestamp_ns", "action"],
        )
        result = run(monkeypatch, [START, (T0, "actions", chunk)], **settings)
        commands = {
            name: value["qpos"]
            for name, value, _ in result.outputs
            if name != "receipt"
        }
        return commands, [r.get("rejection_reason") for r in result.receipts]

    # The parts say where each arm's values are, whatever their order and size.
    assert sent((("left", 3), ("right", 5)))[0] == {
        "move_position_left": [0, 1, 2],
        "move_position_right": [3, 4, 5, 6, 7],
    }
    assert sent((("left", 8),), arms=["left"])[0] == {
        "move_position_left": list(range(8))
    }
    # Values for an arm this executor does not drive are never dealt out to another.
    assert sent((("right", 8), ("left", 8)), arms=["left"]) == (
        {},
        [
            "invalid chunk: action_parts ['right', 'left'] are not the arms ['left']",
        ],
    )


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
    labels = [metadata for _, metadata in result.named("move_position_right")[3:]]
    assert all(metadata["chunk_id"] == "new" for metadata in labels)
    blended = [metadata.get("blended_chunk_id") for metadata in labels]
    if mode == "blend":
        # The old plan, read at 12 and 16 ms (1.2 and 1.6), fades out over 8 ms.
        np.testing.assert_allclose(new[:3], [1.2, 0.5 * 1.6 + 0.5 * 10, 10], atol=1e-5)
        # The commands inside the blend window name the plan mixed in; later ones do not.
        assert blended[:3] == ["old"] * 3 and set(blended[3:]) == {None}
    else:
        # The curve starts on the old plan's point at 12 ms and goes on to the new rows.
        np.testing.assert_allclose([new[0], new[-1]], [1.2, 10], atol=1e-5)
        assert all(a <= b for a, b in zip(new, new[1:]))
        assert set(blended) == {None}
        return
    # Without a duration the old plan fades out over all that is left of it:
    # from 12 ms to its end at 40 ms, eight commands.
    whole = run(
        monkeypatch,
        [
            START,
            (T0, "actions", actions((0, 4), (0, 40 * MS), chunk_id="old")),
            (T0 + 10 * MS, "actions", actions((10, 10), (0, 40 * MS))),
        ],
        control_hz=250,
        filter_mode="off",
    )
    new = values(whole, "new")
    labels = [m.get("blended_chunk_id") for _, m in whole.named("move_position_right")]
    assert labels.count("old") == 8
    # Half-way through (24 ms) the old plan (2.4) still has 4/7 of the weight.
    np.testing.assert_allclose(
        [new[0], new[3], new[7]], [1.2, (4 * 2.4 + 3 * 10) / 7, 10], atol=1e-5
    )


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
                    prior_chunk_id="old",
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
            actions(
                (0, 4),
                (0, 40 * MS),
                chunk_id="old",
                episode_attempt_id="a",
                start_attempt_id="a",
            ),
        ),
        (
            T0 + 10 * MS,
            "actions",
            actions(
                (10, 10),
                (0, 40 * MS),
                episode_attempt_id="b",
                start_attempt_id="a",
                reset=True,
            ),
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
            (10, 10),
            (0, 40 * MS),
            episode_attempt_id="b",
            start_attempt_id="a",
            prior_chunk_id="old",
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


def test_rejected_chunks_get_a_receipt_and_change_nothing(monkeypatch):
    result = run(
        monkeypatch,
        [
            START,
            (
                T0 + 10 * MS,
                "actions",
                actions((0, 1), (T0, T0 + 5 * MS), chunk_id="expired"),
            ),
            (T0 + 20 * MS, "actions", actions((0, 1), (0, 0), chunk_id="invalid")),
            (
                T0 + 22 * MS,
                "actions",
                actions((0, 1), (0, 5), chunk_id="stale", prior_chunk_id="gone"),
            ),
            (T0 + 23 * MS, "actions", actions((5, 6), (0, 5 * MS), chunk_id="good")),
            # Accepted until 45 ms but arriving at 48 ms.
            (
                T0 + 48 * MS,
                "actions",
                actions(
                    (0, 1, 2),
                    [T0 + t * MS for t in (40, 50, 60)],
                    chunk_id="late",
                    takeover_deadline_ns=T0 + 45 * MS,
                ),
            ),
        ],
    )
    assert [
        (r["chunk_id"], r["status"], r.get("rejection_reason")) for r in result.receipts
    ] == [
        ("expired", "rejected", "selected window expired"),
        (
            "invalid",
            "rejected",
            "invalid chunk: timestamp_ns must be strictly increasing",
        ),
        ("stale", "rejected", "execution plan changed"),
        ("good", "adopted", None),
        ("good", "completed", None),
        ("late", "rejected", "late beyond tolerance"),
    ]
    # Only the valid chunk moved the arms.
    assert values(result) == [5, 6] and offsets(result) == [23, 28]


def test_metadata_of_the_wrong_type_is_refused_with_a_receipt(monkeypatch):
    """A key of the wrong type refuses the chunk; its receipt still fits the receipt table."""
    rows = [T0 + 500 * MS, T0 + 510 * MS]
    result = run(
        monkeypatch,
        [
            (T0, "command", command("start", episode_attempt_id="a")),
            # First after Start: not taken for another episode, which gets no receipt.
            (
                T0 + 10 * MS,
                "actions",
                actions((1, 2), rows, chunk_id="episode", episode_attempt_id=7),
            ),
            (
                T0 + 11 * MS,
                "actions",
                actions((1, 2), rows, chunk_id=7, episode_attempt_id="a"),
            ),
            # A bool is not an integer.
            (
                T0 + 12 * MS,
                "actions",
                actions(
                    (1, 2),
                    rows,
                    chunk_id="deadline",
                    episode_attempt_id="a",
                    takeover_deadline_ns=True,
                ),
            ),
        ],
    )
    assert [
        (r["chunk_id"], r["status"], r["rejection_reason"], metadata)
        for r, metadata in result.named("receipt")
    ] == [
        (chunk_id, "rejected", f"invalid chunk: {fault}", {"episode_attempt_id": "a"})
        for chunk_id, fault in (
            ("episode", "episode_attempt_id must be a string"),
            ("", "chunk_id must be a string"),
            ("deadline", "takeover_deadline_ns must be an integer"),
        )
    ]
    assert not result.commands()


def test_a_plan_without_an_id_plays_but_cannot_be_named_as_a_prior(monkeypatch):
    """Without chunk_id the chunk is played; a chunk naming any prior plan is then refused."""
    nameless = actions((1, 1, 1), (0, 20 * MS, 40 * MS))
    del nameless["metadata"]["chunk_id"]
    result = run(
        monkeypatch,
        [
            START,
            (T0 + 10 * MS, "actions", nameless),
            # "" claims that there was no plan at all, which is not the case.
            (
                T0 + 20 * MS,
                "actions",
                actions((5, 5), (0, 20 * MS), chunk_id="next", prior_chunk_id=""),
            ),
        ],
    )
    assert [
        (receipt["chunk_id"], receipt["status"]) for receipt in result.receipts
    ] == [
        ("", "adopted"),
        ("next", "rejected"),
        ("", "completed"),
    ]
    assert result.receipts[1]["rejection_reason"] == "execution plan changed"
    assert all(
        "chunk_id" not in metadata
        for _, metadata in result.named("move_position_right")
    )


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
                    start_attempt_id="attempt",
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
        "plan": adopted["plan"],
    }
    # The plan has the rows of an `actions` input, one per command.
    assert [row["timestamp_ns"] for row in adopted["plan"]] == [
        when for when, _ in sent
    ]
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
    # A key has one type in every receipt, whatever the others hold.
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
            "plan": pa.list_(
                pa.struct(
                    [
                        ("timestamp_ns", pa.int64()),
                        ("action", pa.struct([("qpos", pa.list_(pa.float32()))])),
                    ]
                )
            ),
        },
        common,
    ]


def test_receipt_of_a_joined_plan_leads_with_what_the_old_plan_commanded(monkeypatch):
    def plan_of(new, **settings):
        result = run(
            monkeypatch,
            [
                START,
                (T0, "actions", actions((0, 4), (0, 40 * MS), chunk_id="old")),
                new,
            ],
            mode="switch",
            control_hz=250,
            filter_mode="off",
            **settings,
        )
        (receipt,) = (
            r
            for r in result.receipts
            if r["chunk_id"] == "new" and r["status"] == "adopted"
        )
        rows = [
            ((row["timestamp_ns"] - T0) / MS, row["action"]["qpos"][0])
            for row in receipt["plan"]
        ]
        return (receipt["timestamp_ns"] - T0) / MS, rows, result

    # The plan is one trajectory: the old plan's commands at 0, 4 and 8 ms, then
    # the new plan from its takeover at 12 ms, which `timestamp_ns` points at.
    takeover, rows, result = plan_of(
        (T0 + 10 * MS, "actions", actions((10, 10), (0, 40 * MS)))
    )
    assert takeover == 12
    assert [when for when, _ in rows[:5]] == [0, 4, 8, 12, 16]
    np.testing.assert_allclose(
        [value for _, value in rows[:3]], [0, 0.4, 0.8], atol=1e-6
    )
    np.testing.assert_allclose(
        [value for when, value in rows if when >= takeover],
        values(result, "new"),
        atol=1e-6,
    )
    # A reset chunk was not computed from the old plan, and a finished plan has
    # left the arm at rest: neither is part of the new trajectory.
    for new in (
        (T0 + 10 * MS, "actions", actions((10, 10), (0, 40 * MS), reset=True)),
        (T0 + 100 * MS, "actions", actions((10, 10), (0, 40 * MS))),
    ):
        takeover, rows, _ = plan_of(new)
        assert rows[0][0] == takeover


def test_every_action_field_is_handled_like_qpos_and_only_qpos_is_commanded(
    monkeypatch,
):
    def played(more):
        return run(
            monkeypatch,
            [
                START,
                (
                    T0,
                    "actions",
                    actions((0, 4), (0, 40 * MS), more=more, chunk_id="old"),
                ),
                (T0 + 10 * MS, "actions", actions((10, 6), (0, 40 * MS), more=more)),
            ],
            mode="blend",
            control_hz=250,
            filter_mode="causal",
            blend_duration_ms=8,
        )

    result = played(("qvel",))
    # The harness negates qvel: resampled and blended like qpos, it stays its mirror
    # image over the whole reported trajectory, the old plan's rows included.
    (receipt,) = (
        r
        for r in result.receipts
        if r["chunk_id"] == "new" and r["status"] == "adopted"
    )
    qpos, qvel = (
        np.asarray([row["action"][name] for row in receipt["plan"]])
        for name in ("qpos", "qvel")
    )
    assert qpos.shape == qvel.shape and qpos[0, 0] != qpos[-1, 0]
    np.testing.assert_allclose(qvel, -qpos, atol=1e-6)
    # The arms get qpos alone, exactly as without the other field.
    assert {name for name, _, _ in result.outputs} == {
        "move_position_right",
        "move_position_left",
        "receipt",
    }
    alone = played(())
    assert result.commands() == alone.commands()
    assert all(
        len(value["qpos"]) == 8 for value, _ in result.named("move_position_left")
    )


def test_a_chunk_laid_out_differently_from_the_plan_is_rejected(monkeypatch):
    # The filter state and the joins carry every column from one plan to the next:
    # another field, or the arms in another order, cannot be joined to it.
    result = run(
        monkeypatch,
        [
            START,
            (T0, "actions", actions((0, 4), (0, 40 * MS), chunk_id="old")),
            (T0 + 10 * MS, "actions", actions((10, 10), (0, 40 * MS), more=("qvel",))),
            (
                T0 + 12 * MS,
                "actions",
                actions(
                    (10, 10),
                    (0, 40 * MS),
                    parts=(("left", 8), ("right", 8)),
                    chunk_id="swapped",
                ),
            ),
            # Start forgets the plan, and with it its layout.
            (T0 + 100 * MS, "command", command("start")),
            (
                T0 + 100 * MS,
                "actions",
                actions((1, 2), (0, 40 * MS), more=("qvel",), chunk_id="next"),
            ),
        ],
        control_hz=250,
        filter_mode="off",
    )
    assert [
        (r["chunk_id"], r["status"], r.get("rejection_reason")) for r in result.receipts
    ] == [
        ("old", "adopted", None),
        ("new", "rejected", "action layout changed"),
        ("swapped", "rejected", "action layout changed"),
        ("old", "completed", None),
        ("next", "adopted", None),
        ("next", "completed", None),
    ]
    assert values(result, "old")[-1] == pytest.approx(4)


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
                actions((9, 9), [T0 + 500 * MS, T0 + 510 * MS], prior_chunk_id="old"),
            ),
            (T0 + 25 * MS, "command", command("stop")),
        ],
    )
    assert offsets(result) == [0, 10, 20]
    assert [(r["chunk_id"], r["status"]) for r in result.receipts] == [
        ("old", "adopted")
    ]
    # A chunk asked for under another Start is ignored without a receipt, whenever it
    # comes. A new episode under this Start is taken as it is; its receipt names it.
    result = run(
        monkeypatch,
        [
            (T0, "command", command("start", episode_attempt_id="a")),
            (
                T0 + MS,
                "actions",
                actions(
                    (0, 1),
                    (0, 5 * MS),
                    chunk_id="stale",
                    episode_attempt_id="previous",
                    start_attempt_id="previous",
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
                    start_attempt_id="a",
                ),
            ),
            (
                T0 + 12 * MS,
                "actions",
                actions(
                    (9, 9),
                    (0, 5 * MS),
                    chunk_id="late",
                    episode_attempt_id="previous",
                    start_attempt_id="previous",
                    reset=True,
                ),
            ),
            (
                T0 + 15 * MS,
                "actions",
                actions(
                    (1, 2),
                    (T0, T0 + 5 * MS),
                    chunk_id="b",
                    episode_attempt_id="b",
                    start_attempt_id="a",
                ),
            ),
        ],
    )
    assert [(r["chunk_id"], r["status"], m) for r, m in result.named("receipt")] == [
        ("a", "adopted", {"episode_attempt_id": "a"}),
        ("b", "rejected", {"episode_attempt_id": "b"}),
        ("a", "completed", {"episode_attempt_id": "a"}),
    ]
    assert 9 not in values(result)
    # The task may change before the first plan: the chunk names the new episode
    # and still the Start it was asked for under, and is played.
    result = run(
        monkeypatch,
        [
            (T0, "command", command("start", episode_attempt_id="a")),
            (
                T0 + MS,
                "actions",
                actions(
                    (3, 4),
                    (0, 5 * MS),
                    chunk_id="b",
                    episode_attempt_id="b",
                    start_attempt_id="a",
                    reset=True,
                ),
            ),
        ],
    )
    assert [(r["chunk_id"], r["status"], m) for r, m in result.named("receipt")] == [
        ("b", "adopted", {"episode_attempt_id": "b"}),
        ("b", "completed", {"episode_attempt_id": "b"}),
    ]
    assert values(result) == [3, 4]


def test_a_resume_plays_again_after_an_intervention(monkeypatch):
    # The plan the intervention cut is not taken up: the Resume's first chunk
    # starts on its own rows, as after a Start.
    result = run(
        monkeypatch,
        [
            (T0, "command", command("start", episode_attempt_id="a")),
            (
                T0,
                "actions",
                actions(
                    (0,) * 5,
                    [10 * MS * i for i in range(5)],
                    chunk_id="a",
                    episode_attempt_id="a",
                    start_attempt_id="a",
                ),
            ),
            (T0 + 15 * MS, "command", command("intervene")),
            (T0 + 100 * MS, "command", command("resume", episode_attempt_id="c")),
            (
                T0 + 100 * MS,
                "actions",
                actions(
                    (7, 8),
                    (0, 10 * MS),
                    chunk_id="c",
                    episode_attempt_id="c",
                    start_attempt_id="c",
                ),
            ),
        ],
    )
    assert [(r["chunk_id"], r["status"]) for r in result.receipts] == [
        ("a", "adopted"),
        ("c", "adopted"),
        ("c", "completed"),
    ]
    assert values(result) == [0, 0, 7, 8]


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

    plan = np.asarray(
        [row["action"]["qpos"] for row in result.receipts[0]["plan"]], dtype=np.float32
    )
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
