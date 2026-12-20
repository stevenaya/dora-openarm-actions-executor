"""Run the executor loop on a simulated clock, without a robot or Dora daemon."""

import asyncio

import numpy as np
import pyarrow as pa
import pytest

from dora_openarm_actions_executor import main as executor
from dora_openarm_actions_executor.config import Settings

MS = 1_000_000
# Unless a test names a control rate: each row at its own time, sent as it is.
RAW = {"control_hz": None, "filter_mode": "off"}
T0 = (
    1_700_000_000_000_000_000  # An epoch-sized instant: float64 cannot hold it exactly.
)


BOTH_ARMS = (("right", 8), ("left", 8))


def actions(values, timestamps_ns, parts=BOTH_ARMS, more=(), **metadata):
    """Build one `actions` input whose row i holds `values[i]` in every joint.

    Each field named in `more` holds the negated values, at the same width.
    """
    names = ["qpos", *more]
    width = sum(size for _, size in parts)
    action = pa.StructArray.from_arrays(
        [
            pa.array(
                [[float(value) * sign] * width for value in values],
                type=pa.list_(pa.float32()),
            )
            for sign in [1.0] + [-1.0] * len(more)
        ],
        names=names,
    )
    return {
        "value": pa.StructArray.from_arrays(
            [pa.array([int(t) for t in timestamps_ns], type=pa.int64()), action],
            names=["timestamp_ns", "action"],
        ),
        "metadata": {
            "chunk_id": "new",
            "action_parts": [name for name, _ in parts],
            "action_part_sizes": [size for _, size in parts],
            **metadata,
        },
    }


def command(name, **metadata):
    """Build one lifecycle `command` input."""
    return {"value": pa.array([name]), "metadata": metadata}


class Run:
    """Outputs of one simulated run, in send order."""

    def __init__(self, outputs, arrays, times):
        """Keep `(name, value, metadata)`, the Arrow array and the send time of every output."""
        self.outputs = outputs
        self.arrays = arrays
        self.times = times

    def named(self, name):
        """Return `(value, metadata)` of every output with this name."""
        return [
            (value, metadata)
            for output, value, metadata in self.outputs
            if output == name
        ]

    @property
    def receipts(self):
        """Every `receipt` value, in send order."""
        return [value for value, _ in self.named("receipt")]

    def commands(self, arm="right", chunk_id=None):
        """Return `(send time, first joint)` of this arm's commands."""
        return [
            (when, value["qpos"][0])
            for when, (output, value, metadata) in zip(self.times, self.outputs)
            if output == f"move_position_{arm}"
            and (chunk_id is None or metadata.get("chunk_id") == chunk_id)
        ]


def run(monkeypatch, timeline, **settings):
    """Feed `(time_ns, "command" | "actions", event)` items and run until idle.

    The clock only moves when the executor sleeps or waits for input. A sleep
    lasts exactly as long as requested unless an input arrives first, so
    command and arrival times are exact.
    """
    if settings.get("control_hz") is None:
        settings = {**RAW, **settings}
    now = [T0]
    outputs, arrays, times = [], [], []
    waiting = sorted(timeline, key=lambda item: item[0])
    action_queue, command_queue = asyncio.Queue(), asyncio.Queue()

    def deliver():
        # A lifecycle command clears queued actions, so later inputs wait behind it.
        while waiting and waiting[0][0] <= now[0] and command_queue.empty():
            _, kind, event = waiting.pop(0)
            if kind == "actions":
                # The Dora reader stamps arrival and keeps only the newest chunk.
                event["received_ns"] = now[0]
                executor._put_latest(action_queue, event)
            else:
                command_queue.put_nowait(event)

    async def next_input(*_):
        deliver()
        while command_queue.empty() and action_queue.empty():
            if not waiting:
                raise asyncio.CancelledError
            now[0] = max(now[0], waiting[0][0])
            deliver()
        if not command_queue.empty():
            return "command", command_queue.get_nowait()
        return "actions", action_queue.get_nowait()

    async def sleep(seconds):
        wake = now[0] + max(1, round(seconds * 1e9))
        if waiting and now[0] < waiting[0][0] < wake:
            wake = waiting[0][0]  # An input wakes the loop at its own arrival time.
        now[0] = wake
        deliver()

    class Node:
        def send_output(self, name, value, metadata):
            outputs.append((name, value.to_pylist()[0], dict(metadata)))
            arrays.append((name, value))
            times.append(now[0])

    monkeypatch.setattr(executor, "_next_input", next_input)
    monkeypatch.setattr(executor.time, "time_ns", lambda: now[0])
    monkeypatch.setattr(executor.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            executor._main_executor(
                Node(), action_queue, command_queue, Settings(**settings)
            )
        )
    return Run(outputs, arrays, times)


def first_joint(receipt, field="qpos"):
    """Return one field's first joint over the receipt's own plan.

    The old plan's rows that lead a joined plan are left out: the plan's own
    rows start at the receipt's `timestamp_ns`.
    """
    return np.asarray(
        [
            row["action"][field][0]
            for row in receipt["plan"]
            if row["timestamp_ns"] >= receipt["timestamp_ns"]
        ]
    )
