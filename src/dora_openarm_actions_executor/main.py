# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Node to execute timestamped actions."""

import asyncio
import sys
import time

import dora
import numpy as np
import pyarrow as pa

from dora_openarm_actions_executor import config, filters
from dora_openarm_actions_executor.trajectory import (
    Chunk,
    ChunkError,
    metadata_fault,
    TrajectoryScheduler,
)

QPOS_TYPE = pa.struct([("qpos", pa.list_(pa.float32()))])
START_COMMANDS = {"start"}
STOP_COMMANDS = {"stop", "intervene", "quit"}
_POLL_NS = 4_000_000


def _clear_queue(queue):
    while not queue.empty():
        queue.get_nowait()


def _put_latest(queue, event):
    _clear_queue(queue)
    queue.put_nowait(event)


async def _next_input(action_queue, command_queue):
    if not command_queue.empty():
        return "command", command_queue.get_nowait()
    if not action_queue.empty():
        return "actions", action_queue.get_nowait()

    action_task = asyncio.create_task(action_queue.get())
    command_task = asyncio.create_task(command_queue.get())
    try:
        done, _ = await asyncio.wait(
            {action_task, command_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
    finally:
        for task in (action_task, command_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(action_task, command_task, return_exceptions=True)

    if command_task in done:
        if action_task in done:
            action_task.result()
        return "command", command_task.result()
    return "actions", action_task.result()


def _apply_command(event, action_queue):
    command = event["value"][0].as_py()
    if command in START_COMMANDS:
        enabled = True
    elif command in STOP_COMMANDS:
        enabled = False
    else:
        return None

    _clear_queue(action_queue)
    print(
        f"actions-executor command={command}: reset state, enabled={enabled}",
        flush=True,
    )
    return enabled


def _qpos_output(position):
    return pa.array(
        [{"qpos": np.asarray(position, dtype=np.float32)}],
        type=QPOS_TYPE,
    )


# The receipt's text fields; every other scalar is an int64 time or period.
_RECEIPT_TEXT = {"chunk_id", "status", "rejection_reason"}


def _receipt_scalar(name, item):
    # The type is given: left to guess it, pyarrow looks for pandas on every call.
    kind = pa.string() if name in _RECEIPT_TEXT else pa.int64()
    return pa.array([item], type=kind)


def _rows(values, width):
    """Rows of equal width as an Arrow list column, built from the array itself."""
    rows = len(values)
    return pa.ListArray.from_arrays(
        np.arange(0, rows * width + 1, width, dtype=np.int32),
        pa.array(np.ascontiguousarray(values, dtype=np.float32).reshape(-1)),
    )


def _receipt_array(value, plan, before):
    """Build one receipt; a plan goes in from its arrays, without Python lists.

    The plan has the rows of an `actions` input: `{timestamp_ns, action}`.
    `before`, the old plan's commanded rows up to the takeover, leads it.
    """
    fields = {name: _receipt_scalar(name, item) for name, item in value.items()}
    if plan is not None:
        times, values = plan.times_ns, plan.values
        if before is not None:
            times = np.concatenate((before[0], times))
            values = np.concatenate((before[1], values))
        action = pa.StructArray.from_arrays(
            [
                _rows(values[:, plan.columns(name)], width)
                for name, width in plan.fields
            ],
            names=[name for name, _ in plan.fields],
        )
        fields["plan"] = pa.ListArray.from_arrays(
            np.array([0, len(times)], dtype=np.int32),
            pa.StructArray.from_arrays(
                [pa.array(times.astype(np.int64, copy=False)), action],
                names=["timestamp_ns", "action"],
            ),
        )
    return pa.StructArray.from_arrays(list(fields.values()), names=list(fields))


def _gripper_columns(fields):
    """Columns of every field's grippers: the last of each arm's eight values."""
    columns, start = [], 0
    for _, width in fields:
        columns.extend(range(start + 7, start + width, 8))
        start += width
    return columns


class _Executor:
    """Plays adopted plans on the wall clock and reports what became of every chunk."""

    def __init__(self, node, settings):
        self.node, self.settings = node, settings
        # The control grid's period; None commands each row at its own time.
        self.grid_ns = (
            None if settings.control_hz is None else int(1e9 / settings.control_hz)
        )
        # How long the loop sleeps at most before it looks at its inputs again.
        self.period_ns = self.grid_ns or _POLL_NS
        self.blend_ns = (
            None
            if settings.blend_duration_ms is None
            else round(settings.blend_duration_ms * 1e6)
        )
        self.scheduler = TrajectoryScheduler()
        self.enabled = False
        self.lowpass = filters.build(settings)
        self.command_metadata = {}
        self.last_sent = None
        # How long building a plan takes on this machine, measured as it runs.
        self.build_ns = 0

    def receipt(
        self,
        metadata,
        received_ns,
        status,
        timestamp_ns,
        plan=None,
        before=None,
        **more,
    ):
        """Publish one message for the chunk that came with `metadata` at `received_ns`."""
        # A refused chunk may carry anything under these two keys.
        chunk_id = metadata.get("chunk_id")
        attempt_id = metadata.get("episode_attempt_id")
        # Keys that do not apply are left out, so Arrow never sees a None inside the struct.
        value = {
            "chunk_id": chunk_id if isinstance(chunk_id, str) else "",
            "status": status,
            "timestamp_ns": int(timestamp_ns),
        }
        if received_ns is not None:
            value["received_timestamp_ns"] = received_ns
        if self.grid_ns is not None:
            value["control_period_ns"] = self.grid_ns
        value.update(more)
        # The receipt belongs to its chunk's episode, whatever runs by now.
        if not isinstance(attempt_id, str):
            attempt_id = self.scheduler.attempt_id
        self.node.send_output(
            "receipt",
            _receipt_array(value, plan, before),
            {} if attempt_id is None else {"episode_attempt_id": attempt_id},
        )

    def reject(self, metadata, received_ns, reason):
        """Drop a chunk; every reason but a stale episode is reported."""
        print(f"Dropped chunk={metadata.get('chunk_id')}: {reason}", flush=True)
        if reason != "episode changed":
            self.receipt(
                metadata,
                received_ns,
                "rejected",
                time.time_ns(),
                rejection_reason=reason,
            )

    def lifecycle(self, event, action_queue):
        """Apply a Start or Stop command: forget every plan and the filter state."""
        enabled = _apply_command(event, action_queue)
        if enabled is None:
            return
        self.enabled = enabled
        self.scheduler.clear(event.get("metadata", {}))
        self.lowpass = filters.build(self.settings)

    def submit(self, event):
        """Queue a new chunk as the pending one, or reject it.

        The metadata is checked first: a key of the wrong type must not pass for
        another episode, which is dropped without a receipt.
        """
        metadata = event["metadata"]
        fault = metadata_fault(metadata)
        if fault:
            reason = f"invalid chunk: {fault}"
        elif self.scheduler.episode_changed(metadata):
            reason = "episode changed"
        else:
            try:
                reason = self.scheduler.submit(Chunk.from_event(event))
            except ChunkError as error:
                reason = f"invalid chunk: {error}"
        if reason:
            self.reject(metadata, event.get("received_ns"), reason)

    def send_due(self):
        """Send the active plan's next command if its time has come."""
        scheduler = self.scheduler
        next_ns = scheduler.next_timestamp_ns
        if next_ns is None or time.time_ns() < next_ns:
            return
        active, index = scheduler.active, scheduler.cursor
        # Every field goes through the filter; only qpos is sent to the arms.
        values = active.values[index]
        if self.lowpass is not None:
            values = self.lowpass.step(values)
            if not self.settings.filter_grippers:
                grippers = _gripper_columns(active.fields)
                values[grippers] = active.values[index, grippers]
        position = values[active.columns("qpos")]
        # Dora stamps the send time itself; the command only says where it comes from.
        metadata = dict(self.command_metadata)
        if scheduler.blended_chunk_id is not None and index < scheduler.blend_steps:
            metadata["blended_chunk_id"] = scheduler.blended_chunk_id
        offset = 0
        for arm in ("right", "left"):
            if arm in self.settings.arms:
                self.node.send_output(
                    f"move_position_{arm}",
                    _qpos_output(position[offset : offset + 8]),
                    metadata,
                )
                offset += 8
        scheduler.cursor += 1
        self.last_sent = values
        if index == 0:
            # After the command, so that building the receipt never delays it.
            # RTC consumes pre-filter targets; filtering the prior again causes drift.
            # `timestamp_ns` is the plan's own first row: the old plan's rows
            # that lead it in the receipt all come before it.
            self.receipt(
                active.metadata,
                active.received_ns,
                "adopted",
                active.times_ns[0],
                plan=active,
                before=scheduler.before,
            )
        if not scheduler.running:
            # Both arms' final commands have been sent. Hold those targets until
            # the next chunk; this is not a physical joint-settling acknowledgement.
            self.receipt(
                active.metadata, active.received_ns, "completed", time.time_ns()
            )

    def adopt_pending(self):
        """Turn the pending chunk into the active plan once it is due, or reject it."""
        scheduler, settings = self.scheduler, self.settings
        now_ns = time.time_ns()
        # Waiting for the next command only helps while it is less than half a period away.
        chunk, reason = scheduler.take(now_ns, min(self.build_ns, self.period_ns // 2))
        if reason:
            self.reject(chunk.metadata, chunk.received_ns, reason)
        if reason or chunk is None:
            return
        if (
            self.lowpass is not None
            and scheduler.active is not None
            and not scheduler.running
        ):
            # The old plan has finished: the arm rests on the last command sent.
            # Keep that position in the filter and drop its memory of the motion.
            self.lowpass.reset_state(self.last_sent)
        scheduler.adopt(
            chunk,
            now_ns,
            settings.mode,
            self.blend_ns,
            self.grid_ns,
            self.build_ns,
        )
        chunk_id = chunk.metadata.get("chunk_id")
        self.command_metadata = {"chunk_id": chunk_id} if chunk_id else {}
        # Rises at once, falls slowly.
        elapsed_ns = time.time_ns() - now_ns
        self.build_ns = max(elapsed_ns, (9 * self.build_ns + elapsed_ns) // 10)
        # A plan whose first command is already due starts right away.
        self.send_due()

    async def run(self, action_queue, command_queue):
        """Serve inputs and the command clock until cancelled."""
        scheduler = self.scheduler
        while True:
            idle = scheduler.pending is None and scheduler.next_timestamp_ns is None
            if idle or not command_queue.empty() or not action_queue.empty():
                event_id, event = await _next_input(action_queue, command_queue)
                if event_id == "command":
                    self.lifecycle(event, action_queue)
                    continue
                if not self.enabled:
                    continue
                self.submit(event)

            # The old plan's due command goes out before any new plan is built.
            self.send_due()
            self.adopt_pending()

            deadlines = []
            if scheduler.next_timestamp_ns is not None:
                deadlines.append(scheduler.next_timestamp_ns)
            if scheduler.pending is not None:
                deadlines.append(scheduler.pending.takeover_ns)
            if deadlines:
                delay_ns = max(0, min(deadlines) - time.time_ns())
                await asyncio.sleep(min(delay_ns, self.period_ns) / 1e9)


async def _main_executor(node, action_queue, command_queue, settings):
    print(
        f"actions-executor mode={settings.mode}, "
        f"blend_duration_ms={settings.blend_duration_ms}, "
        f"control_hz={settings.control_hz}, {filters.describe(settings)}",
        flush=True,
    )
    await _Executor(node, settings).run(action_queue, command_queue)


async def _main_dora(node, action_queue, command_queue, executor_task):
    while True:
        event = await asyncio.to_thread(node.next)
        if event["type"] != "INPUT":
            break

        if event["id"] == "actions":
            event["received_ns"] = time.time_ns()
            _put_latest(action_queue, event)
        elif event["id"] == "command":
            _put_latest(command_queue, event)
    executor_task.cancel()


async def _main_async(settings):
    node = dora.Node()
    action_queue = asyncio.Queue(maxsize=1)
    command_queue = asyncio.Queue(maxsize=1)
    executor_task = asyncio.create_task(
        _main_executor(node, action_queue, command_queue, settings)
    )
    dora_task = asyncio.create_task(
        _main_dora(node, action_queue, command_queue, executor_task)
    )

    try:
        await executor_task
    except asyncio.CancelledError:
        pass
    await dora_task


def main():
    """Execute timestamped actions, configured by the `EXECUTOR` environment variable."""
    if sys.argv[1:]:
        raise SystemExit(
            "dora-openarm-actions-executor takes no command-line arguments; "
            f"put its settings in the {config.ENV_VAR} environment variable"
        )
    try:
        settings = config.load()
    except config.ConfigError as error:
        raise SystemExit(str(error)) from None
    asyncio.run(_main_async(settings))


if __name__ == "__main__":
    main()
