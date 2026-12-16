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
from collections import deque
import sys
import time

import dora
import numpy as np
import pyarrow as pa
from scipy.signal import sosfiltfilt

from dora_openarm_actions_executor import config
from dora_openarm_actions_executor.trajectory import (
    Chunk,
    ChunkError,
    TrajectoryScheduler,
)

QPOS_TYPE = pa.struct([("qpos", pa.list_(pa.float32()))])
START_COMMANDS = {"start"}
STOP_COMMANDS = {"stop", "intervene", "quit"}


# Tustin bilinear transform based biquad low-pass filter
class BiquadLowpass:
    """Biquad low-pass filter for smoothing outputs."""

    def __init__(self, fs, fc, Q=0.5):
        """Initialize the biquad low-pass filter with sampling frequency, cutoff frequency, and Q factor."""
        fs = float(fs)
        fc = float(fc)
        Q = float(Q)
        w0 = 2 * np.pi * fc / fs
        cosw0 = np.cos(w0)
        alpha = np.sin(w0) / (2 * Q)
        a0 = 1 + alpha
        self.b0 = ((1 - cosw0) / 2) / a0
        self.b1 = (1 - cosw0) / a0
        self.b2 = ((1 - cosw0) / 2) / a0
        self.a1 = (-2 * cosw0) / a0
        self.a2 = (1 - alpha) / a0
        self.x1 = None
        self.x2 = None
        self.y1 = None
        self.y2 = None

    def reset_state(self, initial_x):
        """Reset the filter state with the initial input value."""
        initial_x = np.asarray(initial_x, dtype=np.float32)
        self.x1 = initial_x.copy()
        self.x2 = initial_x.copy()
        self.y1 = initial_x.copy()
        self.y2 = initial_x.copy()

    def step(self, x):
        """Apply one step of the biquad low-pass filter to the input x."""
        x = np.asarray(x, dtype=np.float32)
        if self.x1 is None:
            self.reset_state(x)
        y = (
            self.b0 * x
            + self.b1 * self.x1
            + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2
        )
        self.x2, self.x1 = self.x1, x
        self.y2, self.y1 = self.y1, y
        return y.astype(np.float32)


class OneEuroLowpass:
    """Per-joint One Euro filter on the fixed control-rate grid."""

    def __init__(self, fs, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        """Configure the base cutoff and speed-dependent cutoff increase."""
        self.fs, self.min_cutoff, self.beta = float(fs), float(min_cutoff), float(beta)
        self.derivative_alpha = self._alpha(float(d_cutoff))
        self.filtered = self.derivative = None

    def _alpha(self, cutoff):
        return 1.0 / (1.0 + self.fs / (2.0 * np.pi * cutoff))

    def reset_state(self, initial_x):
        """Start at the new reference without retaining its predecessor's speed."""
        self.filtered = np.array(initial_x, dtype=np.float64, copy=True)
        self.derivative = np.zeros_like(self.filtered)

    def step(self, x):
        """Update only for an emitted control point, independently per joint."""
        x = np.asarray(x, dtype=np.float64)
        if self.filtered is None:
            self.reset_state(x)
            return self.filtered.astype(np.float32)
        # Match the reference algorithm's derivative from the previous filtered value.
        velocity = (x - self.filtered) * self.fs
        self.derivative += self.derivative_alpha * (velocity - self.derivative)
        cutoff = self.min_cutoff + self.beta * np.abs(self.derivative)
        self.filtered += self._alpha(cutoff) * (x - self.filtered)
        return self.filtered.astype(np.float32)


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


def _receipt_array(value, plan, extra):
    """Build one receipt; a plan goes in from its arrays, without Python lists."""
    fields = {name: pa.array([item]) for name, item in value.items()}
    if plan is not None:
        rows, width = plan.positions.shape
        whole = np.array([0, rows], dtype=np.int32)
        fields["plan_timestamps_ns"] = pa.ListArray.from_arrays(
            whole, pa.array(plan.times_ns)
        )
        fields["plan_positions"] = pa.ListArray.from_arrays(
            whole,
            pa.ListArray.from_arrays(
                np.arange(0, rows * width + 1, width, dtype=np.int32),
                pa.array(plan.positions.reshape(-1).astype(np.float64)),
            ),
        )
    fields.update((name, pa.array([item])) for name, item in extra.items())
    return pa.StructArray.from_arrays(list(fields.values()), names=list(fields))


def _zero_phase_commands(positions, lowpass, history):
    """Filter known future points with raw past context, never feeding outputs back."""
    context = np.concatenate((np.asarray(history), positions)) if history else positions
    sos = [[lowpass.b0, lowpass.b1, lowpass.b2, 1.0, lowpass.a1, lowpass.a2]]
    filtered = sosfiltfilt(sos, context, axis=0, padlen=min(9, len(context) - 1))
    return filtered[len(history):].astype(np.float32)


async def _main_executor(node, action_queue, command_queue, settings):
    arms, mode, filter_mode = settings.arms, settings.mode, settings.filter_mode
    control_hz, filter_grippers = settings.control_hz, settings.filter_grippers
    use_upsample = settings.upsample
    use_filter = filter_mode != "off"
    if not use_upsample and use_filter:
        print("Warning: filter requires upsample; disabling filter.", flush=True)
        use_filter = False
    filter_settings = (
        f"min_cutoff_hz={settings.one_euro_min_cutoff_hz}, beta={settings.one_euro_beta}, "
        f"d_cutoff_hz={settings.one_euro_d_cutoff_hz}"
        if filter_mode == "one-euro"
        else f"filter_cutoff_hz={settings.filter_cutoff_hz}, filter_q={settings.filter_q}"
    )
    print(
        f"actions-executor mode={mode}, blend_duration_ms={settings.blend_duration_ms}, "
        f"upsample={use_upsample}, filter={filter_mode if use_filter else 'off'}, "
        f"{filter_settings}, filter_grippers={filter_grippers}",
        flush=True,
    )
    duration_ns = (
        None
        if settings.blend_duration_ms is None
        else round(settings.blend_duration_ms * 1e6)
    )
    control_interval = int(1e9 / control_hz)
    scheduler = TrajectoryScheduler()
    enabled = False
    lowpass = None
    filter_history = filtered_positions = None
    command_metadata = {}
    build_ns = 0

    def receipt(metadata, status, timestamp_ns, plan=None, **extra):
        # One message per chunk event. Keys that do not apply are left out, so
        # Arrow never sees a None inside the struct.
        value = {
            "chunk_id": metadata.get("chunk_id", ""),
            "status": status,
            "timestamp_ns": int(timestamp_ns),
        }
        if "executor_received_timestamp_ns" in metadata:
            value["received_timestamp_ns"] = metadata["executor_received_timestamp_ns"]
        # The receipt belongs to its chunk's episode, whatever runs by now.
        attempt_id = metadata.get("episode_attempt_id", scheduler.attempt_id)
        node.send_output(
            "receipt",
            _receipt_array(value, plan, extra),
            {} if attempt_id is None else {"episode_attempt_id": attempt_id},
        )

    def reject(metadata, reason):
        print(f"Dropped chunk={metadata.get('chunk_id')}: {reason}", flush=True)
        if reason != "episode changed":
            receipt(metadata, "rejected", time.time_ns(), rejection_reason=reason)

    def send_due():
        """Send the active plan's command if its grid point has come."""
        next_ns = scheduler.next_timestamp_ns
        if next_ns is None or time.time_ns() < next_ns:
            return
        active, i_step = scheduler.active, scheduler.cursor
        position = active.positions[i_step]
        if lowpass is not None:
            if filter_mode == "zero-phase":
                filter_history.append(position.copy())
                position = filtered_positions[i_step]
            else:
                position = lowpass.step(position)
            if not filter_grippers:
                position[7::8] = active.positions[i_step, 7::8]
        output_metadata = {**command_metadata, "timestamp": time.time_ns()}
        if (
            scheduler.blended_chunk_id is not None
            and i_step < scheduler.blend_steps
        ):
            output_metadata["blended_chunk_id"] = scheduler.blended_chunk_id
        offset = 0
        for arm in ("right", "left"):
            if arm in arms:
                node.send_output(
                    f"move_position_{arm}",
                    _qpos_output(position[offset : offset + 8]),
                    output_metadata,
                )
                offset += 8
        scheduler.cursor += 1
        if i_step == 0:
            # After the command, so that building the receipt never delays it.
            # RTC consumes pre-filter targets; filtering the prior again causes drift.
            receipt(
                active.metadata,
                "adopted",
                active.times_ns[0],
                plan=active,
                blend_policy_points=scheduler.blend_policy_points,
            )
        if (scheduler.cursor == len(active.positions)
                and active.metadata.get("inference_mode") == "stop-and-go"):
            # Both arms' final commands have been sent. Hold those targets until
            # the next chunk; this is not a physical joint-settling acknowledgement.
            receipt(active.metadata, "completed", time.time_ns())

    while True:
        if (
            not command_queue.empty()
            or not action_queue.empty()
            or (scheduler.pending is None and scheduler.next_timestamp_ns is None)
        ):
            event_id, event = await _next_input(action_queue, command_queue)
            if event_id == "command":
                new_enabled = _apply_command(event, action_queue)
                if new_enabled is not None:
                    enabled = new_enabled
                    scheduler.clear(event.get("metadata", {}))
                    lowpass = None
                    filter_history = filtered_positions = None
                continue
            if not enabled:
                continue
            try:
                chunk = Chunk.from_event(event)
            except ChunkError as error:
                metadata = event["metadata"]
                reject(
                    metadata,
                    "episode changed"
                    if scheduler.episode_changed(metadata)
                    else f"invalid chunk: {error}",
                )
            else:
                reason = scheduler.submit(chunk)
                if reason:
                    reject(chunk.metadata, reason)

        # The old plan's due command goes out before any new plan is built.
        send_due()
        now_ns = time.time_ns()
        # Waiting for the next command only helps while it is less than half a period away.
        chunk, reason = scheduler.take(now_ns, min(build_ns, control_interval // 2))
        if reason:
            reject(chunk.metadata, reason)
        elif chunk is not None:
            scheduler.adopt(
                chunk,
                now_ns,
                mode,
                duration_ns,
                control_interval if use_upsample else None,
                build_ns,
            )
            if use_filter and lowpass is None:
                if filter_mode == "one-euro":
                    lowpass = OneEuroLowpass(
                        control_hz,
                        settings.one_euro_min_cutoff_hz,
                        settings.one_euro_beta,
                        settings.one_euro_d_cutoff_hz,
                    )
                else:
                    lowpass = BiquadLowpass(
                        fs=control_hz, fc=settings.filter_cutoff_hz, Q=settings.filter_q
                    )
                if filter_mode == "zero-phase":
                    filter_history = deque(
                        maxlen=max(9, int(3 * control_hz / settings.filter_cutoff_hz))
                    )
            if chunk.metadata.get("reset") and lowpass is not None:
                lowpass.reset_state(scheduler.active.positions[0])
                if filter_history is not None:
                    filter_history.clear()
            if lowpass is not None and filter_mode == "zero-phase":
                filtered_positions = _zero_phase_commands(
                    scheduler.active.positions, lowpass, filter_history
                )
            command_metadata = {}
            chunk_id = chunk.metadata.get("chunk_id")
            if chunk_id is not None:
                command_metadata.update(
                    chunk_id=chunk_id,
                    blend_duration_ns=scheduler.blend_duration_ns,
                    blend_policy_points=scheduler.blend_policy_points,
                )
                if "executor_received_timestamp_ns" in chunk.metadata:
                    command_metadata["executor_received_timestamp_ns"] = chunk.metadata[
                        "executor_received_timestamp_ns"
                    ]
            # How long building a plan takes here: rises at once, falls slowly.
            elapsed_ns = time.time_ns() - now_ns
            build_ns = max(elapsed_ns, (9 * build_ns + elapsed_ns) // 10)
            # A plan whose first grid point has already come starts right away.
            send_due()

        deadlines = []
        if scheduler.next_timestamp_ns is not None:
            deadlines.append(scheduler.next_timestamp_ns)
        if scheduler.pending is not None:
            deadlines.append(scheduler.pending.takeover_ns)
        if deadlines:
            delay_ns = max(0, min(deadlines) - time.time_ns())
            await asyncio.sleep(min(delay_ns, control_interval) / 1e9)


async def _main_dora(node, action_queue, command_queue, executor_task):
    while True:
        event = await asyncio.to_thread(node.next)
        if event["type"] != "INPUT":
            break

        # Main process
        if event["id"] == "actions":
            event["metadata"] = dict(event["metadata"])
            event["metadata"]["executor_received_timestamp_ns"] = time.time_ns()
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
