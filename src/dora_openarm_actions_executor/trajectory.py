"""Common trajectory timing and handoff, independent of the policy algorithm."""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from scipy.interpolate import PchipInterpolator


# Every metadata key the executor reads, with the one type it may have.
_METADATA_TYPES = {
    "chunk_id": (str, "a string"),
    "prior_chunk_id": (str, "a string"),
    "episode_attempt_id": (str, "a string"),
    "start_attempt_id": (str, "a string"),
    "reset": (bool, "a bool"),
    "takeover_deadline_ns": (int, "an integer"),
}


def metadata_fault(metadata):
    """Say which key of an `actions` metadata has the wrong type, or None."""
    for key, (kind, name) in _METADATA_TYPES.items():
        # Exact type: a bool is not accepted as an integer.
        if key in metadata and type(metadata[key]) is not kind:
            return f"{key} must be {name}"
    return None


class ChunkError(ValueError):
    """An `actions` input that violates the input contract."""


def _parts(metadata):
    """Read `(name, size)` of every part of an action row from the metadata."""
    try:
        parts = tuple(
            zip(metadata["action_parts"], metadata["action_part_sizes"], strict=True)
        )
    except (KeyError, TypeError, ValueError):
        parts = ()
    names = [name for name, _ in parts]
    if (
        not parts
        or len(set(names)) != len(names)
        or any(type(name) is not str for name in names)
        or any(type(size) is not int or size < 1 for _, size in parts)
    ):
        raise ChunkError(
            "metadata needs action_parts, a list of distinct names, and "
            "action_part_sizes, a positive integer for each"
        )
    return parts


def _interpolate(times_ns, values, sample_ns):
    """Evaluate shape-preserving PCHIP at absolute times, holding both end poses."""
    values = np.asarray(values, dtype=np.float32)
    sample_ns = np.asarray(sample_ns, dtype=np.int64)
    if len(values) == 1:
        return np.repeat(values, len(sample_ns), axis=0)
    # Seconds relative to the first knot: epoch nanoseconds exceed float64 precision.
    knots = (times_ns - times_ns[0]) / 1e9
    samples = (np.clip(sample_ns, times_ns[0], times_ns[-1]) - times_ns[0]) / 1e9
    interpolator = PchipInterpolator(knots, values, axis=0, extrapolate=False)
    return interpolator(samples).astype(np.float32)


def _control_grid(times_ns, values, start_ns, step_ns):
    """Resample on the control grid from `start_ns`; the last sample is the exact final pose."""
    steps = max(0, (int(times_ns[-1]) - start_ns + step_ns - 1) // step_ns)
    sample_ns = start_ns + np.arange(steps + 1, dtype=np.int64) * step_ns
    # Keep the command period fixed; a sample past the horizon holds the final pose.
    output = _interpolate(times_ns, values, sample_ns)
    output[-1] = values[-1]
    return sample_ns, output


def _continue_old(old, times_ns, values, start_ns, step_ns):
    """Lead the new rows after `start_ns` with the old plan's points up to it.

    The old plan's point on `start_ns` and the one a period earlier become the
    first knots, so the resampled plan leaves the old one at its position and
    along its direction. Rows at or before `start_ns` are replaced by them.
    """
    later = times_ns > start_ns
    lead = np.array([start_ns - step_ns, start_ns], dtype=np.int64)
    lead = lead[lead >= old.times_ns[0]]
    if not later.any() or lead.size == 0:
        return times_ns, values
    return (
        np.concatenate((lead, times_ns[later])),
        np.concatenate((_interpolate(old.times_ns, old.values, lead), values[later])),
    )


def _policy_rows(times_ns, values, now_ns):
    """Command one point now, then every remaining row at its own time point."""
    future = times_ns > now_ns
    sample_ns = np.concatenate(([now_ns], times_ns[future])).astype(np.int64)
    first = _interpolate(times_ns, values, sample_ns[:1])
    return sample_ns, np.concatenate((first, values[future])).astype(np.float32)


def _blend_trajectories(old, sample_ns, current, duration_ns=None):
    """Mix the old trajectory, read by time, into the head of the new one."""
    limit = int(old.times_ns[-1] - sample_ns[0])
    if limit < 0 or duration_ns == 0:
        return current, 0
    if duration_ns is not None:
        limit = min(limit, duration_ns)
    elapsed = sample_ns - sample_ns[0]
    # The window rounds up to the first new point at or after its end.
    count = min(len(current), int(np.searchsorted(elapsed, limit, side="left")) + 1)
    weights = np.ones((count, 1), dtype=np.float32)
    if count > 1:
        weights[:, 0] = 1.0 - elapsed[:count] / elapsed[count - 1]
    previous = _interpolate(old.times_ns, old.values, sample_ns[:count])
    output = current.copy()
    output[:count] = previous * weights + current[:count] * (1.0 - weights)
    return output, count


def _hold(old, cursor):
    """Return the old plan cut off at its last commanded point, held for ever."""
    last = max(cursor, 1)
    return replace(
        old,
        values=old.values[last - 1 : last],
        times_ns=np.array([np.iinfo(np.int64).max]),
    )


@dataclass
class Chunk:
    """Parsed input or an adopted, pre-filter control trajectory.

    `values` holds the action's fields side by side, in the order of `fields`;
    every field is resampled, joined and filtered like the others. Each field
    is made of the same `parts`, one per arm, in column order. `times_ns`
    holds one time per row. A parsed timed chunk and every adopted trajectory
    use absolute Unix nanoseconds; a parsed untimed chunk uses offsets from
    zero that are anchored when it is adopted.
    """

    values: np.ndarray
    times_ns: np.ndarray
    fields: tuple  # the fields' names, in column order
    parts: tuple  # (name, size) of every part of one field, in column order
    timed: bool
    metadata: dict
    deadline_ns: int | None = None  # adopted later than this: rejected
    received_ns: int | None = None  # when the reader took the chunk from Dora
    owner: object = None  # the input event, kept while its buffers are read

    @cached_property
    def width(self):
        """Number of values in one field."""
        return sum(size for _, size in self.parts)

    def columns(self, name):
        """Return the column range of one field."""
        start = self.fields.index(name) * self.width
        return slice(start, start + self.width)

    @cached_property
    def grippers(self):
        """Columns of every field's grippers: the last value of each part."""
        last = np.cumsum([size for _, size in self.parts]) - 1
        return np.concatenate(
            [last + index * self.width for index in range(len(self.fields))]
        )

    @cached_property
    def commands(self):
        """`(part, columns)` of the qpos that each part is commanded with."""
        commands, start = [], self.columns("qpos").start
        for name, size in self.parts:
            commands.append((name, slice(start, start + size)))
            start += size
        return commands

    @property
    def takeover_ns(self):
        """Earliest adoption: the first row's time for a timed chunk, else on arrival."""
        return int(self.times_ns[0]) if self.timed else 0

    @classmethod
    def from_event(cls, event):
        """Parse and validate the value of one `actions` input; raise ChunkError on a violation.

        The metadata is taken as it is: `metadata_fault` has to have passed it.
        """
        value, metadata = event["value"], event["metadata"]
        rows = len(value)
        if rows == 0:
            raise ChunkError("no action rows")
        try:
            # A null time turns the column into floats and fails the integer check.
            times = value.field("timestamp_ns").to_numpy(zero_copy_only=False)
            action = value.field("action")
            fields = tuple(field.name for field in action.type)
            columns = [
                np.asarray(action.field(name).flatten(), dtype=np.float32)
                for name in fields
            ]
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ChunkError(
                f"value is not rows of {{timestamp_ns, action}}: {error}"
            ) from None
        if "qpos" not in fields:
            raise ChunkError("action needs a qpos field")
        parts = _parts(metadata)
        width = sum(size for _, size in parts)
        for name, column in zip(fields, columns):
            if column.size != rows * width:
                raise ChunkError(
                    f"action.{name} rows must hold {width} values each, "
                    "the sum of action_part_sizes"
                )
        for name, column in zip(fields, columns):
            # A null counts as well: Arrow hands it over as NaN.
            if not np.isfinite(column).all():
                raise ChunkError(f"action.{name} must hold finite values only")
        if times.dtype.kind not in "iu":
            raise ChunkError("timestamp_ns must be integers")
        times = times.astype(np.int64)
        if times[0] < 0:
            raise ChunkError("timestamp_ns must not be negative")
        if np.any(np.diff(times) <= 0):
            raise ChunkError("timestamp_ns must be strictly increasing")
        timed = bool(times[0] > 0)
        deadline = metadata.get("takeover_deadline_ns")
        if deadline is not None and not timed:
            raise ChunkError("takeover_deadline_ns requires absolute times")
        return cls(
            values=np.concatenate(
                [column.reshape(rows, width) for column in columns], axis=1
            ),
            times_ns=times,
            fields=fields,
            parts=parts,
            timed=timed,
            metadata=metadata,
            deadline_ns=deadline,
            received_ns=event.get("received_ns"),
            owner=event,
        )


class TrajectoryScheduler:
    """One active trajectory and one pending chunk for both handoff modes."""

    def __init__(self):
        """Start without an active episode or trajectory."""
        self.active = self.pending = None
        self.attempt_id = self.start_id = None
        self.cursor = self.blend_steps = 0
        self.blended_chunk_id = None
        # What the adopted receipt reports: the active plan, led by the rows
        # the old plan commanded before it when it joined a running plan.
        self.reported = None

    def clear(self, metadata):
        """Discard the current and pending trajectories on a lifecycle command."""
        self.active = self.pending = None
        # The command's episode: what a chunk has to name as its Start, and the
        # episode of the plans until a chunk names another one.
        self.start_id = self.attempt_id = metadata.get("episode_attempt_id")
        self.cursor = self.blend_steps = 0
        self.blended_chunk_id = None
        self.reported = None

    def from_another_start(self, metadata):
        """Whether the chunk was asked for under another Start than the last one."""
        return (
            self.start_id is not None
            and metadata.get("start_attempt_id") != self.start_id
        )

    def submit(self, chunk):
        """Fence off another Start's chunks; accept task changes from the action stream.

        A new episode under the same Start is joined like any other chunk: only
        the chunk's own `reset` says that it was not computed from the plan.
        """
        metadata = chunk.metadata
        if self.from_another_start(metadata):
            return "another start"
        if "prior_chunk_id" in metadata and not metadata.get("reset"):
            # "" names the state without any plan. A plan without an id has no
            # name, so no prior can claim to come from it.
            current_id = (
                ""
                if self.active is None
                else self.active.metadata.get("chunk_id") or None
            )
            if metadata["prior_chunk_id"] != current_id:
                return "execution plan changed"
        if self.active is not None and (chunk.fields, chunk.parts) != (
            self.active.fields,
            self.active.parts,
        ):
            # The filter and the joins carry every column from plan to plan.
            return "action layout changed"
        self.pending = chunk
        return None

    def take(self, now_ns, lead_ns=0):
        """Return a due chunk or a rejection; an invalid result leaves the old plan active.

        Building a plan takes about `lead_ns`. A chunk whose plan would not be
        ready before the old plan's next command waits until that command is out.
        """
        chunk = self.pending
        if chunk is None or now_ns < chunk.takeover_ns:
            return None, None
        due = self.next_timestamp_ns
        if lead_ns and due is not None and now_ns + lead_ns > due:
            return None, None
        self.pending = None
        if chunk.deadline_ns is not None and now_ns > chunk.deadline_ns:
            return chunk, "late beyond tolerance"
        if chunk.timed and now_ns > chunk.times_ns[-1]:
            return chunk, "selected window expired"
        return chunk, None

    def adopt(self, chunk, now_ns, mode, duration_ns, step_ns=None, lead_ns=0):
        """Place the chunk on the wall clock, then apply only the selected handoff.

        `blend` mixes the old plan into the head of the new one. `switch` with
        `step_ns` interpolates on from the old plan's last points; without
        `step_ns` it starts on the new rows as they are. A reset chunk was not
        computed from the old plan: in either mode the rest of that plan is
        dropped and the new one is blended in from its last commanded point.
        An old plan that has finished is not joined at all.

        With `step_ns` the trajectory is resampled on the control grid, whose
        points are the multiples of `step_ns` whatever the arrival time: the
        plan starts on the first grid point that is at least `lead_ns` (the
        time building it takes) away and that the old plan has not commanded.
        Without it the plan starts now and each remaining row keeps its own
        time point.
        """
        start_ns = (
            now_ns if step_ns is None else self._grid_start(now_ns + lead_ns, step_ns)
        )
        knots = chunk.times_ns if chunk.timed else start_ns + chunk.times_ns
        old = self.active
        # Only a plan that is still running is joined. A finished one has left the
        # arm at rest on its last command, and the new chunk starts as it is.
        join = None
        if self.running:
            join = "reset" if chunk.metadata.get("reset") else mode
        if step_ns is None:
            sample_ns, current = _policy_rows(knots, chunk.values, start_ns)
        elif join == "switch":
            sample_ns, current = _control_grid(
                *_continue_old(old, knots, chunk.values, start_ns, step_ns),
                start_ns,
                step_ns,
            )
        else:
            sample_ns, current = _control_grid(knots, chunk.values, start_ns, step_ns)
        self.blend_steps = 0
        if join == "reset":
            old = _hold(old, self.cursor)
        if join in ("blend", "reset"):
            current, self.blend_steps = _blend_trajectories(
                old, sample_ns, current, duration_ns
            )
        self.blended_chunk_id = (
            old.metadata.get("chunk_id") if self.blend_steps else None
        )
        self.active = replace(chunk, values=current, times_ns=sample_ns, timed=True)
        self.reported = self.active
        if join in ("blend", "switch"):
            # The old plan's rows that were commanded and lie before the new first row.
            rows = min(self.cursor, int(np.searchsorted(old.times_ns, sample_ns[0])))
            self.reported = replace(
                self.active,
                times_ns=np.concatenate((old.times_ns[:rows], sample_ns)),
                values=np.concatenate((old.values[:rows], current)),
            )
        attempt = chunk.metadata.get("episode_attempt_id")
        if attempt is not None:
            self.attempt_id = attempt
        self.cursor = 0

    def _grid_start(self, ready_ns, step_ns):
        """First grid point at or after `ready_ns` that the old plan has not commanded."""
        start = -(-ready_ns // step_ns) * step_ns
        if self.active is not None and self.cursor:
            start = max(start, int(self.active.times_ns[self.cursor - 1]) + step_ns)
        return start

    @property
    def running(self):
        """Whether the active plan still has commands to send."""
        return self.active is not None and self.cursor < len(self.active.values)

    @property
    def next_timestamp_ns(self):
        """Next unsent command time, or None while holding the final command."""
        return int(self.active.times_ns[self.cursor]) if self.running else None
