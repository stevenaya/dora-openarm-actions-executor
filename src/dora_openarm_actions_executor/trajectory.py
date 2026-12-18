"""Common trajectory timing and handoff, independent of the policy algorithm."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import PchipInterpolator


class ChunkError(ValueError):
    """An `actions` input that violates the input contract."""


def _interpolate(times_ns, positions, sample_ns):
    """Evaluate shape-preserving PCHIP at absolute times, holding both end poses."""
    positions = np.asarray(positions, dtype=np.float32)
    sample_ns = np.asarray(sample_ns, dtype=np.int64)
    if len(positions) == 1:
        return np.repeat(positions, len(sample_ns), axis=0)
    # Seconds relative to the first knot: epoch nanoseconds exceed float64 precision.
    knots = (times_ns - times_ns[0]) / 1e9
    samples = (np.clip(sample_ns, times_ns[0], times_ns[-1]) - times_ns[0]) / 1e9
    interpolator = PchipInterpolator(knots, positions, axis=0, extrapolate=False)
    return interpolator(samples).astype(np.float32)


def _control_grid(times_ns, positions, start_ns, step_ns):
    """Resample on the control grid from `start_ns`; the last sample is the exact final pose."""
    steps = max(0, (int(times_ns[-1]) - start_ns + step_ns - 1) // step_ns)
    sample_ns = start_ns + np.arange(steps + 1, dtype=np.int64) * step_ns
    # Keep the command period fixed; a sample past the horizon holds the final pose.
    output = _interpolate(times_ns, positions, sample_ns)
    output[-1] = positions[-1]
    return sample_ns, output


def _continue_old(old, times_ns, positions, start_ns, step_ns):
    """Lead the new rows after `start_ns` with the old plan's points up to it.

    The old plan's point on `start_ns` and the one a period earlier become the
    first knots, so the resampled plan leaves the old one at its position and
    along its direction. Rows at or before `start_ns` are replaced by them.
    """
    later = times_ns > start_ns
    lead = np.array([start_ns - step_ns, start_ns], dtype=np.int64)
    lead = lead[lead >= old.times_ns[0]]
    if not later.any() or lead.size == 0:
        return times_ns, positions
    return (
        np.concatenate((lead, times_ns[later])),
        np.concatenate(
            (_interpolate(old.times_ns, old.positions, lead), positions[later])
        ),
    )


def _policy_rows(times_ns, positions, now_ns):
    """Command one point now, then every remaining row at its own time point."""
    future = times_ns > now_ns
    sample_ns = np.concatenate(([now_ns], times_ns[future])).astype(np.int64)
    first = _interpolate(times_ns, positions, sample_ns[:1])
    return sample_ns, np.concatenate((first, positions[future])).astype(np.float32)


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
    previous = _interpolate(old.times_ns, old.positions, sample_ns[:count])
    output = current.copy()
    output[:count] = previous * weights + current[:count] * (1.0 - weights)
    return output, count


def _hold(old, cursor):
    """Return the old plan cut off at its last commanded point, held for ever."""
    last = max(cursor, 1)
    return replace(
        old,
        positions=old.positions[last - 1 : last],
        times_ns=np.array([np.iinfo(np.int64).max]),
    )


@dataclass
class Chunk:
    """Parsed input or an adopted, pre-filter control trajectory.

    `times_ns` holds one time per row of `positions`. A parsed timed chunk and
    every adopted trajectory use absolute Unix nanoseconds; a parsed untimed
    chunk uses offsets from zero that are anchored when it is adopted.
    """

    positions: np.ndarray
    times_ns: np.ndarray
    timed: bool
    metadata: dict
    deadline_ns: int | None = None  # taken over later than this: rejected
    owner: object = None

    @property
    def takeover_ns(self):
        """Earliest adoption: the first row's time for a timed chunk, else on arrival."""
        return int(self.times_ns[0]) if self.timed else 0

    @classmethod
    def from_event(cls, event):
        """Parse and validate one `actions` input; raise ChunkError on a violation."""
        value, metadata = event["value"], event["metadata"]
        rows = len(value)
        if rows == 0:
            raise ChunkError("no action rows")
        try:
            positions = np.asarray(value.flatten(), dtype=np.float32)
            width = len(value[0])
        except (AttributeError, TypeError, ValueError) as error:
            raise ChunkError(f"value is not list<float32> rows: {error}") from None
        if width == 0 or positions.size != rows * width:
            raise ChunkError("action rows must be non-empty and of equal length")
        if "row_timestamps_ns" not in metadata:
            raise ChunkError("missing row_timestamps_ns")
        times = np.asarray(metadata["row_timestamps_ns"])
        if times.ndim != 1:
            raise ChunkError("row_timestamps_ns must be a list")
        if len(times) != rows:
            raise ChunkError(
                f"row_timestamps_ns has {len(times)} entries for {rows} action rows"
            )
        if times.dtype.kind not in "iu":
            raise ChunkError("row_timestamps_ns must be integers")
        times = times.astype(np.int64)
        if times[0] < 0:
            raise ChunkError("row_timestamps_ns must not be negative")
        if np.any(np.diff(times) <= 0):
            raise ChunkError("row_timestamps_ns must be strictly increasing")
        timed = bool(times[0] > 0)
        deadline = metadata.get("takeover_deadline_ns")
        if deadline is not None and not timed:
            raise ChunkError("takeover_deadline_ns requires absolute row_timestamps_ns")
        return cls(
            positions.reshape(rows, width),
            times,
            timed,
            metadata,
            None if deadline is None else int(deadline),
            event,
        )


class TrajectoryScheduler:
    """One active trajectory and one pending chunk for both handoff modes."""

    def __init__(self):
        """Start without an active episode or trajectory."""
        self.active = self.pending = None
        self.attempt_id = None
        self.cursor = self.blend_steps = 0
        self.blend_duration_ns = self.blend_policy_points = 0
        self.blended_chunk_id = None

    def clear(self, metadata):
        """Discard the current and pending trajectories on a lifecycle command."""
        self.active = self.pending = None
        self.attempt_id = metadata.get("episode_attempt_id")
        self.cursor = self.blend_steps = 0
        self.blend_duration_ns = self.blend_policy_points = 0
        self.blended_chunk_id = None

    def episode_changed(self, metadata):
        """Whether Start fenced this chunk off before any trajectory was adopted."""
        return (
            self.active is None
            and self.attempt_id is not None
            and metadata.get("episode_attempt_id") != self.attempt_id
        )

    def submit(self, chunk):
        """Fence Start's first chunk, then accept task changes from the ordered action stream.

        A new episode on a running plan is joined like any other chunk: only the
        chunk's own `reset` says that it was not computed from that plan.
        """
        metadata = chunk.metadata
        if self.episode_changed(metadata):
            return "episode changed"
        current_id = (
            self.active.metadata.get("chunk_id", "") if self.active is not None else ""
        )
        if (
            "based_on_chunk_id" in metadata
            and not metadata.get("reset")
            and metadata["based_on_chunk_id"] != current_id
        ):
            return "execution plan changed"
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
        # Where on the chunk's own times it would be taken over.
        at_ns = self.resume_ns(chunk)
        if at_ns is None:
            at_ns = now_ns
        if chunk.deadline_ns is not None and at_ns > chunk.deadline_ns:
            return chunk, "late beyond tolerance"
        if chunk.timed and at_ns > chunk.times_ns[-1]:
            return chunk, "selected window expired"
        return chunk, None

    def resume_ns(self, chunk):
        """Where a timed chunk is taken up when no plan is running, else None.

        The arm has waited since the old plan's last command, so the chunk goes
        on from that time on its own rows, or from its first row if that is later
        or there has been no plan.
        """
        if not chunk.timed or self.running:
            return None
        first = int(chunk.times_ns[0])
        return (
            first if self.active is None else max(first, int(self.active.times_ns[-1]))
        )

    def adopt(self, chunk, now_ns, mode, duration_ns, step_ns=None, lead_ns=0):
        """Place the chunk on the wall clock, then apply only the selected handoff.

        `blend` mixes the old plan into the head of the new one. `switch` with
        `step_ns` interpolates on from the old plan's last points; without
        `step_ns` it starts on the new rows as they are. A reset chunk was not
        computed from the old plan: in either mode the rest of that plan is
        dropped and the new one is blended in from its last commanded point.
        An old plan that has finished is not joined at all. A timed chunk that
        follows it is moved later as a whole, so that the row at `resume_ns`
        is the one played first: the time the arm spent waiting is not skipped.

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
        resume_ns = self.resume_ns(chunk)
        if not chunk.timed:
            knots = start_ns + chunk.times_ns
        elif resume_ns is None:
            knots = chunk.times_ns
        else:
            knots = chunk.times_ns + (start_ns - resume_ns)
        old = self.active
        # Only a plan that is still running is joined. A finished one has left the
        # arm at rest on its last command, and the new chunk starts as it is.
        join = None
        if self.running:
            join = "reset" if chunk.metadata.get("reset") else mode
        if step_ns is None:
            sample_ns, current = _policy_rows(knots, chunk.positions, start_ns)
        elif join == "switch":
            sample_ns, current = _control_grid(
                *_continue_old(old, knots, chunk.positions, start_ns, step_ns),
                start_ns,
                step_ns,
            )
        else:
            sample_ns, current = _control_grid(
                knots, chunk.positions, start_ns, step_ns
            )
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
        self.blend_duration_ns = (
            int(sample_ns[self.blend_steps - 1] - start_ns) if self.blend_steps else 0
        )
        # The chunk's own policy time points inside the blend window, ends included.
        self.blend_policy_points = (
            int(
                np.count_nonzero(
                    (knots >= start_ns) & (knots <= start_ns + self.blend_duration_ns)
                )
            )
            if self.blend_steps
            else 0
        )
        self.active = replace(chunk, positions=current, times_ns=sample_ns, timed=True)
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
        return self.active is not None and self.cursor < len(self.active.positions)

    @property
    def next_timestamp_ns(self):
        """Next unsent command time, or None while holding the final command."""
        return int(self.active.times_ns[self.cursor]) if self.running else None
