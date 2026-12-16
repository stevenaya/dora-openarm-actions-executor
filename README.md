# dora-openarm-actions-executor

A [Dora](https://dora-rs.ai/) node that executes joint-position action chunks for OpenArm.

## Usage

```yaml
- id: actions-executor
  path: dora-openarm-actions-executor
  inputs:
    actions: policy-server/actions
    command: evaluation-ui/arm_command
  outputs:
    - move_position_right
    - move_position_left
    - receipt
  env:
    EXECUTOR: '{"upsample": true, "filter_mode": "causal", "blend_duration_ms": 100}'
```

The executor starts disabled. Send `start` to enable output;
`stop`, `intervene`, and `quit` disable output and clear pending actions,
trajectory, filter, and provenance state. These commands do not disable motors:
wire the arm/driver lifecycle separately.

## Settings

All settings come from one environment variable, `EXECUTOR`: a JSON object
(unset or empty means `{}`). It is validated once at startup; an unknown key, a
wrong type or an out-of-range value stops the node with an error that names
`EXECUTOR` and the key. There are no command-line options and no per-key
environment variables. Restart the executor to change a setting.

| Key | Default | Meaning |
| --- | --- | --- |
| `arms` | `["right", "left"]` | Active arms (`"right"`, `"left"`). |
| `upsample` | `false` | Resample each chunk with PCHIP on the fixed `control_hz` grid. |
| `control_hz` | `250` | Command rate of the upsampled grid, and the filter sampling rate. Positive. |
| `mode` | `"blend"` | `"blend"` mixes the old trajectory into the new one; `"switch"` replaces it, continuing from its last points when `upsample` is on. |
| `blend_duration_ms` | `null` | Blend length. `null` blends the whole overlap; `0` disables blending. |
| `filter_mode` | `"causal"` | `"off"`, `"causal"` or `"zero-phase"` biquad, or adaptive `"one-euro"`. Filtering needs `upsample`; without it the executor warns and runs unfiltered. |
| `filter_cutoff_hz` | `15` | Biquad cutoff. Positive, and below half `control_hz` when a biquad is active. |
| `filter_q` | `0.5` | Biquad Q factor, shared by the two biquad modes. Positive. |
| `filter_grippers` | `true` | Filter grippers too; `false` keeps their pre-filter targets. |
| `one_euro_min_cutoff_hz` | `1` | One Euro base cutoff (Hz). Positive. |
| `one_euro_beta` | `0` | One Euro speed coefficient; zero is fixed-cutoff first-order smoothing. Non-negative. |
| `one_euro_d_cutoff_hz` | `1` | One Euro cutoff of the derivative estimate (Hz). Positive. |

There is no time-scale setting. A policy node that wants slower or faster
playback spaces its `row_timestamps_ns` accordingly.

## `actions` input

The value is an Arrow `list<float32>` array of shape `[T, D]`: 8 values per arm
(7 joints and a gripper), right arm then left for bimanual input.

| Metadata | Use |
| --- | --- |
| `row_timestamps_ns` | Required. One integer per row, strictly increasing. |
| `takeover_deadline_ns` | Optional, only with absolute time points: a chunk that would take over later than this is rejected. It never delays the takeover. |
| `chunk_id` | Optional identifier, repeated on commands and receipts. |
| `based_on_chunk_id` | Optional dependency: the chunk is rejected unless that plan is still active (`""` when none is). |
| `episode_attempt_id` | Optional episode fence, see [Episodes](#episodes). |
| `reset` | Optional. `true` discards the old trajectory without blending and resets the filter. |
| `inference_mode` | `"stop-and-go"` adds a `completed` receipt, see [Receipts](#receipt-output). |

`action_window_start`, `interval`, `execution_interval_ns` and
`action_time_scale` may be present for recorders; the executor ignores them, as
it does legacy `cutoff_hz`.

`row_timestamps_ns` has two forms, told apart by its first entry:

- **Absolute** (first entry > 0): Unix-epoch nanoseconds on this machine's clock
  for each row. The chunk takes over on receipt, or at its first row's time when
  that is still ahead; until then the current trajectory continues. Rows already
  in the past are skipped; the rest keep their times.
- **Untimed** (first entry == 0): offsets from zero. The chunk is played from its
  first row as soon as it is taken, row `i` at `adopt time + row_timestamps_ns[i]`.

A chunk is rejected, without interrupting the current trajectory, when it is

- `invalid chunk: …`: no rows, rows of unequal length, missing time points, a
  count other than one per row, non-integer, negative or not strictly increasing
  time points, or a deadline on an untimed chunk;
- `execution plan changed`: `based_on_chunk_id` is not the active plan;
- `late beyond tolerance`: it would take over after `takeover_deadline_ns`;
- `selected window expired`: its last time point is already in the past;
- `episode changed`: it belongs to another episode than the one just started.

## Execution

The reader and executor run separately. Action and command queues each retain
only their newest pending input, and command processing takes priority.

```text
new chunk -> validate -> wait for its first row -> place rows on the wall clock
          -> blend or switch -> optional low-pass -> split arms and send
```

The row time points are the independent variable; rows need not be equally
spaced.

With `upsample`, PCHIP is rebuilt for each chunk with the row times as knots and
sampled on the control grid. The grid points are the multiples of
`1 / control_hz` on the wall clock, whatever the arrival time, so the command
period stays fixed across handoffs. A due command of the old plan is sent before
a new plan is built, and the new plan starts on the first grid point that leaves
time to build it (measured at run time) and that the old plan has not commanded:
normally the next one. A chunk whose plan would not be ready before a command
less than half a period away waits until that command is out.
An untimed chunk puts its first row on that point. PCHIP preserves
per-joint shape and does not force endpoint velocities to zero. The last sample
holds the exact final pose without extrapolation, at most one period after the
last time point. Interpolation guarantees apply before blending/filtering, not
to physical motion.

With `upsample` in `switch` mode, a chunk that takes over a running plan is
interpolated together with that plan's end: the old plan's point on the starting
grid point and the one a period earlier become the first knots, followed by the
chunk's rows later than that point. The first command is therefore the old
plan's own point and the curve leaves it along the old direction; rows at or
before the starting point are dropped. The first chunk of an episode, a reset
chunk and a chunk after the old plan has finished use their own rows only.

Without `upsample`, one point is commanded at adoption (the chunk's value at
that instant, which is its first row for an untimed chunk) and then each
remaining row at its own time point.

Already sent points are not replayed. Scheduling uses wall time and is not hard
real-time.

### Blending

In `blend` mode the head of the new trajectory is mixed with the old one. The old
trajectory is read **by time**: it is interpolated at each new command time, never
paired by index. The old weight falls linearly in time from 1 at adoption to 0 at
the end of the window. The window is `blend_duration_ms`, clipped to what remains
of the old trajectory, and rounded up to the next command point of the new
trajectory. Both trajectories are pre-filter; filtering is applied once, after
mixing. `reset=true`, a finished old trajectory, and `blend_duration_ms: 0` all
mean no blending.

### Filtering

Ordinary handoffs retain filter state. `reset=true` initializes the filter at the
new first pose; Start/Stop clears it. Biquad coefficients are computed from the
executor's cutoff, Q and control rate; the default `Q=0.5` reduces ringing
compared with `0.707`, with a slower response at the same cutoff.

`filter_grippers: false` applies to every filter mode. It bypasses final
filtering for index 7 of each 8-value arm block (7 and 15 for bimanual input).
Upsampling, blending and the published plan are unchanged.

`zero-phase` runs SciPy `sosfiltfilt` on the already available control-rate chunk,
preceded by up to three cutoff periods of previously sent **raw** targets. It does
not wait for future observations. Output is filtered only once, after handoff/blend;
history and the published plan never contain filtered outputs. Forward-backward
filtering squares the magnitude response, so the same `filter_cutoff_hz` is not an
identical smoothing strength to `causal`. Finite chunk boundaries and replanning
can still introduce command discontinuities. Recorded-chunk replay showed larger
handoff jumps in `zero-phase`; use `causal` as the baseline.

`one-euro` follows the [author's reference algorithm](https://gery.casiez.net/1euro/)
independently for each joint: `cutoff = min_cutoff + beta * abs(filtered_speed)`.
It uses the fixed `control_hz` grid, updates only on emitted points, carries state
across handoffs, and clears both position and derivative state on reset. Biquad
cutoff/Q do not apply in this mode. Beta depends on position units, so tuning for
radians need not fit gripper units. A trial configuration, not a tuning guarantee:

```json
{"upsample": true, "filter_mode": "one-euro", "one_euro_min_cutoff_hz": 5.0,
 "one_euro_beta": 0.5, "one_euro_d_cutoff_hz": 1.0}
```

## `receipt` output

The executor publishes one receipt for every chunk event: a chunk it adopts, a
chunk it rejects, and the completion of a stop-and-go chunk. Wire this output to
the policy node, and to the recorder as a table input. Each message is one
struct; keys that do not apply are absent rather than null.

| Key | Type | Present | Meaning |
| --- | --- | --- | --- |
| `chunk_id` | string | always | The chunk this receipt is about (`""` if it had no `chunk_id`). |
| `status` | string | always | `adopted`, `rejected` or `completed`. |
| `timestamp_ns` | int | always | When the event took effect, see below. |
| `received_timestamp_ns` | int | always in a dataflow | When the executor received the chunk. |
| `rejection_reason` | string | `rejected` | One of the reasons listed above. |
| `plan_timestamps_ns` | list of int | `adopted` | Absolute Unix-ns command time of each row of the plan. |
| `plan_positions` | list of list of float | `adopted` | The plan's post-blend, **pre-filter** targets, one row per time. |
| `blend_policy_points` | int | `adopted` | How many of the chunk's own time points fall inside the blend window, ends included; 0 without blending. |

- `adopted` is sent right after the first command of the adopted trajectory;
  `timestamp_ns` is the time of the plan's first row.
- `rejected` carries no plan: the active one stays as its own `adopted` receipt
  described it. `timestamp_ns` is the moment of rejection. An `episode changed`
  rejection sends nothing.
- `completed` is sent only for `inference_mode: stop-and-go` chunks, exactly once,
  after the final command has gone to every configured arm; `timestamp_ns` is
  that moment. The executor then holds the last target until another chunk
  arrives. Completion describes command dispatch, not physical settling.
  Stop/intervene/quit never report a partially executed chunk as completed.
- Start/Stop publishes nothing.

No per-tick progress is sent. The plan is a target, not the driver's limited
command or physical joint motion; it stays pre-filter so that a policy feeding it
back (RTC) is not filtered twice. The message metadata carries the
`episode_attempt_id` of the chunk the receipt is about, or the executor's current
attempt when the chunk named none.

## Episodes

After Start, the first action must match the attempt supplied by that command.
Once a trajectory is active, an action with a new attempt ID is an in-place task
switch: it replaces pending work and is treated as a reset chunk. The active
trajectory continues until the new chunk is due. Every receipt uses the attempt
ID of its own chunk, including a rejection of the new task's first chunk. This assumes one ordered policy output source whose transport discards
old-generation results; no extra task-control input is required.

## Command outputs

Each arm output is a length-one struct `[{"qpos": [...]}]` containing
`list<float32>`. Its metadata always carries a wall-clock nanosecond `timestamp`.
With input `chunk_id` it also carries that ID, `executor_received_timestamp_ns`,
`blend_duration_ns` (time from adoption to the last blended command) and
`blend_policy_points` (how many of the chunk's own time points fall inside that
blend window, ends included). `blended_chunk_id` identifies the preceding chunk on
the commands inside the blend window. Arbitrary input metadata is not forwarded.
These fields describe published commands, not driver acceptance or actual motion.

## Limitations

- Single-point chunks emit once, not continuously at `control_hz`; their filter
  advances once. With blending enabled and a one-point overlap (a single-point new
  chunk, or an old trajectory that ends at the handoff instant), the old point has
  weight 1 and can replace the new chunk's sole target.
  Continuous single-target tracking is not implemented. A finished chunk has no
  remainder for later handoff blending.
- Latest-only queues can replace pending commands or a `reset=true` chunk.
  Unknown commands leave playback and lifecycle state unchanged.
- The row width is not checked against `arms`, and coordinated task-failure
  shutdown remains limited; a blocked reader can outlive an executor failure. No
  sensor-time latency compensation or extra velocity/acceleration limits are
  added here.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
