# How the actions executor works

This document describes the node in full: its interfaces and message formats,
the loop, what happens to a chunk in each mode, and the edge cases. The settings
table is in the [README](../README.md#settings).

Code map:

| File | Holds |
| --- | --- |
| `main.py` | Dora I/O, the loop (`_Executor`), commands and receipts as messages. |
| `trajectory.py` | Chunk parsing, when a chunk takes over, resampling, blend and switch. |
| `filters.py` | The three output filters. |
| `config.py` | The `EXECUTOR` settings and their validation. |

## 1. Interfaces

| Direction | Name | Content |
| --- | --- | --- |
| input | `actions` | An action chunk from the policy node. |
| input | `command` | Start / Stop from the UI. |
| output | `move_position_right`, `move_position_left` | One position command for one arm. Only the arms in `arms` are sent. |
| output | `receipt` | What became of a chunk. |

All times are Unix-epoch nanoseconds on this machine's wall clock
(`time.time_ns()`). The policy node has to use the same clock.

### 1.1 `command` input

The value is an Arrow array whose first element is a string.

| Value | Effect |
| --- | --- |
| `start` | Enable. |
| `stop`, `intervene`, `quit` | Disable. |
| anything else | Ignored; nothing changes. |

Metadata: `episode_attempt_id` (optional string) names the episode that starts.

Both groups also clear everything: the waiting action input, the pending chunk,
the active plan and the filter state. A `start` while already enabled is
therefore a restart. Nothing is published for a command. The node does not
touch the motors: enabling and disabling them is the driver's business.

### 1.2 `actions` input

**Value.** An Arrow `list<float32>` array with `T` rows of equal width. A row is
8 values per arm (7 joints, then the gripper), right arm first, then left.

**Metadata.**

| Key | Type | Required | Meaning |
| --- | --- | --- | --- |
| `row_timestamps_ns` | list of int, length `T` | yes | One time per row, strictly increasing, not negative. |
| `takeover_deadline_ns` | int | no | Only with absolute times. The latest point on the chunk's own row times from which it may be taken up; a chunk taken up later is rejected ([section 3.1](#31-when-a-pending-chunk-is-taken)). It never delays the takeover. |
| `chunk_id` | string | no | Repeated on commands and receipts. |
| `based_on_chunk_id` | string | no | The chunk is only valid while this plan is the active one (`""`: no plan at all). |
| `episode_attempt_id` | string | no | The episode the chunk belongs to, see [section 5](#5-episodes). |
| `reset` | bool | no | `true`: the chunk was not computed from the running plan. See [reset chunks](#reset-chunks). |

Other metadata is ignored and not forwarded.

`row_timestamps_ns` comes in two forms, told apart by its first entry:

- **Absolute** (first entry > 0): the wall-clock time of each row. The chunk
  takes over when its first row is due, or on arrival if that time has passed.
  While a plan is running the rows are played at exactly these times. If no
  plan is running the chunk is moved later as a whole
  ([section 3.2](#32-where-the-plan-starts)).
- **Untimed** (first entry = 0): offsets from zero. The chunk takes over on
  arrival and row `i` is placed at `start + row_timestamps_ns[i]`.

Rows need not be equally spaced.

### 1.3 `move_position_<arm>` outputs

**Value.** A length-one struct array `[{"qpos": list<float32>}]` with the arm's
8 targets.

**Metadata.**

| Key | Present | Meaning |
| --- | --- | --- |
| `timestamp` | always | When the command was sent. |
| `chunk_id` | chunk had one | The chunk the command comes from. |
| `executor_received_timestamp_ns` | chunk had a `chunk_id` | When the executor received that chunk. |
| `blend_duration_ns` | chunk had a `chunk_id` | Time from the plan's first command to its last blended one; 0 without blending. |
| `blend_policy_points` | chunk had a `chunk_id` | How many of the chunk's own rows lie inside the blend window, ends included. |
| `blended_chunk_id` | commands inside the blend window | The old chunk that is mixed in. |

The values are split by position, in the order right, left, over the arms listed
in `arms`: with `arms: ["left"]` the left arm gets values 0–7.

### 1.4 `receipt` output

One struct per message. Keys that do not apply are absent, never null.

| Key | Arrow type | Present | Meaning |
| --- | --- | --- | --- |
| `chunk_id` | string | always | The chunk concerned (`""` if it had none). |
| `status` | string | always | `adopted`, `rejected` or `completed`. |
| `timestamp_ns` | int64 | always | `adopted`: time of the plan's first command. `rejected`: when it was rejected. `completed`: when the last command was out. |
| `received_timestamp_ns` | int64 | always | When the executor received the chunk. |
| `control_period_ns` | int64 | `control_hz` set | The period of the control grid, `int(1e9 / control_hz)`. Plan points are multiples of it. |
| `rejection_reason` | string | `rejected` | See [section 4](#4-rejections). |
| `plan_timestamps_ns` | list<int64> | `adopted` | Command time of every plan point. |
| `plan_positions` | list<list<float64>> | `adopted` | Target of every plan point, after blending, **before filtering**. |
| `blend_policy_points` | int64 | `adopted` | As on the commands. |

Metadata: `episode_attempt_id` of the chunk concerned; if the chunk named none,
the executor's current episode; absent if there is none either.

- `adopted` is sent right after the plan's first command, so building it delays
  no command. The plan is what will be commanded if nothing replaces it.
- `rejected` changes nothing: the active plan goes on as its own `adopted`
  receipt described it.
- `completed` is sent for every plan that is played to its end, once, after
  its last command has gone to every arm. It says the commands are out, not
  that the arm has settled. A plan cut short by Stop or by a newer chunk is
  never reported as completed.

The plan is unfiltered on purpose: a policy that feeds it back as its prior
(RTC) would otherwise be filtered twice.

## 2. The loop

Two tasks run in one process.

**Reader.** Waits for Dora events. An `actions` event is stamped with
`executor_received_timestamp_ns` and put in the action slot; a `command` event
goes in the command slot. Each slot holds one event: a newer one replaces an
unread older one. Any event that is not an input ends the node.

**Executor.** Repeats these steps:

```text
1. Input   idle (no plan to play, no chunk waiting)? -> block until an input arrives
           otherwise take one waiting input, if there is one; a command goes first
             command            -> apply it, back to 1
             actions, disabled  -> drop it silently, back to 1
             actions, enabled   -> parse and check it; it becomes the pending chunk
                                   or is rejected
2. Send    if the active plan's next command is due, send it (section 2.1)
3. Adopt   if the pending chunk is due, build its plan and make it the active one,
           or reject it (section 3); then run step 2 again for the new plan
4. Sleep   until the next command or the pending chunk's takeover time,
           at most one control period (4 ms without `control_hz`)
```

Step 2 comes before step 3 so that the old plan's due command is never held up
by building a new plan.

There is one **active plan** (a list of absolute times and targets, with a
cursor on the next one to send) and at most one **pending chunk** (accepted,
not yet due).

### 2.1 Sending a command

When the wall clock has reached the time of the plan point under the cursor:

1. Take the point's target. With a filter, run it through the filter; with
   `filter_grippers: false`, put the unfiltered gripper values (index 7 of each
   arm's 8) back.
2. Send one message per configured arm.
3. Advance the cursor.
4. If this was the plan's first point, send the `adopted` receipt.
5. If this was the plan's last point, send the `completed` receipt.

One command is sent per pass. If the loop is late, the missed points are not
skipped: they go out one after another without sleeping until the plan has
caught up. After the last point nothing more is sent; the arm holds the last
target, and the plan stays "the active plan" for `based_on_chunk_id`.

Timing uses `asyncio.sleep` on the wall clock. It is not hard real time.

## 3. From chunk to plan

### 3.1 When a pending chunk is taken

Checked on every pass, in this order:

1. **Not due yet.** An absolute chunk waits for its first row's time. The old
   plan goes on meanwhile. An untimed chunk is due at once.
2. **Would delay a command.** The executor measures how long building a plan
   takes (`build`, about 0.3 ms; it rises at once and falls slowly). If the old
   plan's next command is due within `min(build, half a period)`, the chunk
   waits for that command to go out first.
3. **Too late.** The takeover point is past `takeover_deadline_ns` -> rejected,
   `late beyond tolerance`.
4. **Expired.** Absolute times and the takeover point is past the last row ->
   rejected, `selected window expired`.

Otherwise the chunk is adopted.

The **takeover point** is where, on the chunk's own row times, the chunk is
taken up:

| | Takeover point |
| --- | --- |
| A plan is running | Now. |
| The old plan has finished | The time of that plan's last point, or the chunk's first row if that is later. |
| No plan since Start | The chunk's first row. |

While a plan runs the arm follows the clock, so a chunk that comes late has
lost the rows before now. Once the plan has finished the arm waits on its last
point, and the time spent waiting costs the chunk nothing: it is taken up where
the old plan stopped, however long ago that was. The deadline therefore limits
how far into the chunk the takeover may fall, in both cases.

### 3.2 Where the plan starts

| | Start point |
| --- | --- |
| `control_hz: null` | Now. |
| `control_hz` set | A point of the control grid. |

The **control grid** is the set of wall-clock times that are multiples of
`1 / control_hz`. It does not depend on when chunks arrive, so the command
period stays the same across handoffs. The plan starts on the first grid point
that

- is at least `build` after now, so the plan is ready in time, and
- comes after the last point the old plan has commanded.

Normally that is the next grid point, less than one period away.

An untimed chunk puts its first row on the start point.

An absolute chunk that meets a running plan keeps its row times; whatever lies
before the start point is skipped.

An absolute chunk that meets no running plan is moved later as a whole, so that
its takeover point ([section 3.1](#31-when-a-pending-chunk-is-taken)) lands on
the start point. The rows before the takeover point are skipped, the rest keep
their spacing. Example: the old plan's last point was at 0.40 s, and a chunk
with rows from 0.20 s to 0.60 s arrives at 0.70 s. It is played from its 0.40 s
row, 0.30 s later than written: that row at 0.70 s, its last row at 0.90 s. The
`adopted` receipt reports the times actually used.

### 3.3 Building the plan

Whether there is a **handoff** decides the rest. There is one only if an old
plan exists, still has points to send, and the new chunk is not a reset. The
first chunk after Start and a chunk arriving after the old plan has finished are
built from their own rows alone, in every mode, reset or not. A reset chunk that
meets a running plan has its own rule, [below](#reset-chunks).

| `control_hz` | `mode` | Without handoff | With handoff |
| --- | --- | --- | --- |
| set | `switch` | Resample the rows. | Resample the rows **together with the old plan's end**. |
| set | `blend` | Resample the rows. | Resample the rows, then blend with the old plan. |
| `null` | `switch` | Rows as they are. | Rows as they are. |
| `null` | `blend` | Rows as they are. | Rows as they are, then blend with the old plan. |

**Resample.** PCHIP through the rows, with the row times as knots, sampled on
the grid from the start point up to the first grid point at or after the last
row. PCHIP keeps the shape of each joint's curve (no overshoot between rows) and
does not force zero velocity at the ends. The last plan point is exactly the
last row, so it may come up to one period after that row's time.

**Rows as they are.** One point now (the chunk's value at this instant,
interpolated; for an untimed chunk that is its first row), then every later row
at its own time.

**Switch with the old plan's end.** Two points of the old plan are put in front
of the new rows as extra knots: its value on the start point and its value one
period earlier. The new rows at or before the start point are dropped. The
resampled curve therefore begins exactly on the old plan and leaves it in the
old direction, then bends towards the new rows. This is skipped (own rows only)
when no new row lies after the start point.

**Blend.** The head of the new plan is mixed with the old plan:

- The old plan is read **by time**: its value at each new command time,
  interpolated; past its end, its last point.
- The window starts at the plan's first command. Its length is what is left of
  the old plan, cut to `blend_duration_ms` if that is set, and rounded up to the
  next point of the new plan.
- The old plan's weight falls linearly in time from 1 at the first point to 0
  at the last point of the window.
- `blend_duration_ms: 0` means no blending.

"The old plan" is always the stored plan as built: after its own blending,
before filtering.

#### Reset chunks

A reset chunk (`reset: true`) was not computed from the running plan, so the two
may be far apart where they meet. Only the policy node knows this, so only the
chunk's own key says it. In **either mode**:

1. The rest of the old plan is dropped. In its place stands a straight line:
   the last point the old plan commanded, held for ever.
2. The new plan is built from its own rows (the "without handoff" column).
3. The new plan is blended in from that held point, as described under
   **Blend**. The window is `blend_duration_ms`; with `null` it is the whole new
   plan; with `0` there is no blending.

This applies only while the old plan is still running. Once it has finished the
arm is at rest on its last command and there is nothing to join: the new plan
starts on its own rows, like the first chunk after Start. Stop-and-go chunks are
always in this case. `based_on_chunk_id` is not checked for a reset chunk.

### 3.4 After the plan is built

- The plan becomes the active one, cursor on its first point. The rest of the
  old plan is dropped.
- The filter follows the state of the arm. While the old plan was still
  running, it keeps its whole state, also for a reset chunk: continuing from the
  last command actually sent is what keeps the commands from jumping. If the old
  plan had finished, the arm is at rest on that last command, so the filter is
  set to rest there: the position is kept, its memory of the motion is dropped.
- The build time measurement is updated.
- If the first point is already due (always the case without `control_hz`), it
  is sent at once.

### 3.5 Filtering

The filter sits at the very end: one plan point in, one command out. It only
sees points that are actually sent. Its state starts at the first point it sees
(output = input) and carries across every handoff including a reset chunk. When
a plan follows one that has finished, the state is set to rest on the last
command sent. Start and Stop clear it.

| `filter_mode` | Formula | Needs `control_hz` |
| --- | --- | --- |
| `off` | none | no |
| `causal` | Second-order low-pass (biquad) from `filter_cutoff_hz`, `filter_q` and `control_hz`. Lags by about 20 ms at the defaults. | yes |
| `one-euro` | Per joint, first-order low-pass with `cutoff = min_cutoff + beta * abs(filtered speed)`; follows the [reference algorithm](https://gery.casiez.net/1euro/). | yes |
| `ewa` | `y += ewa_alpha * (x - y)`. No fixed cutoff: the smoothing depends on how far apart the commands are. | no |

## 4. Rejections

A rejected chunk never disturbs the active plan or the filter.

| Reason | Checked | Condition |
| --- | --- | --- |
| `invalid chunk: <detail>` | on arrival | No rows; rows of unequal or zero width; not a float list; `row_timestamps_ns` missing, not a flat list, wrong length, not integers, negative, or not strictly increasing; `takeover_deadline_ns` on an untimed chunk. |
| `episode changed` | on arrival | See [section 5](#5-episodes). **No receipt is sent.** |
| `execution plan changed` | on arrival | `based_on_chunk_id` is not the active plan's `chunk_id`. Not checked for a reset chunk. |
| `late beyond tolerance` | when taken | The takeover point is past `takeover_deadline_ns`. |
| `selected window expired` | when taken | Absolute times, and the takeover point is past the last row. |

Three cases produce **no receipt at all**:

- `episode changed`;
- a chunk that arrives while the node is disabled;
- a chunk that is replaced before its turn: an unread chunk in the action slot
  replaced by a newer one, or the pending chunk replaced by a newer accepted
  chunk.

A chunk rejected on arrival does not replace the pending chunk.

## 5. Episodes

`start` may name an episode (`episode_attempt_id`). Chunks may name theirs.

- **After Start, before any plan is active:** a chunk whose episode differs from
  the one Start named (including a chunk that names none) is dropped as
  `episode changed`, silently. This keeps late results of the previous episode
  out. If Start named no episode, nothing is fenced off.
- **Once a plan is active:** a chunk naming a different episode is a task
  switch. It is accepted and joined like any other chunk, and from then on the
  executor's episode is the new one. The episode does not decide the join: the
  policy node sends `reset: true` if the new episode starts afresh (see
  [reset chunks](#reset-chunks)), or leaves it out and may name
  `based_on_chunk_id` if it continues from the running plan.
- Every receipt carries the episode of its own chunk, also when that chunk is
  rejected.

This relies on one ordered source of chunks.

## 6. Edge cases

- **Deadline and actual start.** While a plan runs, `takeover_deadline_ns` is
  compared with the moment the chunk is taken. With `control_hz` the first
  command follows on the next grid point, up to one period plus the build time
  later. The local policy server allows for this by computing its expected
  takeover on the same grid, whose period it reads from `control_period_ns`.
- **A chunk arriving exactly on a grid point** that the old plan has already
  commanded starts one period later.
- **A chunk taken up exactly at its last row's time** is not expired; its plan
  is that single last pose.
- **An absolute chunk with no plan since Start** is played whole from its first
  row, however late it comes.
- **One-row chunk.** The plan is one point, sent once; nothing is repeated at
  `control_hz`. See [section 7](#7-single-action-streams) for a policy that
  sends one action at a time.
- **Blend with one point of overlap** (a one-point new plan, or an old plan
  ending exactly at the start point): that point has old weight 1, so it is the
  old plan's value.
- **Old plan already finished.** For every chunk, reset or not: no blend and no
  continuation. The filter restarts at rest on the last command sent, so a gap
  between that pose and the new chunk is smoothed only by the filter. This is
  the normal case for stop-and-go. An absolute chunk computed from that plan is
  taken up at the plan's end, so its first played row lies next to the pose the
  arm rests on.
- **One-row reset chunk while a plan is running.** With blending enabled its
  single point has old weight 1, so the command repeats the held pose and the
  chunk's own target is lost. Use `blend_duration_ms: 0` for single-action
  streams.
- **`based_on_chunk_id` is checked on arrival only.** If the plan changes
  between arrival and takeover, the chunk is still adopted. A chunk based on the
  pending chunk rather than the active one is rejected.
- **Row width is not checked against `arms`.** A chunk narrower than
  `8 * len(arms)` yields short or empty commands.
- **Build time on a slow machine.** The wait in 3.1 is capped at half a period,
  so a build time longer than the period cannot hold a chunk back for ever; the
  price is one late command at the handoff.
- **Settings are fixed for the life of the process.** Restart the node to
  change one.

## 7. Single-action streams

A policy that sends one action per inference (a one-row chunk every step)
should run the executor without a control rate and without a filter, and send
untimed chunks:

```yaml
EXECUTOR: '{"control_hz": null, "filter_mode": "off", "blend_duration_ms": 0}'
```

```text
row_timestamps_ns: [0]
```

Each action is then commanded as it is, the moment it arrives. The reasons:

- **Filter.** `causal` and `one-euro` are designed for `control_hz` steps per
  second, but a one-row plan advances the filter once. At 30 actions per second
  the default filter is stepped about eight times too slowly and lags badly: the
  inputs 0, 1, 2, 3, 4 come out as 0, 0.03, 0.14, 0.38, 0.76. The node does not
  detect this.
- **Grid.** With `control_hz` every action waits for the next grid point, up to
  one period, so the command interval jitters by one period.
- **Time.** A one-row chunk with an absolute time is rejected as
  `selected window expired` when that time lies before the previous action's
  command. `[0]` means "now".
- **No handoff.** A one-row plan is finished as soon as it is sent, so neither
  `blend` nor `switch` joins it to the next action. `blend_duration_ms: 0` keeps
  the first action from being replaced by the held pose when it interrupts a
  longer plan that is still running.

If some smoothing is wanted, `"filter_mode": "ewa"` works without a control
rate.
