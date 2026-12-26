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
| `config.py` | The settings and their validation. |
| `settings.py` | Where the settings come from: arguments, environment, the experiment file. |

## 1. Interfaces

| Direction | Name | Content |
| --- | --- | --- |
| input | `actions` | An action chunk from the policy node. |
| input | `command` | Start or Stop. |
| output | `move_position_right`, `move_position_left` | One position command for one arm. Only the arms in `arms` are sent. |
| output | `receipt` | What became of a chunk. |

All times are Unix-epoch nanoseconds on this machine's wall clock
(`time.time_ns()`). The policy node has to use the same clock.

### 1.1 `command` input

The value is an Arrow array whose first element is a string.

| Value | Effect |
| --- | --- |
| `start`, `resume` | Enable. |
| `stop`, `intervene`, `quit` | Disable. |
| anything else | Ignored; nothing changes. |

A Start, in this document, is a `start` or a `resume`. Its metadata:
`episode_attempt_id` (optional string) names the episode that starts.

Both groups also clear everything: the waiting action input, the pending chunk,
the active plan and the filter state. A Start while already enabled is
therefore a restart. Nothing is published for a command. The node does not
touch the motors: enabling and disabling them is the driver's business.

### 1.2 `actions` input

**Value.** An Arrow struct array with `T` rows, one action each:

| Field | Arrow type | Meaning |
| --- | --- | --- |
| `timestamp_ns` | int64 | The row's time: strictly increasing from row to row, not negative. |
| `action` | struct of list<float32> | The targets, one field per physical quantity. `qpos` is required. Every field (`qpos`, `qvel`, `qtorque`, ...) is laid out alike: the parts named in the metadata, one per arm, side by side; the last value of a part is its gripper. |

Every field is handled exactly like `qpos`: resampled, joined to the old plan
and filtered with the same settings, as if it were more joints. Only `qpos` is
sent to the arms; the other fields are reported back in the receipt's `plan`.
The fields of a plan cannot change while it is the active one (see
[section 4](#4-rejections)).

The times come in two forms, told apart by the first row's `timestamp_ns`:

- **Absolute** (first row's time > 0): the wall-clock time of each row. The chunk
  takes over when its first row is due, or on arrival if that time has passed.
- **Untimed** (first row's time = 0): offsets from zero. The chunk takes over on
  arrival and row `i` is placed at `start + timestamp_ns[i]`.

Rows need not be equally spaced.

The value holds everything that is played. The metadata only says how the chunk
as a whole is to be treated.

**Metadata.** `action_parts` and `action_part_sizes` are required; every other
key is optional.

| Key | Type | Meaning |
| --- | --- | --- |
| `action_parts` | list of string | The parts of one field, in the order of their values: exactly the configured `arms`, in any order. |
| `action_part_sizes` | list of int | The number of values of each part, at least 1. Their sum is the width of every field. |
| `takeover_deadline_ns` | int | Only with absolute times. A chunk taken later than this is rejected. It never delays the takeover. |
| `chunk_id` | string | The chunk's name, repeated on commands and receipts. See [chunks without an id](#chunks-without-an-id). |
| `prior_chunk_id` | string | The `chunk_id` of the plan this chunk's prior was taken from. The chunk is only valid while that plan is the active one. `""` means: computed while there was no plan at all. Absent: not checked. |
| `episode_attempt_id` | string | The episode the chunk belongs to, see [section 5](#5-episodes). |
| `start_attempt_id` | string | The episode the last Start named when the chunk was asked for, see [section 5](#5-episodes). |
| `reset` | bool | `true`: the chunk was not computed from the running plan. See [reset chunks](#reset-chunks). |

An optional key that is present must have exactly the type above (a bool is not an
integer); otherwise the chunk is rejected as invalid. Other metadata is ignored
and not forwarded.

#### Chunks without an id

A chunk needs no `chunk_id` to be played: times, deadline, `reset` and the
episode check work as with one. What is lost is everything that has to name the
chunk:

| With `chunk_id` | Without (absent or `""`) |
| --- | --- |
| The receipts name the chunk. | The receipts carry `chunk_id: ""`; a sender with several chunks under way cannot tell them apart. |
| Every command carries `chunk_id`. | The commands carry none, so a recording cannot say which chunk a command came from. |
| A blended command names the chunk it replaces in `blended_chunk_id`. | Not sent when the replaced plan has no id. |
| A later chunk can name this plan in `prior_chunk_id`. | Nothing can: while a plan without an id is active, every chunk that carries `prior_chunk_id` (and is not a reset chunk) is rejected. |

### 1.3 `move_position_<arm>` outputs

**Value.** A length-one struct array `[{"qpos": list<float32>}]` with the `qpos`
values of the arm's part.

**Metadata.**

| Key | Present | Meaning |
| --- | --- | --- |
| `chunk_id` | chunk had one | The chunk the command comes from. |
| `blended_chunk_id` | commands inside the blend window, old chunk had an id | The old chunk that is mixed in. |

Both are strings and say where the command comes from; nothing else is added.
The send time is the `timestamp` Dora attaches to every message.

Each arm gets the values of its own part, wherever `action_parts` places it:
with parts `left` (8), `right` (8) the left arm gets values 0–7.

### 1.4 `receipt` output

One struct per message. Keys that do not apply are absent, never null.

| Key | Arrow type | Present | Meaning |
| --- | --- | --- | --- |
| `chunk_id` | string | always | The chunk concerned (`""` if it had none). |
| `status` | string | always | `adopted`, `rejected` or `completed`. |
| `timestamp_ns` | int64 | always | When what the receipt reports happened. `adopted`: the plan's first command, which is also where the plan takes over inside `plan` (see below). `rejected`: the rejection. `completed`: the last command going out. |
| `received_timestamp_ns` | int64 | always | When the executor received the chunk. |
| `control_period_ns` | int64 | `control_hz` set | The period of the control grid, `int(1e9 / control_hz)`. Plan points are multiples of it. |
| `rejection_reason` | string | `rejected` | See [section 4](#4-rejections). |
| `plan` | list<struct{`timestamp_ns`: int64, `action`: struct of list<float32>}> | `adopted` | One trajectory in the rows of an `actions` input, with every field the chunk had: one row per command, with its command time and its targets after blending, **before filtering**. |

Metadata: `episode_attempt_id` of the chunk concerned; if the chunk named none,
the executor's current episode; absent if there is none either.

- `adopted` is sent right after the plan's first command, so building it delays
  no command. The plan is what will be commanded if nothing replaces it.
- When the plan took over from a running one, `plan` starts with what that old
  plan commanded before the takeover: its own rows only, from its own first
  command on. The row whose `timestamp_ns` equals the receipt's `timestamp_ns`
  is the new plan's first; the rows before it have been commanded already. So
  one receipt covers at most two chunks, and whoever needs the trajectory
  around the takeover reads it from this receipt alone. A reset chunk, the
  first chunk after Start and a chunk after a finished plan have no such rows.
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

**Reader.** Waits for Dora events. An `actions` event is put in the action slot
together with the time it was received (reported as `received_timestamp_ns` in
its receipts); a `command` event goes in the command slot. Each slot holds one
event: a newer one replaces an unread older one. Any event that is not an input
ends the node.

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
   `filter_grippers: false`, put the unfiltered gripper values (the last of each
   part) back.
2. Send one message per arm, with the `qpos` values of its part.
3. Advance the cursor.
4. If this was the plan's first point, send the `adopted` receipt.
5. If this was the plan's last point, send the `completed` receipt.

One command is sent per pass. If the loop is late, the missed points are not
skipped: they go out one after another without sleeping until the plan has
caught up. After the last point nothing more is sent; the arm holds the last
target, and the plan stays "the active plan" for `prior_chunk_id`.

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
3. **Too late.** Past `takeover_deadline_ns` -> rejected, `late beyond tolerance`.
4. **Expired.** Absolute times and the last row is already in the past ->
   rejected, `selected window expired`.

Otherwise the chunk is adopted.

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

An untimed chunk puts its first row on the start point. An absolute chunk keeps
its row times; whatever lies before the start point is skipped.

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
always in this case. `prior_chunk_id` is not checked for a reset chunk.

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

The filter sits at the very end: one plan point in, one command out, every
field filtered alike (`filter_grippers: false` leaves each field's gripper
values as planned). It only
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
| `invalid chunk: <detail>` | on arrival | No rows; value not rows of `{timestamp_ns, action}`; `action` without `qpos`; `action_parts` and `action_part_sizes` missing, of unequal length, with a repeated name or a size below 1; parts that are not the configured `arms`; a field whose rows do not hold the sum of the part sizes; `timestamp_ns` not integers (a null among them included), negative, or not strictly increasing; `takeover_deadline_ns` on an untimed chunk; a metadata key of the wrong type. |
| `another start` | on arrival | See [section 5](#5-episodes). **No receipt is sent.** |
| `execution plan changed` | on arrival | `prior_chunk_id` is not the active plan's `chunk_id` (`""` when there is no plan), or the active plan has no id. Not checked for a reset chunk. |
| `action layout changed` | on arrival | The chunk's action fields (names or order) or parts (names, order or sizes) differ from the active plan's, running or finished. Only Start and Stop, which forget the plan, allow another layout. |
| `late beyond tolerance` | when taken | Now is past `takeover_deadline_ns`. |
| `selected window expired` | when taken | Absolute times, and now is past the last row. |

The checks on arrival run in this order, and the first that fails decides:

1. the types of the metadata keys (`invalid chunk`);
2. the Start (`another start`);
3. the value (`invalid chunk`);
4. `prior_chunk_id` (`execution plan changed`);
5. the action fields and parts (`action layout changed`).

So a metadata key of the wrong type is always reported, while a chunk of another
episode is dropped silently even if its value is invalid as well.

Three cases produce **no receipt at all**:

- `another start`;
- a chunk that arrives while the node is disabled;
- a chunk that is replaced before its turn: an unread chunk in the action slot
  replaced by a newer one, or the pending chunk replaced by a newer accepted
  chunk;
- with `control_hz`, a plan that is replaced before its first command: `adopted`
  is sent with that command, up to one control period after the plan was
  built, and a newer chunk taken within that time takes its place. A caller
  that waits for every receipt before it sends the next chunk never sees this.

A chunk rejected on arrival does not replace the pending chunk.

## 5. Episodes

A Start may name an episode (`episode_attempt_id`). A chunk names two: the
episode it belongs to (`episode_attempt_id`), and the one the last Start named
when it was asked for (`start_attempt_id`). They differ once the task has
changed without a Start, which gives the chunks a new episode but not a new
Start.

- **Another Start's chunk:** a chunk whose `start_attempt_id` differs from the
  episode the last Start named (including a chunk that names none) is dropped as
  `another start`, silently, whenever it arrives. This keeps late results of
  an earlier Start out. If Start named no episode, nothing is fenced off.
- **Another episode under the same Start** is a task switch, also before the
  first plan. The chunk is accepted and joined like any other, and from then on
  the executor's episode is the new one. The episode does not decide the join:
  the policy node sends `reset: true` if the new episode starts afresh (see
  [reset chunks](#reset-chunks)), or leaves it out and may name
  `prior_chunk_id` if it continues from the running plan.
- Every receipt carries the episode of its own chunk, also when that chunk is
  rejected.

This relies on one ordered source of chunks.

## 6. Edge cases

- **Deadline and actual start.** `takeover_deadline_ns` is compared with the
  moment the chunk is taken. With `control_hz` the first command follows on the
  next grid point, up to one period plus the build time later. A sender that
  predicts its takeover can do so on the same grid: every receipt carries its
  period in `control_period_ns`.
- **A chunk arriving exactly on a grid point** that the old plan has already
  commanded starts one period later.
- **A chunk taken exactly at its last row's time** is not expired; its plan is
  that single last pose.
- **One-row chunk.** The plan is one point, sent once; nothing is repeated at
  `control_hz`. See [section 7](#7-single-action-streams) for a policy that
  sends one action at a time.
- **Blend with one point of overlap** (a one-point new plan, or an old plan
  ending exactly at the start point): that point has old weight 1, so it is the
  old plan's value.
- **Old plan already finished.** For every chunk, reset or not: no blend and no
  continuation. The filter restarts at rest on the last command sent, so a gap
  between that pose and the new chunk is smoothed only by the filter. This is
  the normal case for stop-and-go.
- **One-row reset chunk while a plan is running.** With blending enabled its
  single point has old weight 1, so the command repeats the held pose and the
  chunk's own target is lost. Use `blend_duration_ms: 0` for single-action
  streams.
- **`prior_chunk_id` is checked on arrival only.** If the plan changes
  between arrival and takeover, the chunk is still adopted. A chunk based on the
  pending chunk rather than the active one is rejected.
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
args: --control-hz null --filter-mode off --blend-duration-ms 0
```

```text
value: [{timestamp_ns: 0, action: [...]}]
```

Each action is then commanded as it is, the moment it arrives. The reasons:

- **Filter.** `causal` and `one-euro` are designed for `control_hz` steps per
  second, but a one-row plan advances the filter once. At 30 actions per second
  the default filter is stepped about eight times too slowly and lags badly: the
  inputs 0, 1, 2, 3, 4 come out as 0, 0.03, 0.14, 0.38, 0.76. The node does not
  detect this.
- **Grid.** With `control_hz` every action waits for the next grid point, up to
  one period, so the command interval jitters by one period.
- **Time.** A one-row chunk with an absolute time that has already passed is
  rejected as `selected window expired`. A time of 0 means "now".
- **No handoff.** A one-row plan is finished as soon as it is sent, so neither
  `blend` nor `switch` joins it to the next action. `blend_duration_ms: 0` keeps
  the first action from being replaced by the held pose when it interrupts a
  longer plan that is still running.

If some smoothing is wanted, `"filter_mode": "ewa"` works without a control
rate.
