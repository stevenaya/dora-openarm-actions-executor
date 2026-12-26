# dora-openarm-actions-executor

A [Dora](https://dora-rs.ai/) node that plays joint-position action chunks on
OpenArm: it takes chunks from a policy node, turns each into a timed plan, and
sends one position command per arm at each plan point.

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
  args: --control-hz 250 --filter-mode causal --blend-duration-ms 100
```

## What it does

- **Start and Stop.** The node starts disabled. `start` or `resume` on
  `command` enables it; `stop`, `intervene` and `quit` disable it and forget
  every plan and the filter state. It never enables or disables motors.
- **One chunk.** A chunk is `T` rows of joint targets with one time per row,
  either absolute wall-clock times or offsets from zero. With `control_hz` the
  rows are resampled (PCHIP) onto a fixed command grid; with `control_hz: null`
  they are commanded as they are, at their own times.
- **The next chunk.** A newer chunk takes over from the running plan when its
  first row is due. `blend` fades the old plan out over the head of the new one;
  `switch` replaces it, and with `control_hz` continues from the old plan's
  position and direction. The command period does not change at a handoff.
- **Filtering.** Each command passes an optional low-pass filter just before it
  is sent. The plan reported back stays unfiltered.
- **Receipts.** What becomes of a chunk is reported on `receipt`: `adopted`
  with the plan that will be played, `rejected` with a reason, and `completed`
  once the last command of a plan is out. A few cases are dropped without a
  receipt; they are listed in the reference.

A policy that sends one action at a time should use
`{"control_hz": null, "filter_mode": "off", "blend_duration_ms": 0}` and
a single row with `timestamp_ns: 0`.

[docs/execution.md](docs/execution.md) describes the loop, every branch, the
message formats and the edge cases.

## Settings

Each setting is taken from the node's arguments (`--control-hz 250`), else its
environment variables (`EXECUTOR_CONTROL_HZ=250`), else the experiment file that
`OPENARM_CONFIG` names (under `nodes:` and the node's id in the dataflow), else
the default. `dora-openarm-actions-executor --help` lists the arguments. The
settings are validated once at startup; an unknown key, a wrong type or an
out-of-range value stops the node with an error naming the key.

With an experiment file, give all of the node's settings there, and none as
arguments or environment variables in the dataflow: those come first and would
override the file without a word.

```yaml
# The experiment file that OPENARM_CONFIG names
nodes:
  actions-executor:
    control_hz: 250
    filter_mode: causal
    blend_duration_ms: 100
```

| Key | Default | Meaning |
| --- | --- | --- |
| `arms` | `["right", "left"]` | Arms to command. |
| `control_hz` | `250` | Command rate chunks are resampled to. `null`: no resampling. |
| `mode` | `"blend"` | Handoff to the next chunk: `"blend"` or `"switch"`. |
| `blend_duration_ms` | `null` | Blend length. `null`: the whole overlap. `0`: no blending. |
| `filter_mode` | `"causal"` | `"off"`, `"causal"` (biquad), `"one-euro"` or `"ewa"`. Without `control_hz` only `"ewa"` and `"off"`. |
| `filter_cutoff_hz` | `15` | `causal`: cutoff, below half `control_hz`. |
| `filter_q` | `0.5` | `causal`: Q factor. |
| `filter_grippers` | `true` | `false` sends gripper targets unfiltered. |
| `one_euro_min_cutoff_hz` | `1` | `one-euro`: base cutoff. |
| `one_euro_beta` | `0` | `one-euro`: how much speed raises the cutoff. |
| `one_euro_d_cutoff_hz` | `1` | `one-euro`: cutoff of the speed estimate. |
| `ewa_alpha` | `0.5` | `ewa`: weight of each new point, in (0, 1]. |

## Development

```console
PYTHONPATH=src:tests python -m pytest
ruff check src tests
```

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
