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

"""Final-output filters: one point in, one smoothed point out."""

import numpy as np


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


class ExponentialSmoothing:
    """`y += alpha * (x - y)`: the simplest smoothing, with no notion of a sample rate."""

    def __init__(self, alpha):
        """Set the weight of each new point; 1 passes the input through."""
        self.alpha = float(alpha)
        self.filtered = None

    def reset_state(self, initial_x):
        """Start at the new reference."""
        self.filtered = np.array(initial_x, dtype=np.float64, copy=True)

    def step(self, x):
        """Move the output towards the new point."""
        x = np.asarray(x, dtype=np.float64)
        if self.filtered is None:
            self.reset_state(x)
        else:
            self.filtered += self.alpha * (x - self.filtered)
        return self.filtered.astype(np.float32)


def build(settings):
    """Return a fresh filter for these settings, or None when filtering is off."""
    if settings.filter_mode == "causal":
        return BiquadLowpass(
            fs=settings.control_hz, fc=settings.filter_cutoff_hz, Q=settings.filter_q
        )
    if settings.filter_mode == "one-euro":
        return OneEuroLowpass(
            settings.control_hz,
            settings.one_euro_min_cutoff_hz,
            settings.one_euro_beta,
            settings.one_euro_d_cutoff_hz,
        )
    if settings.filter_mode == "ewa":
        return ExponentialSmoothing(settings.ewa_alpha)
    return None


def describe(settings):
    """Name the filter and the settings it uses, for the startup line."""
    parameters = {
        "causal": f"filter_cutoff_hz={settings.filter_cutoff_hz}, filter_q={settings.filter_q}",
        "one-euro": (
            f"min_cutoff_hz={settings.one_euro_min_cutoff_hz}, "
            f"beta={settings.one_euro_beta}, d_cutoff_hz={settings.one_euro_d_cutoff_hz}"
        ),
        "ewa": f"ewa_alpha={settings.ewa_alpha}",
    }
    if settings.filter_mode == "off":
        return "filter=off"
    return (
        f"filter={settings.filter_mode}, {parameters[settings.filter_mode]}, "
        f"filter_grippers={settings.filter_grippers}"
    )
