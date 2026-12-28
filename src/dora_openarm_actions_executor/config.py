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

"""Executor settings: arguments ``--name``, variables ``EXECUTOR_NAME``, or the experiment file."""

from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import SettingsConfigDict

from .settings import NodeSettings


class Settings(NodeSettings):
    """All executor settings; unknown keys and wrong types are errors."""

    model_config = SettingsConfigDict(env_prefix="EXECUTOR_", allow_inf_nan=False)

    arms: list[Literal["right", "left"]] = Field(["right", "left"], min_length=1)
    # Command rate every chunk is resampled to; None commands the rows as they are.
    control_hz: float | None = Field(250.0, gt=0)
    mode: Literal["blend", "switch"] = "blend"
    # None blends over the full overlap; 0 disables blending.
    blend_duration_ms: float | None = Field(None, ge=0)
    filter_mode: Literal["off", "causal", "one-euro", "ewa"] = "causal"
    filter_cutoff_hz: float = Field(15.0, gt=0)
    filter_q: float = Field(0.5, gt=0)
    filter_grippers: bool = True
    one_euro_min_cutoff_hz: float = Field(1.0, gt=0)
    one_euro_beta: float = Field(0.0, ge=0)
    one_euro_d_cutoff_hz: float = Field(1.0, gt=0)
    # Weight of each new point in `ewa`; 1 passes the input through.
    ewa_alpha: float = Field(0.5, gt=0, le=1)

    @field_validator("filter_mode", mode="before")
    @classmethod
    def _unquoted_off(cls, value):
        # YAML reads an unquoted `off` as false.
        return "off" if value is False else value

    @model_validator(mode="after")
    def _each_arm_once(self):
        if len(set(self.arms)) != len(self.arms):
            raise ValueError("arms must list 'right' and/or 'left' once each")
        return self

    @model_validator(mode="after")
    def _filter_fits_the_command_rate(self):
        # `causal` and `one-euro` are designed for a fixed command rate.
        if self.control_hz is None:
            if self.filter_mode in ("causal", "one-euro"):
                raise ValueError(
                    f"filter_mode {self.filter_mode} needs control_hz; "
                    "without it use ewa or off"
                )
        elif (
            self.filter_mode == "causal"
            and self.filter_cutoff_hz >= self.control_hz / 2
        ):
            raise ValueError("filter_cutoff_hz must be less than half control_hz")
        return self
