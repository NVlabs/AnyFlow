# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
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
#
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Optional, Union

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_flow_map_euler_discrete import FlowMapEulerDiscreteSchedulerOutput
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from diffusers.utils import logging

from anyflow.schedulers import time_weight_util

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class FlowMapDiscreteScheduler(SchedulerMixin, ConfigMixin):
    order = 1

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
        weight_type: str = 'gaussian',
        use_corrector: bool = False,
        shift_terminal: Optional[float] = None,
        final_step_size_scale: float = 1.0,
    ):
        if not math.isfinite(final_step_size_scale) or final_step_size_scale <= 0:
            raise ValueError('final_step_size_scale must be finite and positive.')
        if final_step_size_scale != 1.0 and shift_terminal is not None:
            raise ValueError('final_step_size_scale requires shift_terminal=None.')
        self.set_timesteps(num_train_timesteps, device='cpu')

    def adaptive_weighting(self, loss, p=1.0, eps=1e-3):
        weight = 1.0 / torch.pow(loss.detach() + eps, p)
        return weight * loss

    @torch.no_grad()
    def get_time_weight(self, t):
        assert torch.all((t >= 0) & (t <= 1)), 'time weight expects raw t in [0, 1]'
        if self.config.weight_type == 'gaussian':
            return time_weight_util.gaussian_time_weight(t).to(t.device)
        elif self.config.weight_type == 'waver':
            return time_weight_util.waver_time_weight(t).to(t.device)
        elif self.config.weight_type == 'logit_normal':
            return time_weight_util.logit_normal_time_weight(t).to(t.device)
        else:
            raise ValueError(f'Invalid weight type: {self.config.weight_type}')

    @torch.no_grad()
    def get_gap_weight(self, gap, tau=0.25):
        tau = max(float(tau), 1e-6)
        normalizer = tau * (1.0 - math.exp(-1.0 / tau))
        gap = gap.float().clamp(0, 1)
        return torch.exp(-gap / tau) / normalizer

    def _expand_timestep(self, timestep, target):
        timestep = timestep.float() / self.config.num_train_timesteps
        while timestep.ndim < target.ndim:
            timestep = timestep[..., None]
        return timestep

    def scale_noise(self, sample: torch.FloatTensor, timestep: Union[float, torch.FloatTensor], noise: Optional[torch.FloatTensor] = None) -> torch.FloatTensor:  # noqa: E501
        timestep = self._expand_timestep(timestep, noise)
        sample = timestep * noise + (1.0 - timestep) * sample
        return sample.to(noise.dtype)

    def scale_local_noise(self, sample: torch.FloatTensor, start_timestep: Union[float, torch.FloatTensor], timestep: Union[float, torch.FloatTensor], noise: Optional[torch.FloatTensor] = None) -> torch.FloatTensor:  # noqa: E501
        noise_scale = self._local_noise_scale(start_timestep, timestep, noise)
        start_timestep = self._expand_timestep(start_timestep, noise)
        timestep = self._expand_timestep(timestep, noise)
        keep_sample = (1.0 - timestep) / (1.0 - start_timestep).clamp_min(1e-6)
        sample = keep_sample * sample + noise_scale * noise
        return sample.to(noise.dtype)

    def _local_noise_scale(self, start_timestep: Union[float, torch.FloatTensor], timestep: Union[float, torch.FloatTensor], noise: torch.FloatTensor) -> torch.FloatTensor:  # noqa: E501
        start_timestep = self._expand_timestep(start_timestep, noise)
        timestep = self._expand_timestep(timestep, noise)
        keep_sample = (1.0 - timestep) / (1.0 - start_timestep).clamp_min(1e-6)
        return (timestep.square() - (keep_sample * start_timestep).square()).clamp_min(1e-8).sqrt()

    def velocity_to_score(self, sample: torch.FloatTensor, timestep: Union[float, torch.FloatTensor], velocity: torch.FloatTensor) -> torch.FloatTensor:  # noqa: E501
        timestep = self._expand_timestep(timestep, velocity)
        score = -(sample.float() + (1.0 - timestep) * velocity.float()) / timestep.clamp_min(1e-6)
        return score.to(velocity.dtype)

    def noise_to_score(self, noise: torch.FloatTensor, start_timestep: Union[float, torch.FloatTensor], timestep: Union[float, torch.FloatTensor]) -> torch.FloatTensor:  # noqa: E501
        noise_scale = self._local_noise_scale(start_timestep, timestep, noise)
        score = -noise.float() / noise_scale.clamp_min(1e-6)
        return score.to(noise.dtype)

    def velocity_to_start_sample(self, sample: torch.FloatTensor, velocity: torch.FloatTensor, start_timestep: Union[float, torch.FloatTensor], timestep: Union[float, torch.FloatTensor]) -> torch.FloatTensor:  # noqa: E501
        start_timestep = self._expand_timestep(start_timestep, sample)
        timestep = self._expand_timestep(timestep, sample)
        one_minus_start = (1.0 - start_timestep).clamp_min(1e-6)
        keep_sample = (1.0 - timestep) / one_minus_start
        noise_var = (timestep.square() - (keep_sample * start_timestep).square()).clamp_min(1e-8)

        input_weight = timestep + start_timestep.square() * keep_sample / one_minus_start
        denom = timestep / one_minus_start
        return (input_weight * sample.float() - noise_var * velocity.float()) / denom.clamp_min(1e-6)

    def apply_shift(self, sigmas, shift=None):
        """Map raw times through the scheduler shift for training and inference."""
        sigmas = sigmas.float()
        shift = self.config.shift if shift is None else shift
        if shift == 1.0:
            return sigmas
        return shift * sigmas / (1 + (shift - 1) * sigmas)

    def stretch_shift_to_terminal(self, sigmas):
        if not 0 <= self.config.shift_terminal < 1:
            raise ValueError(f'shift_terminal must be in [0, 1), got {self.config.shift_terminal}')
        one_minus_z = 1 - sigmas
        scale_factor = one_minus_z[-1] / (1 - self.config.shift_terminal)
        return 1 - one_minus_z / scale_factor

    def get_raw_timesteps(self, num_inference_steps: int, device=None):
        timesteps = torch.linspace(1.0, 0.0, num_inference_steps + 1, dtype=torch.float64, device=device)
        if self.config.final_step_size_scale != 1.0:
            timesteps[:-1] = 1.0 - torch.arange(num_inference_steps, dtype=torch.float64, device=device) / (
                num_inference_steps - 1 + self.config.final_step_size_scale)
        return timesteps.float()

    def set_timesteps(self, num_inference_steps: Optional[int] = None, device: Union[str, torch.device] = None):
        if self.config.shift_terminal is None:
            timesteps = self.get_raw_timesteps(num_inference_steps, device=device)[:-1]
            timesteps = self.apply_shift(timesteps)
        else:
            timesteps = torch.linspace(float(self.config.num_train_timesteps), 1.0, num_inference_steps, dtype=torch.float64, device=device) / self.config.num_train_timesteps
            timesteps = self.apply_shift(timesteps)
            timesteps = self.stretch_shift_to_terminal(timesteps)
        self.timesteps = timesteps * self.config.num_train_timesteps
        self.last_sample = None
        self.last_x0_pred = None

    def step(self, model_output, timestep=None, sample=None, r_timestep=None, return_dict=True):

        t_idx = self.index_for_timestep(timestep)
        if r_timestep is None:
            r_timestep = self.timesteps[t_idx + 1] if t_idx < self.timesteps.shape[0] - 1 else torch.zeros_like(timestep)

        timestep = self._expand_timestep(timestep, model_output)
        r_timestep = self._expand_timestep(r_timestep, model_output)
        current_sample = sample
        if self.config.use_corrector:
            current_x0_pred = sample - timestep * model_output
            if t_idx > 0 and self.last_sample is not None and self.last_x0_pred is not None:
                prev_timestep = self._expand_timestep(self.timesteps[t_idx - 1].to(device=sample.device), model_output)
                alpha_h_phi_1 = (timestep - prev_timestep) / prev_timestep
                current_sample = (timestep / prev_timestep * self.last_sample - alpha_h_phi_1 * self.last_x0_pred - alpha_h_phi_1 * 0.5 * (current_x0_pred - self.last_x0_pred)).to(sample.dtype)
            self.last_sample = current_sample
            self.last_x0_pred = current_x0_pred

        if self.config.use_corrector:
            current_sample = current_sample.to(torch.float32)
        prev_sample = current_sample - (timestep - r_timestep) * model_output

        if not return_dict:
            return (prev_sample.to(model_output.dtype),)

        return FlowMapEulerDiscreteSchedulerOutput(prev_sample=prev_sample.to(model_output.dtype))

    # compatible with diffusers.schedulers.scheduling_flow_map_euler_discrete.FlowMapEulerDiscreteScheduler
    def set_begin_index(self, begin_index: int = 0):
        self._begin_index = begin_index

    def index_for_timestep(self, timestep):
        t_value = float(timestep.flatten()[0].item()) if torch.is_tensor(timestep) else float(timestep)
        diffs = (self.timesteps.float() - t_value).abs()
        idx = int(diffs.argmin().item())
        return idx
