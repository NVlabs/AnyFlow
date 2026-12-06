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
"""FLUX.1-dev native conditioning with continuous global AnyFlow2 readouts."""

import torch
from diffusers import FluxPipeline, FluxTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from anyflow.utils.registry import MODEL_REGISTRY


class anyflow2CurvatureHead(torch.nn.Module):
    """Project tokens into raw-time bases and read point or interval velocities."""

    def __init__(self, base_proj: torch.nn.Linear, num_horizon_basis: int, shift: float):
        super().__init__()
        if num_horizon_basis < 1 or shift <= 0:
            raise ValueError('AnyFlow2 basis count and shift must be positive.')
        self.num_horizon_basis = int(num_horizon_basis)
        self.shift = float(shift)
        self.in_features = base_proj.in_features
        self.out_features = base_proj.out_features
        self.basis_proj = torch.nn.Linear(self.in_features,
                                          self.out_features * self.num_horizon_basis,
                                          bias=base_proj.bias is not None,
                                          device=base_proj.weight.device,
                                          dtype=base_proj.weight.dtype)
        with torch.no_grad():
            self.basis_proj.weight.copy_(base_proj.weight.repeat(self.num_horizon_basis, 1))
            if base_proj.bias is not None:
                self.basis_proj.bias.copy_(base_proj.bias.repeat(self.num_horizon_basis))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        missing_basis = prefix + 'basis_proj.weight' not in state_dict
        if missing_basis and prefix + 'weight' in state_dict:
            state_dict[prefix + 'basis_proj.weight'] = state_dict[prefix + 'weight'].detach().repeat(self.num_horizon_basis, 1)
            if self.basis_proj.bias is not None and prefix + 'bias' in state_dict:
                state_dict[prefix + 'basis_proj.bias'] = state_dict[prefix + 'bias'].detach().repeat(self.num_horizon_basis)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        for key in (prefix + 'weight', prefix + 'bias'):
            if key in unexpected_keys:
                unexpected_keys.remove(key)

    def _raw_time(self, sigma):
        sigma = sigma.double()
        return sigma / (self.shift - (self.shift - 1) * sigma)

    def _coefficients(self, query_timesteps, query_r_timesteps):
        shift = self.shift
        count = self.num_horizon_basis
        start, end = torch.broadcast_tensors(1 - self._raw_time(query_timesteps), 1 - self._raw_time(query_r_timesteps))
        eps = 1e-5
        in_range = (start >= -eps) & (start <= 1 + eps) & (end >= -eps) & (end <= 1 + eps) & (start <= end + eps)
        if not torch.all(in_range):
            raise ValueError('Query intervals must follow descending raw time within [0, 1].')
        start, end = start.clamp(0, 1), end.clamp(0, 1)
        if count == 1:
            return torch.ones(*start.shape, 1, device=start.device, dtype=torch.float32)
        centers = torch.linspace(0, 1, count, device=start.device, dtype=start.dtype)
        spacing = 1 / (count - 1)
        point = (1 - (start[..., None] - centers).abs() / spacing).clamp_min(0)
        k = shift - 1

        def integrate(left, right, slope, value):
            length = (right - left).clamp_min(0)
            zl = 1 + k * (1 - left)
            zr = zl - k * length
            mass = shift * length / (zl * zr)
            beta = k * length / zl
            small = beta.abs() < 1e-3
            safe = torch.where(small, torch.full_like(beta, .5), beta)
            fraction = (safe + (1 - safe) * torch.log1p(-safe)) / safe.square()
            fraction = torch.where(small, .5 + beta / 6 + beta.square() / 12 + beta.pow(3) / 20, fraction)
            return mass * (value + slope * length * fraction)

        left, right = torch.maximum(start[..., None], centers - spacing), torch.minimum(end[..., None], centers)
        rising = integrate(left, right, 1 / spacing, 1 + (left - centers) / spacing)
        left, right = torch.maximum(start[..., None], centers), torch.minimum(end[..., None], centers + spacing)
        falling = integrate(left, right, -1 / spacing, 1 - (left - centers) / spacing)
        delta = shift * (end - start) / ((1 + k * (1 - start)) * (1 + k * (1 - end)))
        average = (rising + falling) / torch.where(delta == 0, torch.ones_like(delta), delta)[..., None]
        return torch.where(((end - start) < 1e-6)[..., None], point, average).float()

    def forward(self, hidden_states):
        return self.basis_proj(hidden_states).unflatten(-1, (self.num_horizon_basis, self.out_features))

    def integrate(self, bases, timestep, r_timestep, query_timesteps=None, query_r_timesteps=None):
        explicit = query_timesteps is not None
        timestep, r_timestep = timestep[:, None], r_timestep[:, None]
        if not explicit:
            query_timesteps, query_r_timesteps = timestep, r_timestep
        _, _, query_timesteps, query_r_timesteps = torch.broadcast_tensors(timestep, r_timestep, query_timesteps, query_r_timesteps)
        coefficients = self._coefficients(query_timesteps, query_r_timesteps)
        output = torch.einsum('bnkc,bqk->bqnc', bases.float(), coefficients)
        return output if explicit else output[:, 0]


@MODEL_REGISTRY.register()
class Flux1AnyFlow2Transformer2DModel(FluxTransformer2DModel):

    def setup_continuous_basis_model(self, num_horizon_basis=64, shift=3.158192909689767):
        self.proj_out = anyflow2CurvatureHead(self.proj_out, num_horizon_basis, shift)

    def forward(self, hidden_states, timestep, encoder_hidden_states, r_timestep=None, query_timesteps=None, query_r_timesteps=None, return_dict=True):
        if hidden_states.ndim != 4:
            raise ValueError('FLUX.1 AnyFlow2 expects BCHW latents.')
        batch, channels, height, width = hidden_states.shape
        if height % 2 or width % 2 or channels * 4 != self.config.in_channels:
            raise ValueError('Invalid FLUX.1 packed latent shape.')
        timestep = torch.as_tensor(timestep, device=hidden_states.device, dtype=torch.float32).expand(batch)
        text, pooled = encoder_hidden_states['text'], encoder_hidden_states['pooled']
        hidden_states = FluxPipeline._pack_latents(hidden_states, batch, channels, height, width)
        image_ids = FluxPipeline._prepare_latent_image_ids(batch, height // 2, width // 2, hidden_states.device, hidden_states.dtype)
        text_ids = torch.zeros(text.shape[1], 3, device=hidden_states.device, dtype=hidden_states.dtype)

        guidance = torch.full((batch,), getattr(self, 'guidance_embedding', 3.5), device=hidden_states.device, dtype=hidden_states.dtype)
        output = super().forward(hidden_states=hidden_states,
                                 encoder_hidden_states=text,
                                 pooled_projections=pooled,
                                 timestep=timestep,
                                 guidance=guidance,
                                 img_ids=image_ids,
                                 txt_ids=text_ids,
                                 return_dict=False)[0]
        if isinstance(self.proj_out, anyflow2CurvatureHead):
            end = torch.as_tensor(r_timestep, device=timestep.device, dtype=timestep.dtype).expand(batch)
            output = self.proj_out.integrate(output, timestep, end, query_timesteps, query_r_timesteps)

        if output.ndim == 4:
            queries = output.shape[1]
            output = FluxPipeline._unpack_latents(output.flatten(0, 1), height * 8, width * 8, 8)
            output = output.reshape(batch, queries, channels, height, width)
        else:
            output = FluxPipeline._unpack_latents(output, height * 8, width * 8, 8)
        return Transformer2DModelOutput(sample=output) if return_dict else (output, )
