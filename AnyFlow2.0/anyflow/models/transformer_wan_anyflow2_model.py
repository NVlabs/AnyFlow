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

import copy
from typing import Any

import torch
from diffusers import WanTransformer3DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import apply_lora_scale

from anyflow.utils.logger_util import get_logger
from anyflow.utils.registry import MODEL_REGISTRY


class anyflow2CurvatureHead(torch.nn.Module):
    """Global raw-time triangular bases, averaged over model time, with [B, F, Q] queries."""

    def __init__(self, base_proj: torch.nn.Linear, num_horizon_basis: int, shift: float, num_train_timesteps: int = 1000):
        super().__init__()
        if shift <= 0:
            raise ValueError('AnyFlow2 basis shift must be positive.')
        self.shift = float(shift)
        self.num_train_timesteps = num_train_timesteps
        self.in_features = base_proj.in_features
        self.out_features = base_proj.out_features
        self.num_horizon_basis = num_horizon_basis

        self.basis_proj = torch.nn.Linear(
            base_proj.in_features,
            base_proj.out_features * num_horizon_basis,
            bias=base_proj.bias is not None,
            dtype=base_proj.weight.dtype,
            device=base_proj.weight.device,
        )
        with torch.no_grad():
            self.basis_proj.weight.copy_(base_proj.weight.detach().repeat(num_horizon_basis, 1))
            if base_proj.bias is not None:
                self.basis_proj.bias.copy_(base_proj.bias.detach().repeat(num_horizon_basis))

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

    def _horizon_weights(self, value: torch.Tensor):
        value = value.float()
        if self.num_horizon_basis == 1:
            return torch.ones(*value.shape, 1, device=value.device, dtype=value.dtype)

        centers = torch.linspace(0.0, 1.0, self.num_horizon_basis, device=value.device, dtype=value.dtype)
        return (1.0 - (value.unsqueeze(-1) - centers).abs() * (self.num_horizon_basis - 1)).clamp_min(0.0)

    def _raw_time(self, model_time):
        # Wan model time is sigma(raw_time) * num_train_timesteps.
        sigma = model_time.double() / self.num_train_timesteps
        return sigma / (self.shift - (self.shift - 1) * sigma)

    def _coefficients(self, query_timesteps, query_r_timesteps):
        qa, qb = torch.broadcast_tensors(self._raw_time(query_timesteps), self._raw_time(query_r_timesteps))
        start, end = 1 - qa, 1 - qb
        eps = 1e-5
        in_range = (start >= -eps) & (start <= 1 + eps) & (end >= -eps) & (end <= 1 + eps) & (start <= end + eps)
        if not torch.all(in_range):
            raise ValueError('Query intervals must follow descending raw time within [0, 1].')
        start, end = start.clamp(0, 1), end.clamp(0, 1)
        point_coeffs = self._horizon_weights(start)
        if self.num_horizon_basis == 1:
            return point_coeffs

        spacing = 1.0 / (self.num_horizon_basis - 1)
        centers = torch.linspace(0, 1, self.num_horizon_basis, device=start.device, dtype=start.dtype)
        k = self.shift - 1

        def integrate_segment(left, right, slope, value_at_left):
            length = (right - left).clamp_min(0)
            z_left = 1 + k * (1 - left)
            z_right = z_left - k * length
            mass = self.shift * length / (z_left * z_right)
            beta = k * length / z_left
            # Exact weighted mean position within this segment. Its series avoids
            # cancellation near beta=0 and includes the shift=1 limit.
            small = beta.abs() < 1e-3
            safe_beta = torch.where(small, torch.full_like(beta, 0.5), beta)
            fraction = (safe_beta + (1 - safe_beta) * torch.log1p(-safe_beta)) / safe_beta.square()
            fraction = torch.where(small, 0.5 + beta / 6 + beta.square() / 12 + beta.pow(3) / 20, fraction)
            return mass * (value_at_left + slope * length * fraction)

        # Integrate each linear half of each basis against the positive sigma interval measure.
        left = torch.maximum(start[..., None], centers - spacing)
        right = torch.minimum(end[..., None], centers)
        rising = integrate_segment(left, right, 1 / spacing, 1 + (left - centers) / spacing)
        left = torch.maximum(start[..., None], centers)
        right = torch.minimum(end[..., None], centers + spacing)
        falling = integrate_segment(left, right, -1 / spacing, 1 - (left - centers) / spacing)

        interval = end - start
        z_start = 1 + k * (1 - start)
        z_end = 1 + k * (1 - end)
        delta = self.shift * interval / (z_start * z_end)
        safe_delta = torch.where(delta == 0, torch.ones_like(delta), delta)
        avg_coeffs = (rising + falling) / safe_delta[..., None]
        return torch.where((interval < 1e-6)[..., None], point_coeffs.double(), avg_coeffs).float()

    def forward(
        self,
        hidden_states,
        timestep=None,
        r_timestep=None,
        query_timesteps=None,
        query_r_timesteps=None,
    ):
        if r_timestep is None:
            raise ValueError('anyflow2CurvatureHead requires r_timestep.')

        assert timestep.ndim == 2 and r_timestep.ndim == 2
        has_explicit_query = query_timesteps is not None
        timestep = timestep[:, :, None]
        r_timestep = r_timestep[:, :, None]
        if query_timesteps is None:
            query_timesteps = timestep
            query_r_timesteps = r_timestep
        else:
            assert query_timesteps.ndim == 3 and query_r_timesteps.ndim == 3

        _, _, query_timesteps, query_r_timesteps = torch.broadcast_tensors(timestep, r_timestep, query_timesteps, query_r_timesteps)
        coeffs = self._coefficients(query_timesteps, query_r_timesteps)
        basis_outputs = self.basis_proj(hidden_states)
        basis_outputs = basis_outputs.reshape(hidden_states.shape[0], hidden_states.shape[1], self.num_horizon_basis, -1)

        if hidden_states.shape[1] % coeffs.shape[1] != 0:
            raise ValueError(f'Cannot expand {coeffs.shape[1]} query coefficients to {hidden_states.shape[1]} hidden tokens.')
        coeffs = coeffs.repeat_interleave(hidden_states.shape[1] // coeffs.shape[1], dim=1)
        head_outputs = torch.einsum('bnkd,bnqk->bqnd', basis_outputs, coeffs.to(basis_outputs.dtype)).contiguous()
        if not has_explicit_query:
            head_outputs = head_outputs[:, 0]
        return head_outputs


@MODEL_REGISTRY.register()
class WanAnyFlow2Transformer3DModel(WanTransformer3DModel):
    _keep_in_fp32_modules = [*WanTransformer3DModel._keep_in_fp32_modules, 'delta_embedder']

    def setup_flowmap_model(self):
        self.delta_embedder = copy.deepcopy(self.condition_embedder.time_embedder)
        self.register_buffer('delta_emb_gate', torch.tensor([self.config.gate_value], dtype=torch.float32), persistent=False)

    def setup_continuous_basis_model(self, num_horizon_basis: int, shift: float, num_train_timesteps: int = 1000):
        self.proj_out = anyflow2CurvatureHead(self.proj_out, num_horizon_basis, shift, num_train_timesteps)
        get_logger().info(
            f'Replaced Wan output head with raw-time bases: num_horizon_basis={num_horizon_basis}, '
            f'shift={shift}, num_train_timesteps={num_train_timesteps}.'
        )

    def build_anyflow2_condition_embedding(
        self,
        timestep: torch.Tensor,
        r_timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        timestep_seq_len: int | None = None,
    ):
        deltatime_type = getattr(self.config, 'deltatime_type', None)
        if r_timestep is None or deltatime_type is None:
            return self.condition_embedder(
                timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len=timestep_seq_len
            )

        if deltatime_type == 'r':
            delta_timestep = r_timestep
        elif deltatime_type == 't-r':
            delta_timestep = timestep - r_timestep
        else:
            raise NotImplementedError(f'Unsupported deltatime_type: {deltatime_type}')

        timestep = self.condition_embedder.timesteps_proj(timestep)
        delta_timestep = self.condition_embedder.timesteps_proj(delta_timestep)
        if timestep_seq_len is not None:
            timestep = timestep.unflatten(0, (-1, timestep_seq_len))
            delta_timestep = delta_timestep.unflatten(0, (-1, timestep_seq_len))

        time_embedder_dtype = next(iter(self.condition_embedder.time_embedder.parameters())).dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.condition_embedder.time_embedder(timestep).type_as(encoder_hidden_states)

        delta_embedder_dtype = next(iter(self.delta_embedder.parameters())).dtype
        if delta_timestep.dtype != delta_embedder_dtype and delta_embedder_dtype != torch.int8:
            delta_timestep = delta_timestep.to(delta_embedder_dtype)
        delta_temb = self.delta_embedder(delta_timestep).type_as(encoder_hidden_states)

        gate = self.delta_emb_gate.to(device=temb.device, dtype=temb.dtype)
        temb = (1 - gate) * temb + gate * delta_temb
        timestep_proj = self.condition_embedder.time_proj(self.condition_embedder.act_fn(temb))

        encoder_hidden_states = self.condition_embedder.text_embedder(encoder_hidden_states)
        if encoder_hidden_states_image is not None:
            encoder_hidden_states_image = self.condition_embedder.image_embedder(encoder_hidden_states_image)

        return temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image

    @apply_lora_scale('attention_kwargs')
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        r_timestep: torch.LongTensor | None = None,
        query_timesteps: torch.LongTensor | None = None,
        query_r_timesteps: torch.LongTensor | None = None,
        encoder_hidden_states_image: torch.Tensor | None = None,
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
        skip_layers: list[int] | tuple[int, ...] | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        rotary_emb = self.rope(hidden_states)

        hidden_states = self.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2)
        hidden_states = hidden_states.contiguous()
        sequence_length = hidden_states.shape[1]

        if timestep.ndim == 2:
            ts_seq_len = timestep.shape[1]
        else:
            ts_seq_len = None

        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.build_anyflow2_condition_embedding(
            timestep.flatten() if timestep.ndim == 2 else timestep,
            r_timestep.flatten() if timestep.ndim == 2 and r_timestep is not None else r_timestep,
            encoder_hidden_states,
            encoder_hidden_states_image,
            timestep_seq_len=ts_seq_len,
        )
        if ts_seq_len is not None:
            if ts_seq_len != sequence_length:
                if sequence_length % ts_seq_len != 0:
                    raise ValueError(f'Cannot expand {ts_seq_len} timestep embeddings to {sequence_length} hidden tokens.')
                repeat = sequence_length // ts_seq_len
                temb = temb.repeat_interleave(repeat, dim=1)
                timestep_proj = timestep_proj.repeat_interleave(repeat, dim=1)
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

        skip_layers = set(skip_layers or [])
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for block_idx, block in enumerate(self.blocks):
                if block_idx in skip_layers:
                    continue
                hidden_states = self._gradient_checkpointing_func(
                    block, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
                )
        else:
            for block_idx, block in enumerate(self.blocks):
                if block_idx in skip_layers:
                    continue
                hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)

        if temb.ndim == 3:
            shift, scale = (self.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            shift, scale = (self.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)

        shift = shift.to(hidden_states.device)
        scale = scale.to(hidden_states.device)

        hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
        if isinstance(self.proj_out, anyflow2CurvatureHead):
            hidden_states = self.proj_out(
                hidden_states,
                timestep=timestep,
                r_timestep=r_timestep,
                query_timesteps=query_timesteps,
                query_r_timesteps=query_r_timesteps,
            )
        else:
            hidden_states = self.proj_out(hidden_states)

        if hidden_states.ndim == 4:
            hidden_states = hidden_states.reshape(
                batch_size, hidden_states.shape[1], post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
            )
            hidden_states = hidden_states.permute(0, 1, 8, 2, 5, 3, 6, 4, 7)
            output = hidden_states.flatten(7, 8).flatten(5, 6).flatten(3, 4).contiguous()
        else:
            hidden_states = hidden_states.reshape(
                batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
            )
            hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
            output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3).contiguous()

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)
