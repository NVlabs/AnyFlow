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

import torch
from diffusers import MiniMaxH3Transformer3DModel
from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM, MiniMaxH3TransformerOutput
from diffusers.utils import apply_lora_scale

from anyflow.utils.logger_util import get_logger
from anyflow.utils.registry import MODEL_REGISTRY


class Anyflow2CurvatureHead(torch.nn.Module):
    """Triangular bases in global raw time, averaged over H3 model time."""

    def __init__(self, base_proj: torch.nn.Linear, num_horizon_basis: int, shift: float):
        super().__init__()
        if shift <= 0:
            raise ValueError('AnyFlow2 basis shift must be positive.')
        self.shift = float(shift)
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
        value = value.float().clamp(0.0, 1.0)
        if self.num_horizon_basis == 1:
            return torch.ones(*value.shape, 1, device=value.device, dtype=value.dtype)

        centers = torch.linspace(0.0, 1.0, self.num_horizon_basis, device=value.device, dtype=value.dtype)
        return (1.0 - (value.unsqueeze(-1) - centers).abs() * (self.num_horizon_basis - 1)).clamp_min(0.0)

    def _raw_time(self, model_time):
        # H3 model time is 1 - sigma(raw_time).
        model_time = model_time.double()
        return (1 - model_time) / (1 + (self.shift - 1) * model_time)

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

        # Integrate each linear half of each basis against d(model_time)/du.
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

    def forward(self, hidden_states, timestep=None, r_timestep=None, query_timesteps=None, query_r_timesteps=None):
        """Project [B, N, D] tokens using [B or 1, N] parents and [B or 1, N, Q] queries."""
        if (query_timesteps is None) != (query_r_timesteps is None):
            raise ValueError('query_timesteps and query_r_timesteps must be passed together for AnyFlow2 curvature head.')
        if r_timestep is None:
            raise ValueError('Anyflow2CurvatureHead requires r_timestep.')

        has_explicit_query = query_timesteps is not None
        assert timestep.ndim == 2 and r_timestep.ndim == 2
        assert timestep.shape == r_timestep.shape and timestep.shape[1] == hidden_states.shape[1]
        timestep = timestep[:, :, None]
        r_timestep = r_timestep[:, :, None]
        if query_timesteps is None:
            query_timesteps = timestep
            query_r_timesteps = r_timestep
        else:
            assert query_timesteps.ndim == 3 and query_r_timesteps.ndim == 3
            assert query_timesteps.shape == query_r_timesteps.shape and query_timesteps.shape[1] == hidden_states.shape[1]

        _, _, query_timesteps, query_r_timesteps = torch.broadcast_tensors(timestep, r_timestep, query_timesteps, query_r_timesteps)
        coeffs = self._coefficients(query_timesteps, query_r_timesteps)
        basis_outputs = self.basis_proj(hidden_states).unflatten(-1, (self.num_horizon_basis, self.out_features))
        head_outputs = torch.einsum('bnkd,bnqk->bqnd', basis_outputs, coeffs.to(basis_outputs.dtype)).contiguous()
        if not has_explicit_query:
            head_outputs = head_outputs[:, 0]
        return head_outputs


@MODEL_REGISTRY.register()
class MiniMaxH3AnyFlow2Transformer3DModel(MiniMaxH3Transformer3DModel):
    _keep_in_fp32_modules = [*MiniMaxH3Transformer3DModel._keep_in_fp32_modules, 'delta_embedder']

    def setup_flowmap_model(self):
        self.delta_embedder = copy.deepcopy(self.time_embedder)
        self.register_buffer('delta_emb_gate', torch.tensor([self.config.gate_value], dtype=torch.float32), persistent=False)

    def setup_continuous_basis_model(self, num_horizon_basis: int, video_shift: float, audio_shift: float):
        self.proj_out = Anyflow2CurvatureHead(self.proj_out, num_horizon_basis, video_shift)
        self.audio_proj_out = Anyflow2CurvatureHead(self.audio_proj_out, num_horizon_basis, audio_shift)
        get_logger().info(
            f'Replaced MiniMax H3 output heads with raw-time bases: num_horizon_basis={num_horizon_basis}, '
            f'video_shift={video_shift}, audio_shift={audio_shift}.'
        )

    def _build_anyflow2_temb(self, timestep, r_timestep):
        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))

        deltatime_type = getattr(self.config, 'deltatime_type', None)
        if r_timestep is None or deltatime_type is None:
            return temb

        if deltatime_type == 'r':
            delta_timestep = r_timestep
        elif deltatime_type == 't-r':
            delta_timestep = timestep - r_timestep
        else:
            raise NotImplementedError(f'Unsupported deltatime_type: {deltatime_type}')

        delta_temb = self.time_proj(delta_timestep)
        delta_temb = self.delta_embedder(delta_temb.to(self.delta_embedder.linear_1.weight.dtype))
        gate = self.delta_emb_gate.to(device=temb.device, dtype=temb.dtype)
        return (1 - gate) * temb + gate * delta_temb.to(temb.dtype)

    @apply_lora_scale('attention_kwargs')
    def forward(
        self,
        hidden_states,
        audio_hidden_states,
        encoder_hidden_states,
        timestep,
        timestep_indices,
        token_tags,
        position_ids,
        video_indices,
        audio_indices,
        text_indices,
        r_timestep=None,
        query_timesteps=None,
        query_r_timesteps=None,
        attention_kwargs=None,
        return_dict=True,
    ):
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(f'`position_ids` must be a `(seq_len, 3)` tensor, got {list(position_ids.shape)}.')
        sequence_length = position_ids.shape[0]
        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
            raise ValueError(
                '`token_tags` and `timestep_indices` must both be `(seq_len,)` tensors matching '
                f'`position_ids`, got {list(token_tags.shape)} and {list(timestep_indices.shape)} '
                f'for seq_len={sequence_length}.'
            )

        rotary_emb = self.rope(position_ids)

        video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        text_embeds = self.token_refiner(text_embeds)

        hidden_states = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
        hidden_states = hidden_states.index_copy(1, text_indices, text_embeds)
        hidden_states = hidden_states.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
        hidden_states = hidden_states.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        temb = self._build_anyflow2_temb(timestep, r_timestep)
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        blocks, norm_out, proj_out, audio_proj_out = self.transformer_blocks, self.norm_out, self.proj_out, self.audio_proj_out
        for block in blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = self._gradient_checkpointing_func(block, hidden_states, temb, adaln_indices, rotary_emb)
            else:
                hidden_states = block(hidden_states, temb, adaln_indices, rotary_emb)

        if isinstance(proj_out, Anyflow2CurvatureHead):
            head_dtype = proj_out.basis_proj.weight.dtype
        else:
            head_dtype = proj_out.weight.dtype
        hidden_states = norm_out(hidden_states, temb, timestep_indices).to(head_dtype)
        if isinstance(proj_out, Anyflow2CurvatureHead):
            token_timestep = timestep.index_select(0, timestep_indices).unsqueeze(0)
            token_r_timestep = None if r_timestep is None else r_timestep.index_select(0, timestep_indices).unsqueeze(0)
            token_query_timesteps = None
            token_query_r_timesteps = None
            if query_timesteps is not None:
                token_query_timesteps = query_timesteps.index_select(0, timestep_indices).unsqueeze(0)
                token_query_r_timesteps = query_r_timesteps.index_select(0, timestep_indices).unsqueeze(0)

            video_output = proj_out(
                hidden_states,
                timestep=token_timestep,
                r_timestep=token_r_timestep,
                query_timesteps=token_query_timesteps,
                query_r_timesteps=token_query_r_timesteps,
            )
            audio_output = audio_proj_out(
                hidden_states,
                timestep=token_timestep,
                r_timestep=token_r_timestep,
                query_timesteps=token_query_timesteps,
                query_r_timesteps=token_query_r_timesteps,
            )
            video_output = video_output.index_select(2, video_indices) if video_output.ndim == 4 else video_output.index_select(1, video_indices)
            audio_output = audio_output.index_select(2, audio_indices) if audio_output.ndim == 4 else audio_output.index_select(1, audio_indices)
        else:
            video_output = proj_out(hidden_states).index_select(1, video_indices)
            audio_output = audio_proj_out(hidden_states).index_select(1, audio_indices)

        if not return_dict:
            return (video_output, audio_output)
        return MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)
