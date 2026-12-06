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
"""Diffusers FLUX.3 backbone with continuous global AnyFlow2 readouts."""

import torch
from diffusers import Flux3Transformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from anyflow.models.transformer_flux1_anyflow2_model import anyflow2CurvatureHead
from anyflow.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register()
class Flux3AnyFlow2Transformer2DModel(Flux3Transformer2DModel):

    def setup_continuous_basis_model(self, num_horizon_basis=64, shift=6.93):
        self.proj_out = anyflow2CurvatureHead(self.proj_out, num_horizon_basis, shift)

    def forward(self, hidden_states, timestep, encoder_hidden_states, r_timestep=None, query_timesteps=None, query_r_timesteps=None, return_dict=True):
        batch, channels, height, width = hidden_states.shape
        timestep = torch.as_tensor(timestep, device=hidden_states.device, dtype=torch.float32).expand(batch)
        tokens = hidden_states.flatten(2).transpose(1, 2)
        image_ids = torch.zeros(height * width, 4, device=hidden_states.device)
        grid = torch.meshgrid(torch.arange(height, device=hidden_states.device), torch.arange(width, device=hidden_states.device), indexing='ij')
        image_ids[:, 1:3] = torch.stack(grid, dim=-1).reshape(-1, 2).float() * .5
        outputs = []
        # Keep each caption's native length: additional padding would change attention.
        for index, text in enumerate(encoder_hidden_states['text']):
            text_ids = torch.zeros(text.shape[0], 4, device=hidden_states.device)
            text_ids[:, 3] = torch.arange(text.shape[0], device=hidden_states.device)
            outputs.append(super().forward(hidden_states=tokens[index:index + 1],
                                           encoder_hidden_states=text[None],
                                           timestep=timestep[index:index + 1],
                                           **({'target_timestep': timestep[index:index + 1]} if self.config.flow_map else {}),
                                           img_ids=image_ids,
                                           txt_ids=text_ids,
                                           return_dict=False)[0])
        output = torch.cat(outputs)
        if isinstance(self.proj_out, anyflow2CurvatureHead):
            end = torch.as_tensor(r_timestep, device=timestep.device, dtype=timestep.dtype).expand(batch)
            output = self.proj_out.integrate(output, timestep, end, query_timesteps, query_r_timesteps)
        if output.ndim == 4:
            output = output.reshape(batch, output.shape[1], height, width, channels).permute(0, 1, 4, 2, 3)
        else:
            output = output.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        return Transformer2DModelOutput(sample=output) if return_dict else (output,)
