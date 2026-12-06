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

import numpy as np
import torch
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

from anyflow.utils.dist_util import is_main_process


class ShardEMA(nn.Module):
    def __init__(self, fsdp_model, decay=0.999, warmup_step=0, decay_type='fixed', cpu_offload=False):
        super().__init__()
        self.decay = decay
        self.warmup_step = warmup_step
        self.decay_type = decay_type
        self.cpu_offload = cpu_offload
        self.shadow = {}

        if self.decay_type == 'power':
            self.ema_exp_coefficient = np.roots([1, 7, 16 - decay**-2, 12 - decay**-2]).real.max()
        elif self.decay_type != 'fixed':
            raise ValueError(f'Unsupported EMA decay type: {self.decay_type}')

        for name, param in fsdp_model.named_parameters():
            if param.requires_grad:
                buffer = param.detach().clone().float()
                if self.cpu_offload:
                    buffer = buffer.cpu()
                self.register_buffer(name.replace('.', '_'), buffer)

    def single_state_dict(self, fsdp_model):
        self.store(fsdp_model)
        self.copy_to(fsdp_model)

        state_dict = get_model_state_dict(fsdp_model, options=StateDictOptions(full_state_dict=True, cpu_offload=self.cpu_offload))

        self.restore(fsdp_model)

        if is_main_process():
            return state_dict
        else:
            return {}

    def state_dict(self):
        return super().state_dict()

    def load_state_dict(self, state_dict: dict):
        super().load_state_dict(state_dict)

    @torch.no_grad()
    def store(self, fsdp_model):
        self.original = {}
        for name, param in fsdp_model.named_parameters():
            value = param.detach().clone()
            if self.cpu_offload:
                value = value.cpu()
            self.original[name] = value

    @torch.no_grad()
    def restore(self, fsdp_model):
        if self.original is None:
            raise RuntimeError('Must call `store()` before `restore()`.')

        for name, param in fsdp_model.named_parameters():
            param.copy_(self.original[name].to(device=param.device, dtype=param.dtype))

        self.original = None

    def get_decay(self, step: int) -> float:
        assert step >= 0
        if self.decay_type == 'power':
            return (1 - 1 / (step + 1)) ** (self.ema_exp_coefficient + 1)
        elif self.decay_type == 'fixed':
            if step >= self.warmup_step:
                return self.decay
            else:
                return 0

    @torch.no_grad()
    def step(self, fsdp_model, step):
        decay = self.get_decay(step)

        for name, param in fsdp_model.named_parameters():
            if name.replace('.', '_') in self._buffers:
                value = param.detach().float()
                if self.cpu_offload:
                    value = value.cpu()
                self.get_buffer(name.replace('.', '_')).mul_(decay).add_(value, alpha=1. - decay)

    @torch.no_grad()
    def copy_to(self, fsdp_model):
        for name, param in fsdp_model.named_parameters():
            if name.replace('.', '_') in self._buffers:
                param.copy_(self.get_buffer(name.replace('.', '_')).to(device=param.device, dtype=param.dtype))
