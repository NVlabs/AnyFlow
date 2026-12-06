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

import os

import torch

from anyflow.utils.logger_util import get_logger


LORA_STATE_KEYS = ('lora_A', 'lora_B', 'lora_embedding_A', 'lora_embedding_B', 'lora_magnitude_vector')


def is_lora_checkpoint_path(path, pretrained_type=None):
    if pretrained_type is not None:
        return pretrained_type == 'lora'
    return 'lora' in os.path.basename(os.fspath(path)).lower()


def filter_learnable_module(model, target_module_name):
    if target_module_name == 'all-linear':
        return target_module_name
    else:
        assert isinstance(target_module_name, list)
        target_modules = set()
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                for target in target_module_name:
                    if target in name:
                        target_modules.add(name)
        return target_modules


def is_peft_model(model):
    return any(hasattr(module, 'peft_config') for module in model.modules())


def get_lora_state_dict(transformer, state_type, ema=None):
    if state_type == 'model':
        return {name: param.detach() for name, param in transformer.named_parameters() if param.requires_grad}
    else:
        assert state_type == 'ema'
        ema_state_dict = ema.state_dict()
        lora_ema_state_dict = {}

        for name, param in transformer.named_parameters():
            if not param.requires_grad:
                continue

            ema_key = name.replace('.', '_')
            if ema_key in ema_state_dict:
                lora_ema_state_dict[name] = ema_state_dict[ema_key]

        return lora_ema_state_dict


def expand_singlehead_lora(state_dict, num_horizon_basis):
    """Copy H3 single-head LoRA into identical bases, sharing A and repeating B."""
    if num_horizon_basis < 1:
        raise ValueError('num_horizon_basis must be positive.')
    expanded = dict(state_dict)
    for head in ('proj_out', 'audio_proj_out'):
        prefix = f'base_model.model.{head}.'
        for factor in ('lora_A', 'lora_B'):
            source = f'{prefix}{factor}.real.weight'
            target = f'{prefix}basis_proj.{factor}.real.weight'
            if source not in expanded or target in expanded:
                raise ValueError(f'Expected a single-head LoRA weight at {source}.')
            weight = expanded.pop(source)
            expanded[target] = weight.repeat(num_horizon_basis, 1) if factor == 'lora_B' else weight
    return expanded


def load_pretrained_transformer_state(transformer, transformer_cfg):
    pretrained_path = transformer_cfg['pretrained_path']
    pretrained_weight = transformer_cfg.get('pretrained_weight')
    checkpoint = torch.load(pretrained_path, map_location='cpu', weights_only=True, mmap=True)

    assert isinstance(checkpoint, dict), f'Expected pretrained checkpoint to be a dict, got {type(checkpoint).__name__}.'
    assert pretrained_weight is not None and pretrained_weight in checkpoint, f'Pretrained weight {pretrained_weight} is not found in checkpoint.'
    state_dict = checkpoint[pretrained_weight]
    state_key = pretrained_weight

    if is_lora_checkpoint_path(pretrained_path, transformer_cfg.get('pretrained_type')):
        if not is_peft_model(transformer):
            raise ValueError(f'LoRA checkpoint {pretrained_path} requires a PEFT transformer with lora_config.')
        load_type = 'LoRA'
        num_horizon_basis = getattr(getattr(transformer, 'proj_out', None), 'num_horizon_basis', None)
        if num_horizon_basis is not None and hasattr(transformer, 'audio_proj_out') and any(
            f'base_model.model.{head}.lora_A.real.weight' in state_dict for head in ('proj_out', 'audio_proj_out')
        ):
            state_dict = expand_singlehead_lora(state_dict, num_horizon_basis)
            get_logger().info(f'Expanded H3 single-head LoRA into {num_horizon_basis} identical AnyFlow2 bases.')
        copied_keys = _init_missing_delta_lora_from_time_embedder(transformer, state_dict)
        if copied_keys:
            get_logger().info(f'Initialized missing delta_embedder LoRA from time_embedder: {copied_keys}')
    else:
        load_type = 'full'

    missing_keys, unexpected_keys = transformer.load_state_dict(state_dict, strict=False)
    if load_type == 'LoRA':
        lora_keys = [key for key in state_dict if any(lora_key in key for lora_key in LORA_STATE_KEYS)]
        missing_lora_keys = [key for key in missing_keys if any(lora_key in key for lora_key in LORA_STATE_KEYS)]
        unexpected_lora_keys = [key for key in unexpected_keys if any(lora_key in key for lora_key in LORA_STATE_KEYS)]
        if not lora_keys or missing_lora_keys or unexpected_keys:
            raise ValueError(f'LoRA checkpoint mismatch: missing {missing_lora_keys}, unexpected {unexpected_keys}.')
        get_logger().info(
            f'Loaded {load_type} {state_key} weight from {pretrained_path}, '
            f'matched_lora_keys: {len(lora_keys) - len(unexpected_lora_keys)}/{len(lora_keys)}, '
            f'missing_lora_keys: {missing_lora_keys}, unexpected_lora_keys: {unexpected_lora_keys}, '
            f'ignored_missing_non_lora_keys: {len(missing_keys) - len(missing_lora_keys)}'
        )
    else:
        get_logger().info(
            f'Loaded {load_type} {state_key} weight from {pretrained_path}, '
            f'missing_keys: {missing_keys}, unexpected_keys: {unexpected_keys}'
        )
    return missing_keys, unexpected_keys


def _init_missing_delta_lora_from_time_embedder(transformer, state_dict):
    model_state_dict = transformer.state_dict()
    copied_keys = []
    delta_keys = {key.rsplit('delta_embedder.', 1)[1]: key for key in model_state_dict if 'delta_embedder.' in key}
    for src_key, tensor in list(state_dict.items()):
        if 'time_embedder.' not in src_key or not any(lora_key in src_key for lora_key in LORA_STATE_KEYS):
            continue
        dst_key = delta_keys.get(src_key.rsplit('time_embedder.', 1)[1])
        if dst_key is None or dst_key in state_dict:
            continue
        state_dict[dst_key] = tensor.clone()
        copied_keys.append(dst_key)
    return copied_keys
