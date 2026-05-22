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

"""Convert an AnyFlow training checkpoint into a diffusers ``save_pretrained`` directory.

The AnyFlow training loop in this repository emits ``.pt`` files containing an ``ema`` key whose
value is a flat transformer state dict (see ``far/main.py`` ``save_checkpoint``). This script:

1. Loads the matching base Wan2.1 pipeline from the Hub (provides VAE, tokenizer, text encoder).
2. Constructs an ``AnyFlowTransformer3DModel`` (bidirectional) or ``AnyFlowFARTransformer3DModel``
   (FAR causal) **from the diffusers library** with the right config flags.
3. Loads the ``ema`` weights into the transformer.
4. Wraps everything in an ``AnyFlowPipeline`` / ``AnyFlowFARPipeline`` (also from diffusers).
5. Calls ``pipeline.save_pretrained(output_dir)``.

Unlike earlier revisions of this script, the resulting directory is the **canonical diffusers
layout** — ``model_index.json`` references ``AnyFlowPipeline`` / ``AnyFlowFARPipeline`` /
``AnyFlowTransformer3DModel`` / ``AnyFlowFARTransformer3DModel`` /
``FlowMapEulerDiscreteScheduler``, all importable from ``diffusers`` directly — so the output
loads via ``AnyFlowPipeline.from_pretrained(...)`` without any compat shim.

Requires diffusers ≥ 0.36 (with AnyFlow merged via huggingface/diffusers#13745).

CLI:
    python -m scripts.convert_model.convert_anyflow_to_diffusers \\
        model_type=AnyFlow-Wan2.1-T2V-14B-Diffusers \\
        model_path=experiments/pretrained_models/AnyFlow_Demo/anyflow_v1.0/anyflow-wan-14b.pt \\
        model_save_dir=experiments/pretrained_models/AnyFlow-Diffusers-V1.0
"""

import logging
import os
from dataclasses import dataclass

import torch
from omegaconf import MISSING, OmegaConf

try:
    from diffusers import (
        AnyFlowFARPipeline,
        AnyFlowFARTransformer3DModel,
        AnyFlowPipeline,
        AnyFlowTransformer3DModel,
        FlowMapEulerDiscreteScheduler,
    )
except ImportError as exc:
    raise ImportError(
        'This conversion script requires the diffusers AnyFlow classes '
        '(huggingface/diffusers#13745, available in diffusers ≥ 0.36). '
        'Upgrade with `pip install -U diffusers`.'
    ) from exc


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')


# Per-variant configuration. `base_model` is fetched from the Hub to source the matching VAE /
# tokenizer / text encoder; the transformer is rebuilt locally and the AnyFlow weights are loaded.
VARIANTS = {
    'AnyFlow-FAR-Wan2.1-1.3B-Diffusers': {
        'base_model': 'Wan-AI/Wan2.1-T2V-1.3B-Diffusers',
        'transformer_cls': AnyFlowFARTransformer3DModel,
        'transformer_kwargs': {
            'full_chunk_limit': 3,
            'compressed_patch_size': [1, 4, 4],
        },
        'pipeline_cls': AnyFlowFARPipeline,
    },
    'AnyFlow-FAR-Wan2.1-14B-Diffusers': {
        'base_model': 'Wan-AI/Wan2.1-T2V-14B-Diffusers',
        'transformer_cls': AnyFlowFARTransformer3DModel,
        'transformer_kwargs': {
            'full_chunk_limit': 3,
            'compressed_patch_size': [1, 4, 4],
        },
        'pipeline_cls': AnyFlowFARPipeline,
    },
    'AnyFlow-Wan2.1-T2V-1.3B-Diffusers': {
        'base_model': 'Wan-AI/Wan2.1-T2V-1.3B-Diffusers',
        'transformer_cls': AnyFlowTransformer3DModel,
        'transformer_kwargs': {},
        'pipeline_cls': AnyFlowPipeline,
    },
    'AnyFlow-Wan2.1-T2V-14B-Diffusers': {
        'base_model': 'Wan-AI/Wan2.1-T2V-14B-Diffusers',
        'transformer_cls': AnyFlowTransformer3DModel,
        'transformer_kwargs': {},
        'pipeline_cls': AnyFlowPipeline,
    },
}


@dataclass
class ConvertAnyflowToDiffusersConfig:
    """CLI keys for `python -m scripts.convert_model.convert_anyflow_to_diffusers key=value ...`."""

    # Causal: AnyFlow-FAR-Wan2.1-1.3B-Diffusers | AnyFlow-FAR-Wan2.1-14B-Diffusers
    # Bidirectional: AnyFlow-Wan2.1-T2V-1.3B-Diffusers | AnyFlow-Wan2.1-T2V-14B-Diffusers
    model_type: str = 'AnyFlow-FAR-Wan2.1-1.3B-Diffusers'
    # Path to the AnyFlow .pt checkpoint (expects an `ema` entry in the dict).
    model_path: str = MISSING
    # Output directory; the variant name is appended automatically (matches the released layout).
    model_save_dir: str = MISSING
    # Scheduler hyperparameters. Defaults match the released AnyFlow distillation recipe; override
    # when converting a checkpoint trained with a different schedule (e.g. a higher-resolution run
    # that re-tuned `shift`). Reading from the training yaml is also fine — just pass the value.
    shift: float = 5.0
    num_train_timesteps: int = 1000
    # Which state dict to read from the .pt. `ema` is the released setting; `model_state_dict_g`
    # is the raw (non-EMA) generator weights, useful for ablation runs.
    source: str = 'ema'


def build_pipeline(
    model_type: str,
    model_path: str,
    shift: float = 5.0,
    num_train_timesteps: int = 1000,
    source: str = 'ema',
):
    if model_type not in VARIANTS:
        raise ValueError(f'Unknown model_type {model_type!r}. Choices: {list(VARIANTS)}.')
    if source not in {'ema', 'model_state_dict_g'}:
        raise ValueError(f"Unknown source {source!r}. Choices: 'ema', 'model_state_dict_g'.")
    spec = VARIANTS[model_type]

    # Construct the diffusers transformer with the variant's per-variant config (FAR adds
    # compressed_patch_size + full_chunk_limit). gate_value / deltatime_type match the
    # released AnyFlow distillation recipe.
    transformer = spec['transformer_cls'].from_pretrained(
        spec['base_model'],
        subfolder='transformer',
        gate_value=0.25,
        deltatime_type='r',
        **spec['transformer_kwargs'],
    )

    # AnyFlow training checkpoints store the EMA state alongside a bit of Python metadata, so
    # `weights_only=False` is required for the unpickle. Only run this script on checkpoints you
    # trust. `strict=False` accommodates the EMA bookkeeping keys; tensor keys are bit-exact
    # compatible between FAR_Wan_Transformer3DModel and the diffusers AnyFlow classes (verified
    # against the released NVlabs checkpoints).
    raw = torch.load(model_path, map_location='cpu', weights_only=False)
    if source not in raw:
        raise KeyError(
            f"Checkpoint at {model_path!r} has no key {source!r}. "
            f"Available top-level keys: {list(raw.keys())[:8]}."
        )
    state_dict = raw[source]
    missing, unexpected = transformer.load_state_dict(state_dict, strict=False)
    if unexpected:
        head = ', '.join(unexpected[:5]) + ('...' if len(unexpected) > 5 else '')
        logger.warning('Unexpected keys in state dict (ignored): %s', head)
    if missing:
        head = ', '.join(missing[:5]) + ('...' if len(missing) > 5 else '')
        logger.warning('Missing keys not loaded from state dict: %s', head)

    transformer = transformer.to('cuda', dtype=torch.bfloat16)

    scheduler = FlowMapEulerDiscreteScheduler(num_train_timesteps=num_train_timesteps, shift=shift)

    pipeline = spec['pipeline_cls'].from_pretrained(
        spec['base_model'],
        transformer=transformer,
        scheduler=scheduler,
    )
    pipeline.to('cuda')
    return pipeline


if __name__ == '__main__':
    cfg: ConvertAnyflowToDiffusersConfig = OmegaConf.merge(
        OmegaConf.structured(ConvertAnyflowToDiffusersConfig),
        OmegaConf.from_cli(),
    )

    save_dir = os.path.join(cfg.model_save_dir, cfg.model_type)
    os.makedirs(save_dir, exist_ok=True)

    pipeline = build_pipeline(
        cfg.model_type,
        cfg.model_path,
        shift=cfg.shift,
        num_train_timesteps=cfg.num_train_timesteps,
        source=cfg.source,
    )
    pipeline.save_pretrained(save_dir)
    logger.info(
        'Saved %s pipeline to %s (scheduler: shift=%s num_train_timesteps=%s, source=%s)',
        cfg.model_type, save_dir, cfg.shift, cfg.num_train_timesteps, cfg.source,
    )
