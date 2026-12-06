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

import inspect
import warnings
from contextlib import nullcontext
from copy import deepcopy

import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3FL2VAPrepareLatentsStep,
    MiniMaxH3NoKeyframeAnchorsStep,
    MiniMaxH3PrepareConditionLatentsStep,
    MiniMaxH3PrepareLatentsStep,
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
)
from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3AfterDenoiseStep
from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3DenoiseLoopWrapper, MiniMaxH3LoopDenoiser, MiniMaxH3LoopSchedulerStep
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3AutoBeforeEncodeStep,
    MiniMaxH3AutoDenoiseStep,
    MiniMaxH3AutoTextEncoderStep,
    MiniMaxH3AutoVaeEncoderStep,
    MiniMaxH3Blocks,
    MiniMaxH3CoreDenoiseStep,
    MiniMaxH3DecodeStep,
    MiniMaxH3FL2VACoreDenoiseStep,
    MiniMaxH3Ref2VACoreDenoiseStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
from diffusers.modular_pipelines.modular_pipeline import PipelineState
from diffusers.modular_pipelines.modular_pipeline_utils import InputParam
from torch import nn

from anyflow.utils.registry import PIPELINE_REGISTRY


def _build_row_timestep_pairs(
    video_indices,
    audio_indices,
    num_condition_video_rows,
    num_condition_audio_rows,
    num_text_tokens,
    video_timestep,
    video_r_timestep,
    audio_timestep,
    audio_r_timestep,
    condition_video_timestep,
    condition_audio_timestep,
):
    sequence_length = int(video_indices.numel() + audio_indices.numel() + num_text_tokens)
    row_timesteps = torch.full((sequence_length,), video_timestep, dtype=torch.float32)
    row_r_timesteps = torch.full((sequence_length,), video_r_timestep, dtype=torch.float32)

    row_timesteps[video_indices[:num_condition_video_rows]] = condition_video_timestep
    row_r_timesteps[video_indices[:num_condition_video_rows]] = condition_video_timestep
    row_timesteps[audio_indices[num_condition_audio_rows:]] = audio_timestep
    row_r_timesteps[audio_indices[num_condition_audio_rows:]] = audio_r_timestep
    row_timesteps[audio_indices[:num_condition_audio_rows]] = condition_audio_timestep
    row_r_timesteps[audio_indices[:num_condition_audio_rows]] = condition_audio_timestep

    unique_pairs, timestep_indices = torch.unique(torch.stack((row_timesteps, row_r_timesteps), dim=-1), sorted=True, return_inverse=True, dim=0)
    return unique_pairs[:, 0], unique_pairs[:, 1], timestep_indices


class MiniMaxH3AnyFlow2SetTimestepsStep(MiniMaxH3SetTimestepsStep):

    @torch.no_grad()
    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        device = components._execution_device

        components.scheduler.set_timesteps(block_state.num_inference_steps, device=device)
        components.audio_scheduler.set_timesteps(block_state.num_inference_steps, device=device)
        video_nodes = components.scheduler.timesteps
        audio_nodes = components.audio_scheduler.timesteps

        block_state.timesteps = video_nodes[:-1]
        block_state.audio_timesteps = audio_nodes[:-1]
        video_r_timesteps = video_nodes[1:]
        audio_r_timesteps = audio_nodes[1:]
        block_state.row_timestep_plan = [
            tuple(
                tensor.to(device)
                for tensor in _build_row_timestep_pairs(
                    block_state.video_indices,
                    block_state.audio_indices,
                    block_state.num_condition_video_rows,
                    block_state.num_condition_audio_rows,
                    block_state.text_indices.numel(),
                    float(video_timestep),
                    float(video_r_timestep),
                    float(audio_timestep),
                    float(audio_r_timestep),
                    max(float(video_timestep), components.keyframe_noise_aug),
                    1.0,
                )
            )
            for video_timestep, video_r_timestep, audio_timestep, audio_r_timestep in zip(
                block_state.timesteps, video_r_timesteps, block_state.audio_timesteps, audio_r_timesteps
            )
        ]

        self.set_block_state(state, block_state)
        return components, state


class MiniMaxH3AnyFlow2LoopDenoiser(MiniMaxH3LoopDenoiser):

    def __call__(self, components, block_state, i, t):
        transformer = getattr(components, self.transformer_name)
        unique_timesteps, unique_r_timesteps, timestep_indices = block_state.current_row_timestep_plan
        layout_kwargs = {
            name: value
            for name, value in block_state.denoiser_input_fields.items()
            if name in inspect.signature(transformer.forward).parameters
        }
        block_state.noise_pred, block_state.audio_noise_pred = transformer(
            hidden_states=block_state.latents[None],
            audio_hidden_states=block_state.audio_latents[None],
            encoder_hidden_states=block_state.prompt_embeds,
            timestep=unique_timesteps,
            r_timestep=unique_r_timesteps,
            timestep_indices=timestep_indices,
            attention_kwargs=block_state.attention_kwargs,
            return_dict=False,
            **layout_kwargs,
        )
        if block_state.noise_pred.ndim == 4:
            block_state.noise_pred = block_state.noise_pred[:, 0]
        if block_state.audio_noise_pred.ndim == 4:
            block_state.audio_noise_pred = block_state.audio_noise_pred[:, 0]
        return components, block_state


class MiniMaxH3AnyFlow2LoopSchedulerStep(MiniMaxH3LoopSchedulerStep):

    def __call__(self, components, block_state, i, t):
        num_condition_video_rows = block_state.num_condition_video_rows
        num_condition_audio_rows = block_state.num_condition_audio_rows

        video_step = (block_state.current_video_r_timestep - block_state.current_video_timestep).to(device=block_state.latents.device, dtype=torch.float32)
        audio_step = (block_state.current_audio_r_timestep - block_state.current_audio_timestep).to(device=block_state.audio_latents.device, dtype=torch.float32)

        block_state.latents[num_condition_video_rows:] = (
            block_state.latents[num_condition_video_rows:].float()
            + video_step * block_state.noise_pred[0, num_condition_video_rows:].float()
        ).to(block_state.latents.dtype)
        block_state.audio_latents[num_condition_audio_rows:] = (
            block_state.audio_latents[num_condition_audio_rows:].float()
            + audio_step * block_state.audio_noise_pred[0, num_condition_audio_rows:].float()
        ).to(block_state.audio_latents.dtype)
        return components, block_state


class MiniMaxH3AnyFlow2AfterDenoiseStep(MiniMaxH3AfterDenoiseStep):

    def __call__(self, components, state):
        return MiniMaxH3AfterDenoiseStep.__call__.__wrapped__(self, components, state)


class MiniMaxH3AnyFlow2DenoiseStep(MiniMaxH3DenoiseLoopWrapper):
    block_classes = [MiniMaxH3AnyFlow2LoopDenoiser, MiniMaxH3AnyFlow2LoopSchedulerStep]
    block_names = ['denoiser', 'update']

    @property
    def loop_inputs(self):
        return super().loop_inputs + [
            InputParam(name='grad_timestep', type_hint=int, default=None, description='Optional Euler step to isolate for training rollout.'),
        ]

    def _set_current_step(self, components, block_state, video_timestep, video_r_timestep, audio_timestep, audio_r_timestep):
        device = components._execution_device
        block_state.current_video_timestep = video_timestep
        block_state.current_video_r_timestep = video_r_timestep
        block_state.current_audio_timestep = audio_timestep
        block_state.current_audio_r_timestep = audio_r_timestep
        block_state.current_row_timestep_plan = tuple(
            tensor.to(device)
            for tensor in _build_row_timestep_pairs(
                block_state.video_indices,
                block_state.audio_indices,
                block_state.num_condition_video_rows,
                block_state.num_condition_audio_rows,
                block_state.text_indices.numel(),
                float(video_timestep),
                float(video_r_timestep),
                float(audio_timestep),
                float(audio_r_timestep),
                max(float(video_timestep), components.keyframe_noise_aug),
                1.0,
            )
        )

    def _run_step(self, components, block_state, i, video_timestep, video_r_timestep, audio_timestep, audio_r_timestep):
        if video_timestep == video_r_timestep and audio_timestep == audio_r_timestep:
            return components, block_state
        self._set_current_step(components, block_state, video_timestep, video_r_timestep, audio_timestep, audio_r_timestep)
        return self.loop_step(components, block_state, i=i, t=video_timestep)

    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        video_nodes = torch.cat([block_state.timesteps, block_state.timesteps.new_tensor([1.0])])
        audio_nodes = torch.cat([block_state.audio_timesteps, block_state.audio_timesteps.new_tensor([1.0])])

        grad_timestep = block_state.grad_timestep
        if grad_timestep is None:
            pairs = [(i, i + 1) for i in range(block_state.timesteps.shape[0])]
        else:
            if grad_timestep < 0 or grad_timestep >= video_nodes.shape[0] - 1:
                raise ValueError(f'`grad_timestep` must be in [0, {video_nodes.shape[0] - 2}], got {grad_timestep}.')
            pairs = [(i, i + 1) for i in range(grad_timestep + 1)]

        with self.progress_bar(total=len(pairs)) as progress_bar:
            for i, (start, end) in enumerate(pairs):
                no_grad_step = grad_timestep is not None and i < grad_timestep
                with torch.no_grad() if no_grad_step else nullcontext():
                    components, block_state = self._run_step(
                        components,
                        block_state,
                        i,
                        video_nodes[start],
                        video_nodes[end],
                        audio_nodes[start],
                        audio_nodes[end],
                    )
                progress_bar.update()
        self.set_block_state(state, block_state)
        return components, state


class MiniMaxH3AnyFlow2CoreDenoiseStep(MiniMaxH3CoreDenoiseStep):
    block_classes = [
        MiniMaxH3NoKeyframeAnchorsStep,
        MiniMaxH3PrepareLayoutStep,
        MiniMaxH3PrepareLatentsStep,
        MiniMaxH3AnyFlow2SetTimestepsStep,
        MiniMaxH3AnyFlow2DenoiseStep,
        MiniMaxH3AnyFlow2AfterDenoiseStep,
    ]
    block_names = ['no_keyframe_anchors', 'prepare_layout', 'prepare_latents', 'set_timesteps', 'denoise', 'after_denoise']


class MiniMaxH3AnyFlow2FL2VACoreDenoiseStep(MiniMaxH3FL2VACoreDenoiseStep):
    block_classes = [
        MiniMaxH3PrepareLayoutStep,
        MiniMaxH3PrepareConditionLatentsStep,
        MiniMaxH3PrepareLatentsStep,
        MiniMaxH3FL2VAPrepareLatentsStep,
        MiniMaxH3AnyFlow2SetTimestepsStep,
        MiniMaxH3AnyFlow2DenoiseStep,
        MiniMaxH3AnyFlow2AfterDenoiseStep,
    ]
    block_names = [
        'prepare_layout',
        'prepare_condition_latents',
        'prepare_latents',
        'prepare_latents_fl2va',
        'set_timesteps',
        'denoise',
        'after_denoise',
    ]


class MiniMaxH3AnyFlow2AutoDenoiseStep(MiniMaxH3AutoDenoiseStep):
    block_classes = [MiniMaxH3Ref2VACoreDenoiseStep, MiniMaxH3AnyFlow2FL2VACoreDenoiseStep, MiniMaxH3AnyFlow2CoreDenoiseStep]
    block_names = ['ref2va', 'fl2va', 't2va']


class MiniMaxH3AnyFlow2Blocks(MiniMaxH3Blocks):
    block_classes = [
        MiniMaxH3AutoBeforeEncodeStep,
        MiniMaxH3AutoTextEncoderStep,
        MiniMaxH3AutoVaeEncoderStep,
        MiniMaxH3AnyFlow2AutoDenoiseStep,
        MiniMaxH3DecodeStep,
    ]
    block_names = ['before_encode', 'text_encoder', 'vae_encoder', 'denoise', 'decode']


class MiniMaxH3AnyFlow2TransformerSignatureAdapter(nn.Module):

    def __init__(self, transformer):
        super(MiniMaxH3AnyFlow2TransformerSignatureAdapter, self).__init__()
        self.transformer = transformer

    @property
    def config(self):
        return self.transformer.config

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
        attention_kwargs=None,
        return_dict=True,
    ):
        return self.transformer(
            hidden_states=hidden_states,
            audio_hidden_states=audio_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            r_timestep=r_timestep,
            timestep_indices=timestep_indices,
            token_tags=token_tags,
            position_ids=position_ids,
            video_indices=video_indices,
            audio_indices=audio_indices,
            text_indices=text_indices,
            attention_kwargs=attention_kwargs,
            return_dict=return_dict,
        )


@PIPELINE_REGISTRY.register()
class MiniMaxH3AnyFlow2T2VAPipeline:

    def __init__(self, model_name, text_encoder, tokenizer, processor, transformer, vae, audio_vae, scheduler, audio_scheduler):
        self.pipeline = MiniMaxH3ModularPipeline(blocks=MiniMaxH3AnyFlow2Blocks(), pretrained_model_name_or_path=model_name, workflow='t2va')
        self.pipeline.update_components(
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            processor=processor,
            scheduler=scheduler,
            audio_scheduler=audio_scheduler,
            transformer=MiniMaxH3AnyFlow2TransformerSignatureAdapter(transformer),
            vae=vae,
            audio_vae=audio_vae,
        )

    def _build_state(self, state=None, **kwargs):
        if state is None:
            state = PipelineState()
        else:
            state = deepcopy(state)

        passed_kwargs = kwargs.copy()
        for expected_input_param in self.pipeline._blocks.inputs:
            name = expected_input_param.name
            default = expected_input_param.default
            kwargs_type = expected_input_param.kwargs_type
            if name in passed_kwargs:
                state.set(name, passed_kwargs.pop(name), kwargs_type)
            elif kwargs_type is not None and kwargs_type in passed_kwargs:
                kwargs_dict = passed_kwargs.pop(kwargs_type)
                for key, value in kwargs_dict.items():
                    state.set(key, value, kwargs_type)
            elif name is not None and name not in state.values:
                state.set(name, default, kwargs_type)

        if len(passed_kwargs) > 0:
            warnings.warn(f"Unexpected input '{passed_kwargs.keys()}' provided. This input will be ignored.")
        return state

    def _run_training_block(self, block, state):
        if isinstance(block, MiniMaxH3AnyFlow2DenoiseStep):
            return block(self.pipeline, state)

        if hasattr(block, 'select_block') and getattr(block, 'block_trigger_inputs', None) is not None:
            trigger_kwargs = {name: state.get(name) for name in block.block_trigger_inputs if name is not None}
            block_name = block.select_block(**trigger_kwargs)
            if block_name is None:
                block_name = block.default_block_name
            if block_name is None:
                return self.pipeline, state
            return self._run_training_block(block.sub_blocks[block_name], state)

        if getattr(block, 'sub_blocks', None):
            for sub_block in block.sub_blocks.values():
                self.pipeline, state = self._run_training_block(sub_block, state)
            return self.pipeline, state

        return block(self.pipeline, state)

    def _has_precomputed_text_condition(self, state):
        return (
            'prompt_embeds' in state.values
            and 'text_token_tags' in state.values
            and state.get('prompt_embeds') is not None
            and state.get('text_token_tags') is not None
        )

    def training_rollout(self, state=None, grad_timestep=None, output='latents', **kwargs):
        state = self._build_state(state=state, grad_timestep=grad_timestep, **kwargs)
        for block_name, block in self.pipeline._blocks.sub_blocks.items():
            if block_name == 'decode' or block_name.startswith('decode.'):
                break
            if block_name == 'text_encoder' and self._has_precomputed_text_condition(state):
                continue
            if block_name == 'denoise' or block_name.startswith('denoise.'):
                self.pipeline, state = self._run_training_block(block, state)
            else:
                self.pipeline, state = block(self.pipeline, state)

        if output is None:
            return state
        if isinstance(output, str):
            return state.get(output)
        if isinstance(output, (list, tuple)):
            return state.get(output)
        raise ValueError(f"Output '{output}' is not a valid output type")

    def __call__(self, *args, **kwargs):
        return self.pipeline(*args, **kwargs)
