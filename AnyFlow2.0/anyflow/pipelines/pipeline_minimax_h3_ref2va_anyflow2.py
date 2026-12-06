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

import torch
from diffusers import MiniMaxH3Scheduler
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareConditionLatentsStep,
    MiniMaxH3PrepareLatentsStep,
    MiniMaxH3Ref2VAPrepareLatentsStep,
    MiniMaxH3Ref2VAPrepareLayoutStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (
    MiniMaxH3AutoBeforeEncodeStep,
    MiniMaxH3AutoTextEncoderStep,
    MiniMaxH3AutoVaeEncoderStep,
    MiniMaxH3DecodeStep,
    MiniMaxH3Ref2VACoreDenoiseStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline

from anyflow.pipelines.pipeline_minimax_h3_anyflow2 import (
    MiniMaxH3AnyFlow2AfterDenoiseStep,
    MiniMaxH3AnyFlow2AutoDenoiseStep,
    MiniMaxH3AnyFlow2Blocks,
    MiniMaxH3AnyFlow2CoreDenoiseStep,
    MiniMaxH3AnyFlow2DenoiseStep,
    MiniMaxH3AnyFlow2FL2VACoreDenoiseStep,
    MiniMaxH3AnyFlow2LoopDenoiser,
    MiniMaxH3AnyFlow2LoopSchedulerStep,
    MiniMaxH3AnyFlow2SetTimestepsStep,
    MiniMaxH3AnyFlow2T2VAPipeline,
    MiniMaxH3AnyFlow2TransformerSignatureAdapter,
)
from anyflow.schedulers.scheduling_h3_flowmap_euler_discrete import H3FlowMapDiscreteScheduler
from anyflow.utils.registry import PIPELINE_REGISTRY


class MiniMaxH3AnyFlow2Ref2VAScheduler(H3FlowMapDiscreteScheduler):
    # Native reference augmentation uses H3 time: 1 is clean.
    scale_noise = MiniMaxH3Scheduler.scale_noise


class Ref2VAConditionPipeline(MiniMaxH3ModularPipeline):

    @property
    def _execution_device(self):
        return self.condition_device


class MiniMaxH3AnyFlow2Ref2VALoopDenoiser(MiniMaxH3AnyFlow2LoopDenoiser):

    def __init__(self):
        super().__init__(transformer_name='transformer_ref')


class MiniMaxH3AnyFlow2Ref2VADenoiseStep(MiniMaxH3AnyFlow2DenoiseStep):
    block_classes = [MiniMaxH3AnyFlow2Ref2VALoopDenoiser, MiniMaxH3AnyFlow2LoopSchedulerStep]


class MiniMaxH3AnyFlow2Ref2VACoreDenoiseStep(MiniMaxH3Ref2VACoreDenoiseStep):
    block_classes = [
        MiniMaxH3Ref2VAPrepareLayoutStep,
        MiniMaxH3PrepareConditionLatentsStep,
        MiniMaxH3PrepareLatentsStep,
        MiniMaxH3Ref2VAPrepareLatentsStep,
        MiniMaxH3AnyFlow2SetTimestepsStep,
        MiniMaxH3AnyFlow2Ref2VADenoiseStep,
        MiniMaxH3AnyFlow2AfterDenoiseStep,
    ]


class MiniMaxH3AnyFlow2Ref2VAAutoDenoiseStep(MiniMaxH3AnyFlow2AutoDenoiseStep):
    block_classes = [MiniMaxH3AnyFlow2Ref2VACoreDenoiseStep, MiniMaxH3AnyFlow2FL2VACoreDenoiseStep, MiniMaxH3AnyFlow2CoreDenoiseStep]


class MiniMaxH3AnyFlow2Ref2VABlocks(MiniMaxH3AnyFlow2Blocks):
    block_classes = [
        MiniMaxH3AutoBeforeEncodeStep,
        MiniMaxH3AutoTextEncoderStep,
        MiniMaxH3AutoVaeEncoderStep,
        MiniMaxH3AnyFlow2Ref2VAAutoDenoiseStep,
        MiniMaxH3DecodeStep,
    ]


@PIPELINE_REGISTRY.register()
class MiniMaxH3AnyFlow2Ref2VAPipeline(MiniMaxH3AnyFlow2T2VAPipeline):

    def __init__(self, model_name, text_encoder, tokenizer, processor, transformer, vae, audio_vae, scheduler, audio_scheduler, device=None, components_manager=None):
        self.pipeline = Ref2VAConditionPipeline(blocks=MiniMaxH3AnyFlow2Ref2VABlocks(), pretrained_model_name_or_path=model_name, workflow='ref2va', components_manager=components_manager)
        self.pipeline.register_to_config(reference_image_short_edge=768)
        scheduler = MiniMaxH3AnyFlow2Ref2VAScheduler.from_config(scheduler.config)
        components = dict(text_encoder=text_encoder, tokenizer=tokenizer, processor=processor, transformer_ref=MiniMaxH3AnyFlow2TransformerSignatureAdapter(transformer), vae=vae, audio_vae=audio_vae, scheduler=scheduler, audio_scheduler=audio_scheduler)
        self.pipeline.update_components(**{name: value for name, value in components.items() if value is not None})
        self.pipeline.condition_device = torch.device(device) if device is not None else next(transformer.parameters()).device

    def __call__(self, *args, **kwargs):
        self.pipeline.processor.video_processor.cap_pixels_per_frame = False
        return self.pipeline(*args, **kwargs)
