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
"""Diffusers FLUX.3 text encoding and VAE decoding for AnyFlow2 sampling."""

import torch
from diffusers import DiffusionPipeline
from diffusers.modular_pipelines.flux3.decoders import Flux3DecodeStep
from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
from diffusers.modular_pipelines.flux3.image_processor import Flux3ImageProcessor
from diffusers.modular_pipelines.flux3.prompt_upsampler import upsample_prompt
from diffusers.utils.torch_utils import randn_tensor

from anyflow.pipelines.pipeline_flux1_anyflow2 import Flux1AnyFlow2Pipeline
from anyflow.utils.registry import PIPELINE_REGISTRY


@PIPELINE_REGISTRY.register()
class Flux3AnyFlow2Pipeline(Flux1AnyFlow2Pipeline):
    _optional_components = ['vae', 'tokenizer', 'text_encoder', 'prompt_upsampler', 'prompt_upsampler_processor']

    def __init__(self, transformer, scheduler, vae=None, tokenizer=None, text_encoder=None, prompt_upsampler=None, prompt_upsampler_processor=None):
        DiffusionPipeline.__init__(self)
        self.register_modules(transformer=transformer, scheduler=scheduler, vae=vae, tokenizer=tokenizer, text_encoder=text_encoder, prompt_upsampler=prompt_upsampler, prompt_upsampler_processor=prompt_upsampler_processor)
        self._expanded_prompts = {}
        self.image_processor = Flux3ImageProcessor()

    @torch.no_grad()
    def encode_text_embedding(self, prompts, device, max_sequence_length=4096):
        if self.prompt_upsampler is not None:
            for prompt in prompts:
                if prompt not in self._expanded_prompts:
                    self._expanded_prompts[prompt] = upsample_prompt(self.prompt_upsampler, self.prompt_upsampler_processor, request=prompt)
            prompts = [self._expanded_prompts[prompt] for prompt in prompts]
        text = [Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(self.text_encoder, self.tokenizer, prompt,
                                                             device=device, max_sequence_length=max_sequence_length)[0].detach()
                for prompt in prompts]
        return dict(text=text)

    def prepare_latents(self, batch, height, width, device, generator):
        h, w = height // 16, width // 16
        noise = randn_tensor((batch, self.transformer.config.in_channels, h, w), generator=generator, device=torch.device('cpu'), dtype=torch.float32).to(device)
        return noise

    def decode_latents(self, latents, output_type):
        with torch.autocast(latents.device.type, enabled=False):
            mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(latents)
            std = (self.vae.bn.running_var + self.vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1).to(latents)
            latents = Flux3DecodeStep._unpatchify_latents(latents.float() * std + mean)
            decoded = self.vae.decode(latents.to(self.vae.dtype), return_dict=False)[0]
        return self.image_processor.postprocess(decoded, output_type=output_type)
