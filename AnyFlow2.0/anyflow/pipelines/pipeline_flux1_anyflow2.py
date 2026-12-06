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
"""FLUX.1 AnyFlow2 text encoding, integration and image decoding."""

import torch
from diffusers import DiffusionPipeline
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.flux.pipeline_output import FluxPipelineOutput
from diffusers.utils.torch_utils import randn_tensor

from anyflow.utils.registry import PIPELINE_REGISTRY


@PIPELINE_REGISTRY.register()
class Flux1AnyFlow2Pipeline(DiffusionPipeline):
    _optional_components = ['vae', 'tokenizer', 'tokenizer_2', 'text_encoder', 'text_encoder_2']

    def __init__(self, transformer, scheduler, vae=None, tokenizer=None, tokenizer_2=None, text_encoder=None, text_encoder_2=None):
        super().__init__()
        self.register_modules(transformer=transformer,
                              scheduler=scheduler,
                              vae=vae,
                              tokenizer=tokenizer,
                              tokenizer_2=tokenizer_2,
                              text_encoder=text_encoder,
                              text_encoder_2=text_encoder_2)
        self.image_processor = VaeImageProcessor(vae_scale_factor=8)

    @torch.no_grad()
    def encode_text_embedding(self, prompts, device, max_sequence_length=512):
        clip_ids = self.tokenizer(prompts, padding='max_length', max_length=self.tokenizer.model_max_length, truncation=True,
                                  return_tensors='pt').input_ids.to(device)
        t5_ids = self.tokenizer_2(prompts, padding='max_length', max_length=max_sequence_length, truncation=True, return_tensors='pt').input_ids.to(device)
        return dict(text=self.text_encoder_2(t5_ids, output_hidden_states=False)[0].detach(),
                    pooled=self.text_encoder(clip_ids, output_hidden_states=False).pooler_output.detach())

    @torch.no_grad()
    def __call__(self,
                 prompt=None,
                 height=1024,
                 width=1024,
                 num_inference_steps=4,
                 generator=None,
                 prompt_embeds=None,
                 latents=None,
                 output_type='pil',
                 return_dict=True):
        if height % 16 or width % 16:
            raise ValueError('Image dimensions must be divisible by 16.')
        device = next(self.transformer.parameters()).device
        if prompt_embeds is None:
            prompt_embeds = self.encode_text_embedding([prompt] if isinstance(prompt, str) else prompt, device)
        batch = len(prompt_embeds['text'])
        if latents is None:
            latents = self.prepare_latents(batch, height, width, device, generator)
        else:
            latents = latents.to(device=device, dtype=torch.float32)
        times = self.scheduler.apply_shift(self.scheduler.get_raw_timesteps(num_inference_steps, device=device))
        dtype = next(self.transformer.parameters()).dtype
        for time, end in zip(times[:-1], times[1:]):
            velocity = self.transformer(hidden_states=latents.to(dtype),
                                        timestep=time.expand(batch),
                                        r_timestep=end.expand(batch),
                                        encoder_hidden_states=prompt_embeds,
                                        return_dict=False)[0]
            latents = latents + (end - time) * velocity.float()
        images = latents if output_type == 'latent' else self.decode_latents(latents, output_type)
        return FluxPipelineOutput(images=images) if return_dict else (images,)

    def prepare_latents(self, batch, height, width, device, generator):
        channels = self.transformer.config.in_channels // 4
        return randn_tensor((batch, channels, height // 8, width // 8), generator=generator, device=torch.device('cpu'), dtype=torch.float32).to(device)

    def decode_latents(self, latents, output_type):
        with torch.autocast(latents.device.type, enabled=False):
            decoded = self.vae.decode(latents.to(self.vae.dtype) / self.vae.config.scaling_factor + self.vae.config.shift_factor, return_dict=False)[0]
        return self.image_processor.postprocess(decoded, output_type=output_type)
