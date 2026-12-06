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

from diffusers import ModularPipeline
from torch import nn

from anyflow.utils.registry import PIPELINE_REGISTRY


class MiniMaxH3TransformerSignatureAdapter(nn.Module):

    def __init__(self, transformer):
        super(MiniMaxH3TransformerSignatureAdapter, self).__init__()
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
        attention_kwargs=None,
        return_dict=True,
    ):
        return self.transformer(
            hidden_states=hidden_states,
            audio_hidden_states=audio_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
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
class MiniMaxH3T2VAPipeline:

    def __init__(self, model_name, text_encoder, tokenizer, processor, transformer, vae, audio_vae, scheduler, audio_scheduler):
        self.pipeline = ModularPipeline.from_pretrained(model_name, workflow='t2va')
        self.pipeline.update_components(
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            processor=processor,
            scheduler=scheduler,
            audio_scheduler=audio_scheduler,
            transformer=MiniMaxH3TransformerSignatureAdapter(transformer),
            vae=vae,
            audio_vae=audio_vae,
        )

    def __call__(self, *args, **kwargs):
        return self.pipeline(*args, **kwargs)
