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

"""AnyFlow2 examples: python demo.py task=wan_t2v save_dir=results/demo.

Tasks: flux1_t2i, flux3_t2i, wan_t2v, h3_t2va, h3_ref2va.
Download the base models and corresponding LoRAs under experiments/pretrained_models/.
Each example runs on one CUDA device and needs enough memory for all its components.
Each example reads a fixed asset prompt and uses seed 1.
Edit the selected asset and paths directly in the function you want to run.
"""

import json
import os

import torch
from diffusers import AutoencoderKLFlux2, AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference
from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, Qwen3_5ForConditionalGeneration, Qwen3VLForConditionalGeneration

from anyflow.models import set_model_attention_backend
from anyflow.models.transformer_flux1_anyflow2_model import Flux1AnyFlow2Transformer2DModel
from anyflow.models.transformer_flux3_anyflow2_model import Flux3AnyFlow2Transformer2DModel
from anyflow.models.transformer_minimax_h3_anyflow2_model import MiniMaxH3AnyFlow2Transformer3DModel
from anyflow.models.transformer_wan_anyflow2_model import WanAnyFlow2Transformer3DModel
from anyflow.pipelines.pipeline_flux1_anyflow2 import Flux1AnyFlow2Pipeline
from anyflow.pipelines.pipeline_flux3_anyflow2 import Flux3AnyFlow2Pipeline
from anyflow.pipelines.pipeline_minimax_h3_anyflow2 import MiniMaxH3AnyFlow2T2VAPipeline
from anyflow.pipelines.pipeline_minimax_h3_ref2va_anyflow2 import MiniMaxH3AnyFlow2Ref2VAPipeline
from anyflow.pipelines.pipeline_wan_anyflow2 import WanAnyFlow2Pipeline
from anyflow.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
from anyflow.schedulers.scheduling_h3_flowmap_euler_discrete import H3FlowMapDiscreteScheduler
from anyflow.utils.lora_util import filter_learnable_module
from anyflow.utils.vis_util import encode_video


def load_lora(transformer, path, target_modules, exclude_modules=None):
    set_model_attention_backend(transformer, 'native')
    transformer = get_peft_model(
        transformer,
        LoraConfig(r=256, lora_alpha=256, target_modules=filter_learnable_module(transformer, target_modules), exclude_modules=exclude_modules, lora_dropout=0.0, bias='none'),
        adapter_name='real', autocast_adapter_dtype=False,
    )
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)['ema']
    missing, unexpected = transformer.load_state_dict(state, strict=False)
    if unexpected or any('lora_' in key for key in missing):
        raise ValueError(f'LoRA weights do not match the transformer: missing={missing}, unexpected={unexpected}')
    return transformer.requires_grad_(False).eval().to('cuda')


@torch.inference_mode()
def inference_flux1_t2i(save_dir):
    model_path = 'experiments/pretrained_models/FLUX.1-dev'
    lora_path = 'experiments/pretrained_models/AnyFlow2-LoRA-Collections/FLUX.1-Dev/AnyFlow2-FLUX.1-Dev-4step.pt'
    with open('assets/validation/flux/eval_caption_t2i.json', encoding='utf-8') as handle:
        prompt = json.load(handle)[2]['prompt']

    transformer = Flux1AnyFlow2Transformer2DModel.from_pretrained(model_path, subfolder='transformer', torch_dtype=torch.bfloat16)
    transformer.setup_continuous_basis_model(num_horizon_basis=128, shift=3.2)
    transformer.guidance_embedding = 3.5
    transformer = load_lora(transformer, lora_path, ['ff', 'proj_mlp', 'proj_out', 'time_text_embed.timestep_embedder', 'norm_out.linear'])
    pipeline = Flux1AnyFlow2Pipeline.from_pretrained(model_path, transformer=transformer, scheduler=FlowMapDiscreteScheduler(shift=3.2), torch_dtype=torch.bfloat16).to('cuda')

    image = pipeline(prompt=prompt, height=1024, width=1024, num_inference_steps=4, generator=torch.Generator('cpu').manual_seed(1)).images[0]
    image.save(os.path.join(save_dir, 'flux1_t2i.png'))


@torch.inference_mode()
def inference_flux3_t2i(save_dir):
    model_path = 'experiments/pretrained_models/flux-3-image-klein-base'
    upsampler_path = 'experiments/pretrained_models/flux-3-image-klein-pup'
    lora_path = 'experiments/pretrained_models/AnyFlow2-LoRA-Collections/FLUX.3-Klevin-Base/AnyFlow2-FLUX.3-Klevin-Base-4step.pt'
    with open('assets/validation/flux/eval_caption_t2i.json', encoding='utf-8') as handle:
        prompt = json.load(handle)[2]['prompt']

    transformer = Flux3AnyFlow2Transformer2DModel.from_pretrained(model_path, subfolder='transformer', torch_dtype=torch.bfloat16)
    transformer.setup_continuous_basis_model(num_horizon_basis=128, shift=6.93)
    transformer = load_lora(transformer, lora_path, 'all-linear', exclude_modules=r'.*(image_cond|txt|timestep_embedder|context_embedder).*')
    pipeline = Flux3AnyFlow2Pipeline(
        transformer=transformer,
        scheduler=FlowMapDiscreteScheduler(shift=6.93),
        vae=AutoencoderKLFlux2.from_pretrained(model_path, subfolder='vae', torch_dtype=torch.bfloat16),
        tokenizer=AutoProcessor.from_pretrained(model_path, subfolder='text_encoder'),
        text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(model_path, subfolder='text_encoder', torch_dtype=torch.bfloat16),
        prompt_upsampler_processor=AutoProcessor.from_pretrained(upsampler_path),
        prompt_upsampler=Qwen3_5ForConditionalGeneration.from_pretrained(upsampler_path, torch_dtype=torch.bfloat16),
    ).to('cuda')

    image = pipeline(prompt=prompt, height=1024, width=1024, num_inference_steps=4, generator=torch.Generator('cpu').manual_seed(1)).images[0]
    image.save(os.path.join(save_dir, 'flux3_t2i.png'))


@torch.inference_mode()
def inference_wan_t2v(save_dir):
    model_path = 'experiments/pretrained_models/Wan2.1-T2V-14B-Diffusers'
    lora_path = 'experiments/pretrained_models/AnyFlow2-LoRA-Collections/Wan2.1-T2V-14B/AnyFlow2-Wan2.1-T2V-14B-4step.pt'
    with open('assets/validation/wan/eval_caption_t2v.json', encoding='utf-8') as handle:
        prompt = json.load(handle)[8]['prompt']

    transformer = WanAnyFlow2Transformer3DModel.from_pretrained(model_path, subfolder='transformer', torch_dtype=torch.bfloat16)
    transformer.setup_continuous_basis_model(num_horizon_basis=128, shift=10.0)
    transformer = load_lora(transformer, lora_path, ['attn1', 'attn2', 'ffn', 'proj_out'])
    pipeline = WanAnyFlow2Pipeline.from_pretrained(
        model_path, transformer=transformer,
        scheduler=FlowMapDiscreteScheduler(shift=10.0, final_step_size_scale=0.3, shift_terminal=None),
        torch_dtype=torch.bfloat16,
    ).to('cuda')

    video = pipeline(prompt=prompt, height=480, width=832, num_frames=81, num_inference_steps=4, guidance_scale=1.0, generator=torch.Generator('cpu').manual_seed(1)).frames[0]
    encode_video(video, fps=16, output_path=os.path.join(save_dir, 'wan_t2v.mp4'))

@torch.inference_mode()
def inference_h3_t2va(save_dir):
    model_path = 'experiments/pretrained_models/MiniMax-H3'
    lora_path = 'experiments/pretrained_models/AnyFlow2-LoRA-Collections/H3-T2VA-33B/AnyFlow2-H3-T2VA-33B-4step.pt'
    with open('assets/validation/h3/minimax_h3_t2va_prompts.json', encoding='utf-8') as handle:
        prompt = json.load(handle)[8]['prompt']

    transformer = MiniMaxH3AnyFlow2Transformer3DModel.from_pretrained(model_path, subfolder='transformer', torch_dtype=torch.bfloat16)
    transformer.setup_continuous_basis_model(num_horizon_basis=128, video_shift=12.0, audio_shift=3.0)
    transformer = load_lora(transformer, lora_path, ['attn', 'ff', 'proj_out'])
    pipeline = MiniMaxH3AnyFlow2T2VAPipeline(
        model_name=model_path, transformer=transformer,
        tokenizer=AutoTokenizer.from_pretrained(model_path, subfolder='tokenizer'),
        processor=AutoProcessor.from_pretrained(model_path, subfolder='processor'),
        text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(model_path, subfolder='text_encoder', torch_dtype=torch.bfloat16).to('cuda'),
        vae=AutoencoderKLMiniMaxH3.from_pretrained(model_path, subfolder='vae', torch_dtype=torch.bfloat16).to('cuda'),
        audio_vae=AutoencoderKLMiniMaxH3Audio.from_pretrained(model_path, subfolder='audio_vae', torch_dtype=torch.bfloat16).to('cuda'),
        scheduler=H3FlowMapDiscreteScheduler(shift=12.0, final_step_size_scale=0.5),
        audio_scheduler=H3FlowMapDiscreteScheduler(shift=3.0, final_step_size_scale=0.5),
    )

    result = pipeline(prompt=prompt, height=768, width=1344, num_frames=124, num_inference_steps=4, generator=torch.Generator('cpu').manual_seed(1), output_type='pil', output=['videos', 'audio', 'sampling_rate'])
    encode_video(result['videos'][0], fps=24, output_path=os.path.join(save_dir, 'h3_t2va.mp4'), audio=result['audio'][0], audio_sample_rate=result['sampling_rate'])


@torch.inference_mode()
def inference_h3_ref2va(save_dir):
    model_path = 'experiments/pretrained_models/MiniMax-H3'
    lora_path = 'experiments/pretrained_models/AnyFlow2-LoRA-Collections/H3-Ref2VA-33B/AnyFlow2-H3-Ref2VA-33B-4step.pt'
    with open('assets/validation/h3/minimax_h3_ref2va_prompts.json', encoding='utf-8') as handle:
        example = json.load(handle)['ovb_mr2v_content_presentation__008']
    prompt = example['caption']
    asset_dir = os.path.join('assets/validation/h3', example['asset'])
    with open(os.path.join(asset_dir, 'metadata.json'), encoding='utf-8') as handle:
        metadata = json.load(handle)
    references = [MiniMaxH3ImageReference(image=Image.open(os.path.join(asset_dir, reference['path'])).convert('RGB')) for reference in metadata['references']]

    transformer = MiniMaxH3AnyFlow2Transformer3DModel.from_pretrained(model_path, subfolder='transformer_ref', torch_dtype=torch.bfloat16)
    transformer.setup_continuous_basis_model(num_horizon_basis=128, video_shift=12.0, audio_shift=3.0)
    transformer = load_lora(transformer, lora_path, ['attn', 'ff', 'proj_out'])
    pipeline = MiniMaxH3AnyFlow2Ref2VAPipeline(
        model_name=model_path, transformer=transformer,
        tokenizer=AutoTokenizer.from_pretrained(model_path, subfolder='tokenizer'),
        processor=AutoProcessor.from_pretrained(model_path, subfolder='processor'),
        text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(model_path, subfolder='text_encoder', torch_dtype=torch.bfloat16).to('cuda'),
        vae=AutoencoderKLMiniMaxH3.from_pretrained(model_path, subfolder='vae', torch_dtype=torch.bfloat16).to('cuda'),
        audio_vae=AutoencoderKLMiniMaxH3Audio.from_pretrained(model_path, subfolder='audio_vae', torch_dtype=torch.bfloat16).to('cuda'),
        scheduler=H3FlowMapDiscreteScheduler(shift=12.0, final_step_size_scale=0.6),
        audio_scheduler=H3FlowMapDiscreteScheduler(shift=3.0, final_step_size_scale=0.6),
    )

    result = pipeline(prompt=prompt, references=references, height=768, width=1344, num_frames=124, num_inference_steps=4, generator=torch.Generator('cpu').manual_seed(1), output_type='pil', output=['videos', 'audio', 'sampling_rate'])
    encode_video(result['videos'][0], fps=24, output_path=os.path.join(save_dir, 'h3_ref2va.mp4'), audio=result['audio'][0], audio_sample_rate=result['sampling_rate'])


if __name__ == '__main__':
    # Read optional key=value arguments, e.g. python demo.py task=h3_t2va save_dir=results/demo.
    # With no arguments: task=wan_t2v, save_dir=results/demo.
    # To hardcode them instead, use cfg = {'task': 'h3_t2va', 'save_dir': 'results/demo'}.
    cfg = OmegaConf.from_cli()
    tasks = {
        'flux1_t2i': inference_flux1_t2i,
        'flux3_t2i': inference_flux3_t2i,
        'wan_t2v': inference_wan_t2v,
        'h3_t2va': inference_h3_t2va,
        'h3_ref2va': inference_h3_ref2va,
    }
    task = cfg.get('task', 'wan_t2v')
    save_dir = cfg.get('save_dir', 'results/demo')
    if task not in tasks:
        raise ValueError(f'Unknown task {task!r}; choose from {list(tasks)}')
    os.makedirs(save_dir, exist_ok=True)
    tasks[task](save_dir)
