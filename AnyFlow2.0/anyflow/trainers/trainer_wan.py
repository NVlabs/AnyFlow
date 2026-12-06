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

import copy
import json
import os

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models import AutoencoderKLWan
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from einops import rearrange, repeat
from peft import LoraConfig, get_peft_model
from PIL import Image
from torchvision.transforms import Resize, ToTensor
from tqdm import tqdm
from transformers import AutoTokenizer, UMT5EncoderModel

from anyflow.models import build_model, set_model_attention_backend
from anyflow.pipelines import build_pipeline
from anyflow.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
from anyflow.utils.dist_util import all_ranks_path_exists, check_video, fsdp2_wrap, reduce_loss
from anyflow.utils.ema_util import ShardEMA
from anyflow.utils.logger_util import get_logger
from anyflow.utils.lora_util import filter_learnable_module, load_pretrained_transformer_state
from anyflow.utils.registry import TRAINER_REGISTRY
from anyflow.utils.vis_util import draw_rectangle, encode_video


@TRAINER_REGISTRY.register()
class WanTrainer(nn.Module, ConfigMixin):

    config_name = 'wan_trainer.json'

    @register_to_config
    def __init__(
        self,
        transformer_cfg=None,
        text_encoder_cfg=None,
        vae_cfg=None,
        scheduler_cfg=None,
        dtype=torch.float,
        device='cpu',
        cpu_offload=False,
    ):
        super(WanTrainer, self).__init__()

        if transformer_cfg is not None:
            self.transformer = self.build_transformer(transformer_cfg, cpu_offload=cpu_offload)

        if text_encoder_cfg is not None:
            self.tokenizer = AutoTokenizer.from_pretrained(transformer_cfg['model_name'], subfolder='tokenizer', use_fast=False)
            self.text_encoder = UMT5EncoderModel.from_pretrained(transformer_cfg['model_name'], subfolder='text_encoder')
            self.text_encoder.requires_grad_(False)
            self.text_encoder.eval()
            self.text_encoder = fsdp2_wrap(self.text_encoder, transformer_block_clsname='UMT5Block', sync_module_state=False)

            with open(text_encoder_cfg['negative_prompt'], 'r', encoding='utf-8') as f:
                self.negative_prompt = json.load(f)['negative_prompt']
            self.drop_text_ratio = text_encoder_cfg['drop_text_ratio']

        if vae_cfg is not None:
            self.vae = AutoencoderKLWan.from_pretrained(transformer_cfg['model_name'], subfolder='vae', torch_dtype=dtype)
            self.vae.requires_grad_(False)
            self.vae.eval()
            self.vae = self.vae.to(device=device)

        if scheduler_cfg is not None:
            self.scheduler = FlowMapDiscreteScheduler.from_pretrained(transformer_cfg['model_name'], subfolder='scheduler', **scheduler_cfg)

    def build_transformer(self, transformer_cfg, freeze_weight=False, cpu_offload=False):
        transformer = build_model(transformer_cfg['model_type']).from_pretrained(transformer_cfg['model_name'], subfolder='transformer')
        set_model_attention_backend(transformer, transformer_cfg.get('attn_backend'))

        if 'lora_config' in transformer_cfg:
            lora_config = LoraConfig(
                r=transformer_cfg['lora_config']['lora_rank'],
                lora_alpha=transformer_cfg['lora_config']['lora_alpha'],
                target_modules=filter_learnable_module(transformer, transformer_cfg['lora_config']['target_module_name']),
                lora_dropout=0.0,
                bias='none',
            )
            transformer = get_peft_model(transformer, lora_config, adapter_name='real')

        if transformer_cfg.get('pretrained_path'):
            load_pretrained_transformer_state(transformer, transformer_cfg)

        if freeze_weight:
            transformer.requires_grad_(False)
            transformer.eval()
        elif 'param_names_to_optimize' in transformer_cfg:
            self.set_params_to_optimize(transformer, transformer_cfg['param_names_to_optimize'], transformer_cfg.get('param_names_to_exclude', []))

        if transformer_cfg.get('enable_gradient_checkpoint', False):
            transformer.enable_gradient_checkpointing()

        return fsdp2_wrap(transformer, transformer_block_clsname='WanTransformerBlock', cpu_offload=cpu_offload)

    def set_params_to_optimize(self, model, param_names_to_optimize, param_names_to_exclude):

        def is_keyword_in_param_name(name, keyword_list):
            for keyword in keyword_list:
                if keyword in name:
                    return True
            return False

        params_to_optimize = []
        params_to_fix = []

        for name, param in model.named_parameters():
            if is_keyword_in_param_name(name, param_names_to_optimize) and not is_keyword_in_param_name(name, param_names_to_exclude):
                param.requires_grad = True
                params_to_optimize.append(param)
                get_logger().info(f'optimizer params: {name}')
            else:
                param.requires_grad = False
                params_to_fix.append(param)
                get_logger().info(f'fix params: {name}')

        get_logger().info(f'#Trained Parameters: {sum([p.numel() for p in params_to_optimize]) / 1e6} M')
        get_logger().info(f'#Fixed Parameters: {sum([p.numel() for p in params_to_fix]) / 1e6} M')

    def set_ema_model(self, decay, warmup_step=0, decay_type='fixed', cpu_offload=False):
        if decay is not None:
            self.ema = ShardEMA(self.transformer, decay=decay, warmup_step=warmup_step, decay_type=decay_type, cpu_offload=cpu_offload)
            get_logger().info(f'enable EMA training with decay_type {decay_type}, decay {decay}, warmup_step: {warmup_step}')

    def _normalize_latents(self, latents, latents_mean, latents_std):
        latents_mean = latents_mean.view(1, -1, 1, 1, 1).to(device=latents.device)
        latents_std = latents_std.view(1, -1, 1, 1, 1).to(device=latents.device)
        latents = (latents.float() - latents_mean) * latents_std
        return latents

    @torch.no_grad()
    def encode_latents(self, videos, sample=True):
        videos = rearrange(videos, 'b t c h w -> b c t h w')
        moments = self.vae._encode(videos)

        latents_mean = torch.tensor(self.vae.config.latents_mean)
        latents_std = 1.0 / torch.tensor(self.vae.config.latents_std)

        mu, logvar = torch.chunk(moments, 2, dim=1)
        mu = self._normalize_latents(mu, latents_mean, latents_std)

        if sample:
            logvar = self._normalize_latents(logvar, latents_mean, latents_std)

            latents = torch.cat([mu, logvar], dim=1)
            posterior = DiagonalGaussianDistribution(latents)
            latents = posterior.sample(generator=None)
            del posterior
        else:
            latents = mu
        return latents

    @torch.no_grad()
    def encode_text_embedding(self, prompts, device):
        max_sequence_length = 512

        # prepare condition embedding
        text_inputs = self.tokenizer(
            prompts,
            padding='max_length',
            max_length=max_sequence_length,  # Wan 2.1: max sequence length 512
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors='pt')

        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        prompt_embeds = self.text_encoder(text_input_ids.to(device), mask.to(device)).last_hidden_state
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack([torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in prompt_embeds], dim=0)

        return prompt_embeds

    @torch.no_grad()
    def extract_latents(self, batch):
        latents = self.encode_latents(batch['pixel_values'].to(dtype=self.config.dtype), sample=False)

        return_dict = {'latents': latents.contiguous().clone()}
        return return_dict

    def diffusion_loss(self, latents, prompt_embeds):
        latents = latents.float()
        batch_size, num_channels, num_frames, _, _ = latents.shape
        guidance = torch.full((batch_size, 1, 1, 1, 1), self.config.text_encoder_cfg.get('fuse_guidance_scale', 1.0), device=latents.device, dtype=latents.dtype)
        if self.drop_text_ratio > 0:
            mask = torch.rand(batch_size, device=latents.device) < self.drop_text_ratio
            prompt_embeds = prompt_embeds.clone()
            prompt_embeds[mask] = self.negative_embedding
            guidance[mask] = 1.0

        # Sample noise that we'll add to the latents
        noise = torch.randn_like(latents)

        # Sample a random timestep for each image
        t = torch.rand(batch_size, dtype=torch.float32, device=latents.device)
        t = repeat(t, 'b -> b f', b=batch_size, f=num_frames).contiguous()
        timesteps = (self.scheduler.apply_shift(t) * self.scheduler.config.num_train_timesteps).to(device=latents.device)

        # Add noise to the latents according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_latents = self.scheduler.scale_noise(latents, timesteps[:, None, :], noise)

        # Predict the noise residual
        noise_pred = self.transformer(noisy_latents.to(dtype=self.config.dtype), timestep=timesteps, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
        target = noise - latents

        # guidance distillation
        if self.config.text_encoder_cfg.get('fuse_guidance_scale'):
            with torch.no_grad():
                noise_pred_uncond = self.transformer(noisy_latents.to(dtype=self.config.dtype), timestep=timesteps, encoder_hidden_states=self.negative_embedding, skip_layers=self.config.text_encoder_cfg.get('uncond_skip_layers', None), return_dict=False)[0]
            target = guidance.float() * target.float() + (1 - guidance.float()) * noise_pred_uncond.float()

        loss = ((noise_pred.float() - target.float()) / guidance.float()) ** 2
        weight = self.scheduler.get_time_weight(t).to(latents.device)
        loss = torch.mean(loss.reshape(batch_size, -1), dim=-1)
        loss = (loss.unsqueeze(-1) * weight).mean()
        return loss

    def pixel_loss(self, latents, prompt_embeds):
        self.transformer.train()

        diffusion_loss = self.diffusion_loss(latents, prompt_embeds)
        loss_dict = {'diffusion_loss': float(reduce_loss(diffusion_loss))}
        diffusion_loss.backward()

        return loss_dict

    def train_step(self, batch, iters=-1, train_generator=True):
        # Convert video to latent space
        if 'latents' in batch:
            latents = batch['latents'].to(device=self.config.device, dtype=torch.float32)
        else:
            latents = self.encode_latents(batch['pixel_values'].to(device=self.config.device, dtype=self.config.dtype), sample=False)

        prompt_embeds = self.encode_text_embedding(batch['prompts'], device=self.config.device)
        if not hasattr(self, 'negative_embedding'):
            self.negative_embedding = self.encode_text_embedding(self.negative_prompt, device=self.config.device)

        return self.pixel_loss(latents, prompt_embeds)

    def sample(self, val_dataloader, cfg, global_step=0):
        if hasattr(self, 'ema'):
            self._sample(val_dataloader, cfg, global_step, use_ema=True)
        self._sample(val_dataloader, cfg, global_step, use_ema=False)

    def _sample(self, val_dataloader, cfg, global_step=0, use_ema=True):

        if hasattr(self, 'ema') and use_ema:
            self.ema.store(self.transformer)
            self.ema.copy_to(self.transformer)

        self.transformer.eval()

        val_pipeline = build_pipeline(cfg['val']['val_pipeline'])(
            vae=self.vae,
            tokenizer=self.tokenizer,
            text_encoder=self.text_encoder,
            transformer=self.transformer,
            scheduler=copy.deepcopy(self.scheduler),
        )

        if use_ema:
            save_root_dir = os.path.join(cfg['path']['visualization'], 'sample', f'iter_{global_step}_ema')
        else:
            save_root_dir = os.path.join(cfg['path']['visualization'], 'sample', f'iter_{global_step}')

        for item in val_dataloader:
            for num_inference_steps in cfg['val']['sample_cfg']['num_inference_steps']:
                for seed in cfg['val']['sample_cfg']['seed']:
                    prompt = item['prompt'][0]
                    sample_name = item['name'][0]

                    if 'image' in item:
                        task_type = 'i2v'
                        context_sequence = item['image']
                        context_length = 1
                    elif 'video' in item:
                        task_type = 'v2v'
                        context_sequence = item['video']
                        context_length = item['video'].shape[1]
                    else:
                        task_type = 't2v'
                        context_sequence = None
                        context_length = 0

                    save_dir = os.path.join(save_root_dir, f'task_{task_type}', f'sample_step_{num_inference_steps}', f'seed_{seed}')
                    save_path = f'{save_dir}/{sample_name}.mp4'
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)

                    if all_ranks_path_exists(save_path):
                        continue

                    input_params = {
                        'prompt': prompt,
                        'context_sequence': context_sequence,
                        'negative_prompt': self.negative_prompt,
                        'guidance_scale': cfg['val']['sample_cfg']['guidance_scale'],
                        'height': cfg['val']['sample_cfg']['height'],
                        'width': cfg['val']['sample_cfg']['width'],
                        'num_frames': cfg['val']['sample_cfg']['num_frames'],
                        'num_inference_steps': num_inference_steps,
                        'generator': torch.Generator(device='cpu').manual_seed(seed),
                    }
                    if cfg['val']['sample_cfg'].get('uncond_skip_layers') is not None:
                        input_params['uncond_skip_layers'] = cfg['val']['sample_cfg']['uncond_skip_layers']

                    video = val_pipeline(**input_params).frames[0]
                    video = draw_rectangle(video, context_length=context_length)

                    encode_video(video, output_path=save_path, fps=cfg['val']['sample_cfg']['fps'])

        if hasattr(self, 'ema') and use_ema:
            self.ema.restore(self.transformer)

    @torch.no_grad()
    def validate(self, val_dataloader, cfg, num_inference_steps, save_root_dir):

        if hasattr(self, 'ema'):
            self.ema.store(self.transformer)
            self.ema.copy_to(self.transformer)

        self.transformer.eval()

        val_pipeline = build_pipeline(cfg['val']['val_pipeline'])(
            vae=self.vae,
            tokenizer=self.tokenizer,
            text_encoder=self.text_encoder,
            transformer=self.transformer,
            scheduler=copy.deepcopy(self.scheduler),
        )

        for item in tqdm(val_dataloader):

            save_path = os.path.join(save_root_dir, 'samples', f"{item['video_path'][0]}")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

            if all_ranks_path_exists(save_path):
                continue

            prompt = item['aug_prompt_en'][0]
            manual_seed = int(item['seed'])

            input_params = {
                'prompt': prompt,
                'negative_prompt': self.negative_prompt,
                'guidance_scale': cfg['val']['sample_cfg']['guidance_scale'],
                'height': cfg['val']['sample_cfg']['height'],
                'width': cfg['val']['sample_cfg']['width'],
                'num_frames': cfg['val']['sample_cfg']['num_frames'],
                'num_inference_steps': num_inference_steps,
                'generator': torch.Generator(device='cpu').manual_seed(manual_seed)
            }
            if cfg['val']['sample_cfg'].get('uncond_skip_layers') is not None:
                input_params['uncond_skip_layers'] = cfg['val']['sample_cfg']['uncond_skip_layers']

            if 'image_name' in item:
                input_params['context_sequence'] = ToTensor()(
                    Resize([cfg['val']['sample_cfg']['height'], cfg['val']['sample_cfg']['width']])(
                        Image.open(item['image_name'][0]).convert('RGB')
                    )
                ).unsqueeze(0).unsqueeze(0)
            
            video = val_pipeline(**input_params).frames[0]
            encode_video(video, output_path=save_path, fps=cfg['val']['sample_cfg']['fps'])

            # remove the video if it does not correctly export
            if not check_video(save_path):
                os.remove(save_path)

        if hasattr(self, 'ema'):
            self.ema.restore(self.transformer)
