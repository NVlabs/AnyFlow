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
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from anyflow.models import build_model, set_model_attention_backend
from anyflow.pipelines import build_pipeline
from anyflow.schedulers.scheduling_h3_flowmap_euler_discrete import H3FlowMapDiscreteScheduler
from anyflow.utils.dist_util import all_ranks_path_exists, fsdp2_wrap, reduce_loss
from anyflow.utils.ema_util import ShardEMA
from anyflow.utils.logger_util import get_logger
from anyflow.utils.lora_util import filter_learnable_module, load_pretrained_transformer_state
from anyflow.utils.registry import TRAINER_REGISTRY


@TRAINER_REGISTRY.register()
class MinMaxH3Trainer(nn.Module, ConfigMixin):

    config_name = 'minmax_h3_trainer.json'

    @register_to_config
    def __init__(self, transformer_cfg=None, text_encoder_cfg=None, vae_cfg=None,
        scheduler_cfg=None, audio_scheduler_cfg=None, audio_cfg=None, dtype=torch.float, device='cpu', cpu_offload=False,
    ):
        super(MinMaxH3Trainer, self).__init__()

        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
        from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

        if transformer_cfg is not None:
            self.transformer = self.build_transformer(transformer_cfg, cpu_offload=cpu_offload)

        if text_encoder_cfg is not None:
            self.tokenizer = AutoTokenizer.from_pretrained(transformer_cfg['model_name'], subfolder='tokenizer')
            self.processor = AutoProcessor.from_pretrained(transformer_cfg['model_name'], subfolder='processor')
            self.text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(transformer_cfg['model_name'], subfolder='text_encoder', torch_dtype=dtype)
            self.text_encoder.requires_grad_(False)
            self.text_encoder.eval()
            self.text_encoder.model = fsdp2_wrap(self.text_encoder.model, transformer_block_clsname='Qwen3VLTextDecoderLayer', sync_module_state=False)
            self.text_encoder_layer = text_encoder_cfg.get('text_encoder_layer', 50)
            with open(text_encoder_cfg['negative_prompt'], 'r', encoding='utf-8') as f:
                self.negative_prompt = json.load(f)['negative_prompt']
            self.drop_text_ratio = text_encoder_cfg['drop_text_ratio']

        if vae_cfg is not None:
            self.vae = AutoencoderKLMiniMaxH3.from_pretrained(transformer_cfg['model_name'], subfolder='vae', torch_dtype=dtype)
            self.vae.requires_grad_(False)
            self.vae.eval()
            self.vae = self.vae.to(device=device)

        assert audio_cfg is not None, 'single video packing not implemented yet'
        self.audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(transformer_cfg['model_name'], subfolder='audio_vae', torch_dtype=dtype)
        self.audio_vae.requires_grad_(False)
        self.audio_vae.eval()
        self.audio_vae = self.audio_vae.to(device=device)

        self.audio_channels = audio_cfg.get('channels', 2)
        self.audio_latents_per_second = audio_cfg.get('latents_per_second', 40)

        if scheduler_cfg is not None:
            self.scheduler = H3FlowMapDiscreteScheduler.from_pretrained(transformer_cfg['model_name'], subfolder='scheduler', **scheduler_cfg)

        if audio_scheduler_cfg is not None:
            self.audio_scheduler = H3FlowMapDiscreteScheduler.from_pretrained(transformer_cfg['model_name'], subfolder='audio_scheduler', **audio_scheduler_cfg)

    def build_transformer(self, transformer_cfg, freeze_weight=False, cpu_offload=False):
        transformer = build_model(transformer_cfg['model_type']).from_pretrained(transformer_cfg['model_name'], subfolder='transformer')
        set_model_attention_backend(transformer, transformer_cfg.get('attn_backend'))
        self.patch_size = tuple(transformer.config.patch_size)
        self.audio_in_channels = transformer.config.audio_in_channels

        if 'lora_config' in transformer_cfg:
            lora_config = LoraConfig(
                r=transformer_cfg['lora_config']['lora_rank'],
                lora_alpha=transformer_cfg['lora_config']['lora_alpha'],
                target_modules=filter_learnable_module(transformer, transformer_cfg['lora_config']['target_module_name']),
                lora_dropout=transformer_cfg['lora_config'].get('lora_dropout', 0.0),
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

        return fsdp2_wrap(transformer, sharding_strategy='full', transformer_block_clsname='MiniMaxH3TransformerBlock', cpu_offload=cpu_offload)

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

    @torch.no_grad()
    def encode_latents(self, videos):
        videos = videos.to(device=self.config.device, dtype=torch.float32)
        videos = ((videos + 1.0) * 0.5).clamp(0.0, 1.0)
        videos = videos.permute(0, 2, 1, 3, 4).contiguous()

        pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=videos.device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225), device=videos.device).view(1, -1, 1, 1, 1)
        videos = (videos - pixel_mean) / pixel_std

        posterior = self.vae.encode(videos, return_dict=False)[0]
        latents = posterior.mode().float()

        latents_mean = torch.tensor(self.vae.config.latents_mean, device=latents.device, dtype=latents.dtype).view(1, -1, 1, 1, 1)
        latents_std = torch.tensor(self.vae.config.latents_std, device=latents.device, dtype=latents.dtype).view(1, -1, 1, 1, 1)
        return (latents - latents_mean) / latents_std

    @torch.no_grad()
    def encode_audio_latents(self, audio_values, num_audio_latents):
        if audio_values.shape[0] != 1:
            raise ValueError('MiniMax H3 audio training currently requires local batch size 1; 'f'got local batch size {audio_values.shape[0]}.')

        waveform = audio_values[0].to(device=self.config.device, dtype=torch.float32)
        posterior = self.audio_vae.encode(waveform[:, None, :], return_dict=False)[0]
        audio_latents = posterior.mode().float()

        latents_mean = torch.tensor(self.audio_vae.config.latents_mean, device=audio_latents.device, dtype=audio_latents.dtype).view(1, -1, 1)
        latents_std = torch.tensor(self.audio_vae.config.latents_std, device=audio_latents.device, dtype=audio_latents.dtype).view(1, -1, 1)
        audio_latents = (audio_latents - latents_mean) / latents_std

        if audio_latents.shape[-1] < num_audio_latents:
            audio_latents = torch.nn.functional.pad(audio_latents, (0, num_audio_latents - audio_latents.shape[-1]))
        return audio_latents[:, :, :num_audio_latents]

    @torch.no_grad()
    def encode_text_embedding(self, prompts):
        from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds

        assert len(prompts) == 1
        prompt = prompts[0]
        token_ids = self.tokenizer(prompt, add_special_tokens=False)['input_ids']
        prompt_embeds = get_qwen3vl_prompt_embeds(self.text_encoder, self.processor, token_ids, {}, text_encoder_layer=self.text_encoder_layer, device=self.config.device, dtype=self.text_encoder.dtype)
        text_token_tags = torch.full((len(token_ids),), 1, dtype=torch.long, device=self.config.device)
        return prompt_embeds, text_token_tags

    def build_layout(self, text_token_tags, latents, num_frames):
        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames

        _, _, _, latent_height, latent_width = latents.shape
        num_latent_frames = latents.shape[2]
        num_audio_latents = audio_latent_num_frames(num_frames, fps=self.config.audio_cfg.get('fps', 24), latents_per_second=self.audio_latents_per_second)
        position_ids, token_tags, video_indices, audio_indices, text_indices, num_condition_video_rows, num_condition_audio_rows = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            text_token_tags.detach().cpu(), num_latent_frames, latent_height, latent_width, num_audio_latents, self.patch_size, self.audio_channels, 2, 0)
        return {'position_ids': position_ids.to(self.config.device), 'token_tags': token_tags.to(self.config.device), 'video_indices': video_indices.to(self.config.device),
                'audio_indices': audio_indices.to(self.config.device), 'text_indices': text_indices.to(self.config.device), 'num_condition_video_rows': num_condition_video_rows,
                'num_condition_audio_rows': num_condition_audio_rows, 'num_audio_latents': num_audio_latents}

    def row_timestep_plan(self, layout, video_timestep, audio_timestep):
        sequence_length = layout['position_ids'].shape[0]
        row_timesteps = torch.full((sequence_length,), video_timestep, dtype=torch.float32, device=self.config.device)
        row_timesteps[layout['audio_indices']] = audio_timestep
        return torch.unique(row_timesteps, sorted=True, return_inverse=True)

    def predict_noise(self, noisy_video_rows, noisy_audio_rows, prompt_embeds, text_token_tags, latents, num_frames, video_timestep, audio_timestep):
        layout = self.build_layout(text_token_tags, latents, num_frames)
        unique_timesteps, timestep_indices = self.row_timestep_plan(layout, video_timestep, audio_timestep)
        return self.transformer(
            hidden_states=noisy_video_rows[None].to(dtype=self.config.dtype), audio_hidden_states=noisy_audio_rows[None].to(dtype=self.config.dtype),
            encoder_hidden_states=prompt_embeds, timestep=self.scheduler.convert_h3_timesteps(unique_timesteps), timestep_indices=timestep_indices,
            token_tags=layout['token_tags'], position_ids=layout['position_ids'], video_indices=layout['video_indices'], audio_indices=layout['audio_indices'],
            text_indices=layout['text_indices'], return_dict=False,
        )

    def diffusion_loss(self, latents, audio_latents, prompt_embeds, text_token_tags, num_frames,
        video_guidance, audio_guidance):
        from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

        if latents.shape[0] != 1:
            raise ValueError(
                'MiniMax H3 training currently requires local batch size 1 because each sample has its own packed '
                f'text/video/audio sequence; got local batch size {latents.shape[0]}.'
            )

        layout = self.build_layout(text_token_tags, latents, num_frames)
        video_rows = patchify_video_latents(latents.float(), self.patch_size).to(self.config.device)
        video_noise = torch.randn_like(video_rows)

        if audio_latents is None:
            audio_rows = torch.zeros(layout['num_audio_latents'] * self.audio_channels, self.audio_in_channels, device=self.config.device, dtype=torch.float32)
        else:
            audio_rows = audio_latents.to(device=self.config.device, dtype=torch.float32).permute(0, 2, 1).reshape(-1, self.audio_in_channels)
        audio_noise = torch.randn_like(audio_rows)

        t = torch.rand((), device=self.config.device, dtype=torch.float32)
        video_timesteps = self.scheduler.apply_shift(t)
        audio_timesteps = self.audio_scheduler.apply_shift(t)

        noisy_video_rows = self.scheduler.scale_noise(video_rows, video_timesteps, video_noise)
        noisy_audio_rows = self.audio_scheduler.scale_noise(audio_rows, audio_timesteps, audio_noise)
        target_video = video_rows - video_noise
        target_audio = audio_rows - audio_noise

        noise_pred, audio_noise_pred = self.predict_noise(noisy_video_rows, noisy_audio_rows, prompt_embeds, text_token_tags, latents, num_frames, video_timesteps, audio_timesteps)

        if self.config.text_encoder_cfg.get('fuse_video_guidance_scale') or self.config.text_encoder_cfg.get('fuse_audio_guidance_scale'):
            with torch.no_grad():
                noise_pred_uncond, audio_noise_pred_uncond = self.predict_noise(
                    noisy_video_rows, noisy_audio_rows, self.negative_embedding, self.negative_text_token_tags, latents, num_frames,
                    video_timesteps, audio_timesteps,
                )
            target_video = video_guidance.float() * target_video.float() + (1 - video_guidance.float()) * noise_pred_uncond[0].float()
            target_audio = audio_guidance.float() * target_audio.float() + (1 - audio_guidance.float()) * audio_noise_pred_uncond[0].float()

        video_loss = torch.mean(((noise_pred[0].float() - target_video.float()) / video_guidance.float()) ** 2)
        video_loss = video_loss * self.scheduler.get_time_weight(t).to(video_loss.device)
        audio_loss = torch.mean(((audio_noise_pred[0].float() - target_audio.float()) / audio_guidance.float()) ** 2)
        audio_loss = audio_loss * self.audio_scheduler.get_time_weight(t).to(audio_loss.device)
        return video_loss, audio_loss

    def pixel_loss(self, latents, audio_latents, prompt_embeds, text_token_tags, num_frames):
        self.transformer.train()

        video_guidance = torch.tensor(self.config.text_encoder_cfg.get('fuse_video_guidance_scale', 1.0), device=latents.device, dtype=latents.dtype)
        audio_guidance = torch.tensor(self.config.text_encoder_cfg.get('fuse_audio_guidance_scale', 1.0), device=latents.device, dtype=latents.dtype)
        if self.drop_text_ratio > 0 and torch.rand((), device=latents.device) < self.drop_text_ratio:
            prompt_embeds = self.negative_embedding
            text_token_tags = self.negative_text_token_tags
            video_guidance = torch.ones_like(video_guidance)
            audio_guidance = torch.ones_like(audio_guidance)

        video_loss, audio_loss = self.diffusion_loss(latents, audio_latents, prompt_embeds, text_token_tags, num_frames, video_guidance, audio_guidance)
        loss_dict = {'video_loss': float(reduce_loss(video_loss)), 'audio_loss': float(reduce_loss(audio_loss))}
        (video_loss + audio_loss).backward()
        return loss_dict

    def train_step(self, batch, iters=-1, train_generator=True):
        latents = self.encode_latents(batch['pixel_values'])
        num_frames = batch['pixel_values'].shape[1]

        layout = self.build_layout(torch.ones(1, dtype=torch.long, device=self.config.device), latents, num_frames)
        audio_latents = self.encode_audio_latents(batch['audio_values'], layout['num_audio_latents'])

        prompt_embeds, text_token_tags = self.encode_text_embedding(batch['prompts'])
        if not hasattr(self, 'negative_embedding'):
            self.negative_embedding, self.negative_text_token_tags = self.encode_text_embedding([self.negative_prompt])
        return self.pixel_loss(latents, audio_latents, prompt_embeds, text_token_tags, num_frames)

    @torch.no_grad()
    def sample(self, val_dataloader, cfg, global_step=0):
        if hasattr(self, 'ema'):
            self._sample(val_dataloader, cfg, global_step, use_ema=True)
        self._sample(val_dataloader, cfg, global_step, use_ema=False)

    def _sample(self, val_dataloader, cfg, global_step=0, use_ema=True):
        from anyflow.utils.vis_util import encode_video

        if hasattr(self, 'ema') and use_ema:
            self.ema.store(self.transformer)
            self.ema.copy_to(self.transformer)

        self.transformer.eval()

        val_pipeline = build_pipeline(cfg['val']['val_pipeline'])(
            model_name=cfg['models']['transformer_cfg']['model_name'],
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            processor=self.processor,
            transformer=self.transformer,
            vae=self.vae,
            audio_vae=self.audio_vae,
            scheduler=copy.deepcopy(self.scheduler),
            audio_scheduler=copy.deepcopy(self.audio_scheduler),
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
                    save_dir = os.path.join(save_root_dir, f'sample_step_{num_inference_steps}', f'seed_{seed}')
                    save_path = f'{save_dir}/{sample_name}.mp4'
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)

                    if all_ranks_path_exists(save_path):
                        continue

                    input_params = {
                        'prompt': prompt,
                        'height': cfg['val']['sample_cfg']['height'],
                        'width': cfg['val']['sample_cfg']['width'],
                        'num_frames': cfg['val']['sample_cfg']['num_frames'],
                        'num_inference_steps': num_inference_steps,
                        'generator': torch.Generator(device='cpu').manual_seed(seed),
                        'output_type': cfg['val']['sample_cfg']['output_type'],
                        'output': ['videos', 'audio', 'sampling_rate'],
                    }
                    result = val_pipeline(**input_params)
                    encode_video(result['videos'][0], fps=cfg['val']['sample_cfg']['fps'], output_path=save_path, audio=result['audio'][0], audio_sample_rate=result['sampling_rate'])

        if hasattr(self, 'ema') and use_ema:
            self.ema.restore(self.transformer)

    @torch.no_grad()
    def validate(self, val_dataloader, cfg, num_inference_steps, save_root_dir):
        from anyflow.utils.vis_util import encode_video

        sample_cfg = cfg['val']['sample_cfg']
        if hasattr(self, 'ema'):
            self.ema.store(self.transformer)
            self.ema.copy_to(self.transformer)

        self.transformer.eval()
        val_pipeline = build_pipeline(cfg['val']['val_pipeline'])(
            model_name=cfg['models']['transformer_cfg']['model_name'],
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            processor=self.processor,
            transformer=self.transformer,
            vae=self.vae,
            audio_vae=self.audio_vae,
            scheduler=copy.deepcopy(self.scheduler),
            audio_scheduler=copy.deepcopy(self.audio_scheduler),
        )
        for item in tqdm(val_dataloader):
            save_path = os.path.join(save_root_dir, 'samples', f"{item['name'][0]}.mp4")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            if all_ranks_path_exists(save_path):
                continue

            input_params = {
                'prompt': item['prompt'][0],
                'height': sample_cfg['height'],
                'width': sample_cfg['width'],
                'num_frames': sample_cfg['num_frames'],
                'num_inference_steps': num_inference_steps,
                'generator': torch.Generator(device='cpu').manual_seed(int(item['seed'][0])),
                'output_type': sample_cfg['output_type'],
                'output': ['videos', 'audio', 'sampling_rate'],
            }
            result = val_pipeline(**input_params)
            encode_video(result['videos'][0], fps=sample_cfg['fps'], output_path=save_path, audio=result['audio'][0], audio_sample_rate=result['sampling_rate'])

        if hasattr(self, 'ema'):
            self.ema.restore(self.transformer)
