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
"""FLUX.3 AnyFlow2 trajectory regression and q-to-t distribution matching."""

import copy
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2
from diffusers.modular_pipelines.flux3.encoders import Flux3TextEncoderStep
from diffusers.configuration_utils import ConfigMixin, register_to_config
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Qwen3_5ForConditionalGeneration

from anyflow.models import build_model, set_model_attention_backend
from anyflow.pipelines import build_pipeline
from anyflow.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
from anyflow.utils.dist_util import all_ranks_image_exists, fsdp2_wrap, reduce_loss
from anyflow.utils.ema_util import ShardEMA
from anyflow.utils.lora_util import filter_learnable_module, is_lora_checkpoint_path, load_pretrained_transformer_state
from anyflow.utils.random_util import AnyFlow2SeedMixin
from anyflow.utils.registry import TRAINER_REGISTRY
from anyflow.utils.vis_util import encode_image


@TRAINER_REGISTRY.register()
class Flux3AnyFlow2Trainer(AnyFlow2SeedMixin, torch.nn.Module, ConfigMixin):
    config_name = 'flux3_anyflow2_trainer.json'

    @register_to_config
    def __init__(
        self,
        distill_cfg,
        transformer_cfg=None,
        teacher_cfg=None,
        discriminator_cfg=None,
        text_encoder_cfg=None,
        vae_cfg=None,
        scheduler_cfg=None,
        dtype=torch.float32,
        device='cpu',
        cpu_offload=False,
    ):
        super().__init__()

        self.scheduler = FlowMapDiscreteScheduler(**(scheduler_cfg or {}))
        self._data_free_rollout_states = {'generator': {}, 'fake': {}}
        self._resume_rollout_step_indices = {'generator': {}, 'fake': {}}

        if transformer_cfg is not None:
            self.transformer = self.build_transformer(transformer_cfg, cpu_offload=cpu_offload)

        if teacher_cfg is not None:
            self.teacher = self.build_transformer(teacher_cfg, freeze_weight=True, cpu_offload=cpu_offload)
        else:
            self.teacher = None

        if discriminator_cfg is not None:
            self.discriminator = self.build_transformer(discriminator_cfg, cpu_offload=cpu_offload)
        else:
            self.discriminator = None

        if text_encoder_cfg is not None:
            self.tokenizer = AutoProcessor.from_pretrained(transformer_cfg['model_name'], subfolder='text_encoder')
            self.text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(transformer_cfg['model_name'], subfolder='text_encoder', torch_dtype=dtype)
            self.text_encoder.to(device)
            self.text_encoder.requires_grad_(False)
            self.text_encoder.eval()

            self.prompt_upsampler_processor = AutoProcessor.from_pretrained(text_encoder_cfg['prompt_upsampler']['model_name'])
            self.prompt_upsampler = Qwen3_5ForConditionalGeneration.from_pretrained(text_encoder_cfg['prompt_upsampler']['model_name'], torch_dtype=dtype)
            self.prompt_upsampler.to(device)
            self.prompt_upsampler.requires_grad_(False)
            self.prompt_upsampler.eval()

        self.vae = None
        if vae_cfg is not None and vae_cfg.get('load', True):
            self.vae = AutoencoderKLFlux2.from_pretrained(transformer_cfg['model_name'], subfolder='vae', torch_dtype=dtype)
            self.vae = self.vae.to(device=device)
            self.vae.requires_grad_(False)
            self.vae.eval()

    def build_transformer(self, transformer_cfg, freeze_weight=False, cpu_offload=False):
        transformer = build_model(transformer_cfg['model_type']).from_pretrained(transformer_cfg['model_name'], subfolder='transformer', torch_dtype=self.config.dtype)
        set_model_attention_backend(transformer, transformer_cfg.get('attn_backend'))

        if not freeze_weight and 'continuous_basis_cfg' in transformer_cfg:
            transformer.setup_continuous_basis_model(**transformer_cfg['continuous_basis_cfg'])

        if transformer_cfg.get('pretrained_path') and not is_lora_checkpoint_path(transformer_cfg['pretrained_path'], transformer_cfg.get('pretrained_type')):
            load_pretrained_transformer_state(transformer, transformer_cfg)

        if 'lora_config' in transformer_cfg:
            lora_config = LoraConfig(
                r=transformer_cfg['lora_config']['lora_rank'],
                lora_alpha=transformer_cfg['lora_config']['lora_alpha'],
                target_modules=filter_learnable_module(transformer, transformer_cfg['lora_config']['target_module_name']),
                exclude_modules=transformer_cfg['lora_config'].get('exclude_modules'),
                lora_dropout=0.0,
                bias='none',
            )
            transformer = get_peft_model(transformer, lora_config, adapter_name='real')
            if not freeze_weight:
                self._initialize_lora(transformer)

        if transformer_cfg.get('pretrained_path') and is_lora_checkpoint_path(transformer_cfg['pretrained_path'], transformer_cfg.get('pretrained_type')):
            load_pretrained_transformer_state(transformer, transformer_cfg)

        if freeze_weight:
            transformer.requires_grad_(False)
            transformer.eval()
        else:
            for name, parameter in transformer.named_parameters():
                parameter.requires_grad_(
                    any(key in name for key in transformer_cfg['param_names_to_optimize'])
                    and not any(key in name for key in transformer_cfg.get('param_names_to_exclude', [])))

        if transformer_cfg.get('enable_gradient_checkpoint', False):
            transformer.enable_gradient_checkpointing()

        transformer = fsdp2_wrap(transformer, sharding_strategy='full', transformer_block_clsname=('Flux3ModeTransformerBlock', 'Flux3SingleTransformerBlock'), cpu_offload=cpu_offload)
        return transformer

    def set_ema_model(self, decay, warmup_step=0, decay_type='fixed', cpu_offload=False):
        self.ema = ShardEMA(self.transformer, decay, warmup_step, decay_type, cpu_offload)

    @torch.no_grad()
    def encode_text_embedding(self, prompts):
        max_sequence_length = (self.config.text_encoder_cfg or {}).get('max_sequence_length', 4096)
        prompt_embeds = [
            Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds(
                self.text_encoder,
                self.tokenizer,
                prompt,
                device=self.config.device,
                max_sequence_length=max_sequence_length,
            )[0].detach() for prompt in prompts
        ]
        return {'text': prompt_embeds}

    @torch.no_grad()
    def construct_data_free_state(self, prompts, train_generator=True, height=None, width=None):
        role = 'generator' if train_generator else 'fake'
        choices = self.config.distill_cfg['rollout_step_choices']
        with self._random_stream('rollout_choice'):
            choice = torch.randint(len(choices), (), device=self.config.device)
        if dist.is_initialized():
            dist.broadcast(choice, src=0)
        steps = int(choices[choice.item()])
        carry = self._data_free_rollout_states[role].get(steps)
        if carry is not None and carry['step_idx'] < steps:
            return carry
        if height is not None and width is not None:
            height, width = torch.as_tensor(height).reshape(-1), torch.as_tensor(width).reshape(-1)
            if height.numel() not in (1, len(prompts)) or width.numel() not in (1, len(prompts)):
                raise ValueError('Image sizes must be scalar or match the prompt batch size.')
            if not (height == height[0]).all() or not (width == width[0]).all():
                raise ValueError('All samples in a batch must have the same image height and width.')
            height, width = int(height[0]), int(width[0])
            if height <= 0 or width <= 0 or height % 16 or width % 16:
                raise ValueError('FLUX.3 image height and width must be positive multiples of 16.')
            latent_shape = (128, height // 16, width // 16)
        else:
            latent_shape = self.config.distill_cfg['data_free_latent_shape']
        times = self.scheduler.get_raw_timesteps(steps, device=self.config.device)
        embeds = self.encode_text_embedding(prompts)
        with self._random_stream('initial_noise', 'image'):
            x = torch.randn(len(prompts), *latent_shape, device=self.config.device, dtype=torch.float32)
        index = self._resume_rollout_step_indices[role].pop(steps, 0) % steps
        for i in range(index):
            t, r = self.scheduler.apply_shift(times[i:i + 2])
            velocity = self.transformer(x.to(dtype=self.config.dtype), timestep=t.expand(len(prompts)), r_timestep=r.expand(len(prompts)), encoder_hidden_states=embeds, return_dict=False)[0].float()
            x = x + (r - t) * velocity
        return {'latents': x.detach(), 'prompt_embeds': embeds, 'step_idx': index, 'rollout_steps': steps, 'rollout_role': role, 't': times[index], 'r': times[index + 1]}

    def compute_student_curve(self, state, train_generator=True):
        x, embeds = state['latents'].detach(), state['prompt_embeds']
        t, r = state['t'].expand(x.shape[0]), state['r'].expand(x.shape[0])
        with self._random_stream('query'):
            q = r + torch.rand_like(t) * (t - r)
        q = q.clamp(min=torch.nextafter(r, t), max=torch.nextafter(t, r))
        st, sr, sq = [self.scheduler.apply_shift(v) for v in (t, r, q)]
        sq = sq.clamp(min=sr, max=st)
        starts, ends = [st, st, sq], [sr, sq, sq]
        if train_generator:
            mirror = (t + r - q).clamp(min=torch.nextafter(r, t), max=torch.nextafter(t, r))
            sm = self.scheduler.apply_shift(mirror).clamp(min=sr, max=st)
            starts.extend([st, sm])
            ends.extend([sm, sm])
        with torch.set_grad_enabled(train_generator):
            pred = self.transformer(x.to(dtype=self.config.dtype), timestep=st, r_timestep=sr, query_timesteps=torch.stack(starts, -1), query_r_timesteps=torch.stack(ends, -1), encoder_hidden_states=embeds, return_dict=False)[0].float()
            qx = x.float() + (sq - st)[:, None, None, None] * pred[:, 1]
            clean = qx - sq[:, None, None, None] * pred[:, 1]
        curve = {'latents': qx, 'velocity': pred[:, 2], 'mean_velocity': pred[:, 1], 'timestep': sq, 'raw_timestep': q, 'clean': clean}
        if train_generator:
            with torch.no_grad():
                mx = x.float() + (sm - st)[:, None, None, None] * pred[:, 3]
            curve['mirror'] = {'latents': mx, 'velocity': pred[:, 4], 'timestep': sm, 'raw_timestep': mirror}
        next_x = (x.float() + (sr - st)[:, None, None, None] * pred[:, 0].detach()).detach()
        return curve, next_x

    @torch.no_grad()
    def prepare_distribution_inputs(self, state, curve):
        batch = curve['latents'].shape[0]
        upper = state['t'].expand(batch)
        lower = state['r'].expand(batch)
        with self._random_stream('distribution_time'):
            tau = lower + torch.rand_like(upper) * (upper - lower)
        tau = tau.clamp(min=torch.nextafter(lower, upper), max=torch.nextafter(upper, lower))
        start, end = self.scheduler.apply_shift(upper), self.scheduler.apply_shift(lower)
        sigma = self.scheduler.apply_shift(tau).clamp(min=torch.nextafter(end, start), max=torch.nextafter(start, end))
        clean = curve['clean'].detach()
        with self._random_stream('distribution_noise', 'image'):
            noise = torch.randn_like(clean, dtype=torch.float32)
        scale = self.scheduler.config.num_train_timesteps
        # The kernel starts at zero, not at q. Only its destination is restricted.
        # Fake still reads the original (t,q) interval from a backbone evaluated at tau.
        return {
            'latents': self.scheduler.scale_local_noise(clean, torch.zeros_like(sigma), sigma * scale, noise),
            'timestep': sigma,
            'noise': noise,
            'raw_timestep': tau,
            'query_timestep': start,
            'query_r_timestep': curve['timestep'].detach()
        }

    def predict_fake_velocity(self, state, inputs):
        sigma = inputs['timestep']
        if 'continuous_basis_cfg' not in (self.config.get('discriminator_cfg') or {}):
            return self.discriminator(
                hidden_states=inputs['latents'].to(self.config.dtype),
                timestep=sigma,
                encoder_hidden_states=state['prompt_embeds'],
                return_dict=False,
            )[0].float()
        return self.discriminator(
            hidden_states=inputs['latents'].to(self.config.dtype),
            timestep=sigma,
            r_timestep=torch.zeros_like(sigma),
            query_timesteps=inputs['query_timestep'][:, None],
            query_r_timesteps=inputs['query_r_timestep'][:, None],
            encoder_hidden_states=state['prompt_embeds'],
            return_dict=False,
        )[0][:, 0].float()

    def distribution_loss(self, state, curve, inputs):
        scale = self.scheduler.config.num_train_timesteps
        time = inputs['timestep'] * scale
        with torch.no_grad():
            fake = self.predict_fake_velocity(state, inputs)
            real = self.predict_teacher_velocity(inputs['latents'], state['prompt_embeds'], inputs['timestep'])
            real_score = self.scheduler.velocity_to_score(inputs['latents'], time, real)
            fake_score = self.scheduler.velocity_to_score(inputs['latents'], time, fake)
            conditional = self.scheduler.noise_to_score(inputs['noise'], torch.zeros_like(time), time)
            normalizer = (conditional - real_score).abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
            gradient = torch.nan_to_num((fake_score - real_score) / normalizer)
        position = curve['clean'].double()
        return 0.5 * self.config.distill_cfg['distribution_loss_weight'] * F.mse_loss(position, (position - gradient.double()).detach())

    def fake_loss(self, state, curve, inputs):
        velocity = self.predict_fake_velocity(state, inputs)
        target = inputs['noise'].detach().float() - curve['clean'].detach().float()
        return F.mse_loss(velocity, target)

    @torch.no_grad()
    def predict_teacher_velocity(self, latents, embeds, sigma):
        latents = latents.to(self.config.dtype)
        timestep = sigma.expand(latents.shape[0])
        conditional = self.teacher(hidden_states=latents, timestep=timestep, encoder_hidden_states=embeds, return_dict=False)[0].float()
        guidance = self.config.distill_cfg.get('guidance_scale', 1.0)
        if guidance > 1.0:
            if not hasattr(self, 'negative_embedding'):
                self.negative_embedding = self.encode_text_embedding([''])
            negative = {'text': self.negative_embedding['text'] * latents.shape[0]}
            unconditional = self.teacher(hidden_states=latents, timestep=timestep, encoder_hidden_states=negative, return_dict=False)[0].float()
            return unconditional + guidance * (conditional - unconditional)
        return conditional

    def update_data_free_rollout_state(self, state, next_x):
        self._data_free_rollout_states[state['rollout_role']][state['rollout_steps']] = {
            **state, 'latents': next_x,
            'step_idx': state['step_idx'] + 1,
            't': state['r'],
            'r': self.scheduler.get_raw_timesteps(state['rollout_steps'], device=self.config.device)[min(state['step_idx'] + 2, state['rollout_steps'])]
        }

    def _train_step(self, batch, iters=-1, train_generator=True):
        self.teacher.eval()
        self.transformer.train(train_generator)
        self.discriminator.train(not train_generator)
        state = self.construct_data_free_state(batch['prompts'], train_generator=train_generator, height=batch.get('height'), width=batch.get('width'))
        curve, next_x = self.compute_student_curve(state, train_generator)
        if train_generator:
            primary = self.predict_teacher_velocity(curve['latents'].detach(), state['prompt_embeds'], curve['timestep'])
            mirror = curve['mirror']
            mirrored = self.predict_teacher_velocity(mirror['latents'].detach(), state['prompt_embeds'], mirror['timestep'])
            primary_loss = self.config.distill_cfg['trajectory_loss_weight'] * F.mse_loss(curve['velocity'], primary)
            mirror_loss = self.config.distill_cfg['trajectory_loss_weight'] * F.mse_loss(mirror['velocity'], mirrored)
            regression = 0.5 * (primary_loss + mirror_loss)
            loss = regression
            logs = {
                'regression_loss': regression.detach(),
                'regression_primary': primary_loss.detach(),
                'regression_mirror': mirror_loss.detach(),
                'velocity_q': curve['raw_timestep'].mean(),
                'mirror_q': mirror['raw_timestep'].mean()
            }
            dm_warmup_iters = self.config.distill_cfg.get('dm_warmup_iters', 0)
            if self.config.distill_cfg.get('distribution_loss_weight', 1) != 0 and (not dm_warmup_iters or iters >= dm_warmup_iters):
                self.discriminator.eval()
                inputs = self.prepare_distribution_inputs(state, curve)
                distribution = self.distribution_loss(state, curve, inputs)
                loss = loss + distribution
                logs.update(distribution_loss=distribution.detach(), distribution_timestep=inputs['raw_timestep'].mean())
        else:
            inputs = self.prepare_distribution_inputs(state, curve)
            loss = self.fake_loss(state, curve, inputs)
            logs = {'fake_loss': loss.detach()}
        loss.backward()
        self.update_data_free_rollout_state(state, next_x)
        logs.update(rollout_start=state['t'].mean(), rollout_end=state['r'].mean())
        return {k: float(reduce_loss(v.detach()) if dist.is_initialized() else v.detach()) for k, v in logs.items()}

    def save_rank_rollout_state(self, checkpoint_path):
        # Preserve upstream role-progress replay, using FAR's existing per-rank hook.
        indices = {
            role: {
                steps: self._data_free_rollout_states[role].get(steps, {}).get('step_idx', self._resume_rollout_step_indices[role].get(steps, 0))
                for steps in self.config.distill_cfg['rollout_step_choices']
            }
            for role in ('generator', 'fake')
        }
        rank = dist.get_rank() if dist.is_initialized() else 0
        torch.save(indices, os.path.join(checkpoint_path, f'rollout_indices_rank{rank}.pt'))

    def load_rollout_state(self, checkpoint_path):
        rank = dist.get_rank() if dist.is_initialized() else 0
        indices = torch.load(os.path.join(checkpoint_path, f'rollout_indices_rank{rank}.pt'), map_location='cpu', weights_only=True)
        self._data_free_rollout_states = {'generator': {}, 'fake': {}}
        self._resume_rollout_step_indices = {'generator': {}, 'fake': {}}
        for role in ('generator', 'fake'):
            for steps in self.config.distill_cfg['rollout_step_choices']:
                index = int(indices[role][steps])
                self._resume_rollout_step_indices[role][steps] = index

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
            save_path = os.path.join(save_root_dir, item['image_path'][0])
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            height, width = int(item['height'][0]), int(item['width'][0])
            if all_ranks_image_exists(save_path, height, width):
                continue

            input_params = {
                'prompt': item['prompt'][0],
                'height': height,
                'width': width,
                'num_inference_steps': num_inference_steps,
                'generator': torch.Generator().manual_seed(int(item['seed'][0])),
            }
            image = val_pipeline(**input_params).images[0]
            encode_image(image, output_path=save_path)

        if hasattr(self, 'ema'):
            self.ema.restore(self.transformer)

    @torch.no_grad()
    def sample(self, val_dataloader, cfg, global_step=0):
        if hasattr(self, 'ema'):
            self._sample(val_dataloader, cfg, global_step, use_ema=True)
        self._sample(val_dataloader, cfg, global_step, use_ema=False)

    @torch.no_grad()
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
            prompt_upsampler=self.prompt_upsampler,
            prompt_upsampler_processor=self.prompt_upsampler_processor,
        )

        if use_ema:
            save_root_dir = os.path.join(cfg['path']['visualization'], 'sample', f'iter_{global_step}_ema')
        else:
            save_root_dir = os.path.join(cfg['path']['visualization'], 'sample', f'iter_{global_step}')

        for item in val_dataloader:
            for prompt, index in zip(item['prompt'], item['index']):
                for num_inference_steps in cfg['val']['sample_cfg']['num_inference_steps']:
                    for seed in cfg['val']['sample_cfg']['seed']:
                        sample_name = f'{int(index):05d}'
                        save_dir = os.path.join(save_root_dir, f'sample_step_{num_inference_steps}', f'seed_{seed}')
                        save_path = f'{save_dir}/{sample_name}.png'
                        os.makedirs(os.path.dirname(save_path), exist_ok=True)

                        input_params = {
                            'prompt': prompt,
                            'height': cfg['val']['sample_cfg']['height'],
                            'width': cfg['val']['sample_cfg']['width'],
                            'num_inference_steps': num_inference_steps,
                            'generator': torch.Generator().manual_seed(seed),
                        }
                        images = val_pipeline(**input_params).images
                        images[0].save(save_path)

        if hasattr(self, 'ema') and use_ema:
            self.ema.restore(self.transformer)
