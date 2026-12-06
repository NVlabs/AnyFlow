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
import torch.nn.functional as F
from diffusers.configuration_utils import register_to_config
from peft import LoraConfig, get_peft_model

from anyflow.models import build_model, set_model_attention_backend
from anyflow.trainers.trainer_wan import WanTrainer
from anyflow.utils.dist_util import fsdp2_wrap, reduce_loss, sync_value
from anyflow.utils.lora_util import filter_learnable_module, is_lora_checkpoint_path, load_pretrained_transformer_state
from anyflow.utils.random_util import AnyFlow2SeedMixin
from anyflow.utils.registry import TRAINER_REGISTRY


@TRAINER_REGISTRY.register()
class WanAnyFlow2Trainer(AnyFlow2SeedMixin, WanTrainer):
    """Trajectory regression and step-noise distribution matching."""

    config_name = 'wan_anyflow2_trainer.json'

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
        dtype=torch.float,
        device='cpu',
        cpu_offload=False,
    ):
        super().__init__(
            transformer_cfg=transformer_cfg,
            text_encoder_cfg=text_encoder_cfg,
            vae_cfg=vae_cfg,
            scheduler_cfg=scheduler_cfg,
            dtype=dtype,
            device=device,
            cpu_offload=cpu_offload,
        )
        self._data_free_rollout_states = {'generator': {}, 'fake': {}}
        self._rollout_step_indices = {role: dict.fromkeys(distill_cfg.get('rollout_step_choices', []), 0) for role in ('generator', 'fake')}

        if teacher_cfg is not None:
            self.teacher = self.build_transformer(teacher_cfg, freeze_weight=True, cpu_offload=cpu_offload)
        else:
            self.teacher = None

        if discriminator_cfg is not None:
            self.discriminator = self.build_transformer(discriminator_cfg, cpu_offload=cpu_offload)
        else:
            self.discriminator = None

    def build_transformer(self, transformer_cfg, freeze_weight=False, cpu_offload=False):
        transformer = build_model(transformer_cfg['model_type']).from_pretrained(transformer_cfg['model_name'], subfolder='transformer')
        set_model_attention_backend(transformer, transformer_cfg.get('attn_backend'))

        if not freeze_weight and 'flowmap_cfg' in transformer_cfg:
            transformer.register_to_config(gate_value=transformer_cfg['flowmap_cfg']['gate_value'], deltatime_type=transformer_cfg['flowmap_cfg']['deltatime_type'])
            transformer.setup_flowmap_model()

        if not freeze_weight and 'continuous_basis_cfg' in transformer_cfg:
            transformer.setup_continuous_basis_model(**transformer_cfg['continuous_basis_cfg'])

        if transformer_cfg.get('pretrained_path') and not is_lora_checkpoint_path(transformer_cfg['pretrained_path'], transformer_cfg.get('pretrained_type')):
            load_pretrained_transformer_state(transformer, transformer_cfg)

        if 'lora_config' in transformer_cfg:
            lora_config = LoraConfig(
                r=transformer_cfg['lora_config']['lora_rank'],
                lora_alpha=transformer_cfg['lora_config']['lora_alpha'],
                target_modules=filter_learnable_module(transformer, transformer_cfg['lora_config']['target_module_name']),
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
            self.set_params_to_optimize(transformer, transformer_cfg['param_names_to_optimize'], transformer_cfg.get('param_names_to_exclude', []))

        if transformer_cfg.get('enable_gradient_checkpoint', False):
            transformer.enable_gradient_checkpointing()

        return fsdp2_wrap(transformer, transformer_block_clsname='WanTransformerBlock', cpu_offload=cpu_offload)

    def construct_data_free_state(self, prompt_embeds, train_generator=True):
        @torch.no_grad()
        def replay_student_rollout(noisy_latents, prompt_embeds, step_idx):
            self.transformer.train()
            batch_size, _, num_frames, _, _ = noisy_latents.shape
            num_timesteps = self.scheduler.config.num_train_timesteps
            for index in range(step_idx):
                times = raw_timesteps[index:index + 2]
                timestep, r_timestep = self.scheduler.apply_shift(times) * num_timesteps
                student_pred = self.transformer(
                    noisy_latents.to(dtype=self.config.dtype), timestep=timestep.expand(batch_size, num_frames),
                    r_timestep=r_timestep.expand(batch_size, num_frames), encoder_hidden_states=prompt_embeds, return_dict=False,
                )[0]
                delta = (timestep - r_timestep) / num_timesteps
                noisy_latents = noisy_latents.float() - delta.float() * student_pred.float()
            return noisy_latents

        device = prompt_embeds.device
        step_choices = self.config.distill_cfg['rollout_step_choices']
        with self._random_stream('rollout_choice'):
            choice_idx = sync_value(torch.randint(len(step_choices), (1,), device=device).item(), device)
        rollout_steps = int(step_choices[choice_idx])
        raw_timesteps = self.scheduler.get_raw_timesteps(rollout_steps, device=device)

        role = 'generator' if train_generator else 'fake'
        step_idx = self._rollout_step_indices[role].get(rollout_steps, 0) % rollout_steps
        carry = self._data_free_rollout_states[role].get(rollout_steps)
        if carry is None or step_idx == 0:
            with self._random_stream('initial_noise', 'video'):
                noisy_latents = torch.randn((prompt_embeds.shape[0], *self.config.distill_cfg['data_free_latent_shape']), device=device, dtype=torch.float32)
            if step_idx > 0:
                noisy_latents = replay_student_rollout(noisy_latents, prompt_embeds, step_idx)
        else:
            noisy_latents = carry['state']
            prompt_embeds = carry['prompt_embeds']

        batch_size = prompt_embeds.shape[0]
        return {
            'noisy_latents': noisy_latents,
            'prompt_embeds': prompt_embeds,
            't': raw_timesteps[step_idx].expand(batch_size),
            'r': raw_timesteps[step_idx + 1].expand(batch_size),
            'step_idx': step_idx,
            'r_step_idx': step_idx + 1,
            'rollout_steps': rollout_steps,
            'rollout_role': role,
        }

    def compute_student_curve(self, state, train_generator=True):
        latents = state['noisy_latents'].detach()
        batch_size, _, num_frames, _, _ = latents.shape
        t, r = state['t'], state['r']
        with self._random_stream('query'):
            q = r + torch.rand_like(t) * (t - r)
        q = q.clamp(min=torch.nextafter(r, t), max=torch.nextafter(t, r))
        scale = self.scheduler.config.num_train_timesteps
        timestep, r_timestep, q_timestep = [self.scheduler.apply_shift(value) * scale for value in (t, r, q)]
        q_timestep = q_timestep.clamp(min=r_timestep, max=timestep)
        delta_tq, delta_tr = (timestep - q_timestep) / scale, (timestep - r_timestep) / scale
        query_timesteps = torch.stack([timestep, timestep, q_timestep], dim=-1)[:, None].expand(-1, num_frames, -1).contiguous()
        query_r_timesteps = torch.stack([r_timestep, q_timestep, q_timestep], dim=-1)[:, None].expand(-1, num_frames, -1).contiguous()
        mirror_regression = train_generator and self.config.distill_cfg.get('regression_mirror_raw', False)
        if mirror_regression:
            mirror_q = (t + r - q).clamp(min=torch.nextafter(r, t), max=torch.nextafter(t, r))
            mirror_timestep = (self.scheduler.apply_shift(mirror_q) * scale).clamp(min=r_timestep, max=timestep)
            mirror_starts = torch.stack([timestep, mirror_timestep], dim=-1)[:, None].expand(-1, num_frames, -1)
            mirror_ends = mirror_timestep[:, None, None].expand(-1, num_frames, 2)
            query_timesteps = torch.cat([query_timesteps, mirror_starts], dim=-1).contiguous()
            query_r_timesteps = torch.cat([query_r_timesteps, mirror_ends], dim=-1).contiguous()
        with torch.set_grad_enabled(train_generator):
            prediction = self.transformer(
                latents.to(dtype=self.config.dtype),
                timestep=timestep[:, None].expand(batch_size, num_frames).contiguous(),
                r_timestep=r_timestep[:, None].expand(batch_size, num_frames).contiguous(),
                query_timesteps=query_timesteps, query_r_timesteps=query_r_timesteps,
                encoder_hidden_states=state['prompt_embeds'], return_dict=False,
            )[0]
            to_r, to_q, at_q = prediction[:, 0].float(), prediction[:, 1].float(), prediction[:, 2].float()
            q_latents = latents.float() - delta_tq[:, None, None, None, None] * to_q
        curve = {'latents': q_latents, 'velocity': at_q, 'mean_velocity': to_q, 'timestep': q_timestep, 'raw_timestep': q}
        if mirror_regression:
            with torch.no_grad():
                mirror_delta = (timestep - mirror_timestep) / scale
                mirror_latents = latents.float() - mirror_delta[:, None, None, None, None] * prediction[:, 3].float()
            curve['mirror'] = {'latents': mirror_latents, 'velocity': prediction[:, 4].float(), 'timestep': mirror_timestep, 'raw_timestep': mirror_q}
        carry = {'student_pred': to_r.detach(), 'delta': delta_tr.detach()}
        with torch.set_grad_enabled(train_generator):
            sigma_q = self.scheduler._expand_timestep(curve['timestep'], curve['latents'])
            curve['clean'] = curve['latents'] - sigma_q * curve['mean_velocity']
        return curve, carry

    @torch.no_grad()
    def prepare_distribution_inputs(self, state, curve):
        t, r = state['t'], state['r']
        with self._random_stream('distribution_time'):
            tau = r + torch.rand_like(t) * (t - r)
        tau = tau.clamp(min=torch.nextafter(r, t), max=torch.nextafter(t, r))
        scale = self.scheduler.config.num_train_timesteps
        start, end = self.scheduler.apply_shift(t) * scale, self.scheduler.apply_shift(r) * scale
        timestep = (self.scheduler.apply_shift(tau) * scale).clamp(min=torch.nextafter(end, start), max=torch.nextafter(start, end))
        clean = curve['clean'].detach()
        with self._random_stream('distribution_noise', 'video'):
            noise = torch.randn_like(clean, dtype=torch.float32)
        # Re-noise the clean estimate from zero at a score time between r and t.
        return {
            'latents': self.scheduler.scale_local_noise(clean, torch.zeros_like(timestep), timestep, noise),
            'timestep': timestep, 'noise': noise, 'raw_timestep': tau,
            'query_timestep': self.scheduler.apply_shift(t) * scale,
            'query_r_timestep': curve['timestep'].detach(),
        }

    def predict_fake_velocity(self, state, inputs):
        num_frames = inputs['latents'].shape[2]
        if 'continuous_basis_cfg' not in (self.config.get('discriminator_cfg') or {}):
            return self.discriminator(
                inputs['latents'].to(dtype=self.config.dtype),
                timestep=inputs['timestep'][:, None].expand(-1, num_frames).contiguous(),
                encoder_hidden_states=state['prompt_embeds'], return_dict=False,
            )[0].float()
        query_timestep = inputs['query_timestep']
        return self.discriminator(
            inputs['latents'].to(dtype=self.config.dtype),
            timestep=inputs['timestep'][:, None].expand(-1, num_frames).contiguous(),
            r_timestep=torch.zeros_like(inputs['timestep'])[:, None].expand(-1, num_frames).contiguous(),
            query_timesteps=query_timestep[:, None, None].expand(-1, num_frames, 1).contiguous(),
            query_r_timesteps=inputs['query_r_timestep'][:, None, None].expand(-1, num_frames, 1).contiguous(),
            encoder_hidden_states=state['prompt_embeds'], return_dict=False,
        )[0][:, 0].float()

    def distribution_loss(self, state, curve, inputs):
        with torch.no_grad():
            fake = self.predict_fake_velocity(state, inputs)
            real = self.predict_teacher_velocity(state, inputs)
            real_score = self.scheduler.velocity_to_score(inputs['latents'], inputs['timestep'], real)
            fake_score = self.scheduler.velocity_to_score(inputs['latents'], inputs['timestep'], fake)
            conditional_score = self.scheduler.noise_to_score(inputs['noise'], torch.zeros_like(inputs['timestep']), inputs['timestep'])
            normalizer = (conditional_score - real_score).abs().mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
            gradient = torch.nan_to_num((fake_score - real_score) / normalizer)
        position = curve['clean'].double()
        loss = 0.5 * self.config.distill_cfg['distribution_loss_weight'] * F.mse_loss(position, (position - gradient.double()).detach())
        return loss, {'distribution_loss': float(reduce_loss(loss.detach())), 'distribution_timestep': float(reduce_loss(inputs['raw_timestep'].mean()))}

    def fake_loss(self, state, curve, inputs):
        velocity = self.predict_fake_velocity(state, inputs)
        target = inputs['noise'].detach().float() - curve['clean'].detach().float()
        loss = F.mse_loss(velocity.float(), target)
        return loss, {'fake_loss': float(reduce_loss(loss.detach()))}

    def predict_teacher_velocity(self, state, curve, skip_layers=None):
        prompt_embeds, timestep = state['prompt_embeds'], curve['timestep']
        with torch.no_grad():
            latents = curve['latents'].to(dtype=self.config.dtype)
            teacher = self.teacher(latents, timestep=timestep, encoder_hidden_states=prompt_embeds, return_dict=False)[0].float()
            guidance = self.config.distill_cfg.get('guidance_scale', 1.0)
            if guidance > 1.0:
                negative = self.negative_embedding.expand(prompt_embeds.shape[0], -1, -1)
                uncond = self.teacher(latents, timestep=timestep, encoder_hidden_states=negative, skip_layers=skip_layers, return_dict=False)[0].float()
                teacher = uncond + guidance * (teacher - uncond)
        return teacher

    def update_data_free_rollout_state(self, state, distill_state):
        rollout_state = state['noisy_latents'].float() - distill_state['delta'].float()[:, None, None, None, None] * distill_state['student_pred'].float()
        self._data_free_rollout_states[state['rollout_role']][state['rollout_steps']] = {'state': rollout_state.detach(), 'prompt_embeds': state['prompt_embeds'].detach()}
        self._rollout_step_indices[state['rollout_role']][state['rollout_steps']] = state['r_step_idx']

    def _train_step(self, batch, iters=-1, train_generator=True):
        if not self.config.distill_cfg['data_free']:
            raise NotImplementedError('WanAnyFlow2Trainer only supports data_free=True.')
        prompt_embeds = self.encode_text_embedding(batch['prompts'], device=self.config.device)
        if not hasattr(self, 'negative_embedding'):
            self.negative_embedding = self.encode_text_embedding(self.negative_prompt, device=self.config.device)
        state = self.construct_data_free_state(prompt_embeds, train_generator=train_generator)
        self.teacher.eval()
        self.transformer.train(train_generator)
        self.discriminator.train(not train_generator)
        curve, carry = self.compute_student_curve(state, train_generator)
        if train_generator:
            teacher = self.predict_teacher_velocity(state, curve, skip_layers=self.config.distill_cfg.get('teacher_guidance_skip_layers'))
            regression = self.config.distill_cfg['trajectory_loss_weight'] * F.mse_loss(curve['velocity'], teacher)
            if 'mirror' in curve:
                mirror_teacher = self.predict_teacher_velocity(state, curve['mirror'], skip_layers=self.config.distill_cfg.get('teacher_guidance_skip_layers'))
                mirror_loss = self.config.distill_cfg['trajectory_loss_weight'] * F.mse_loss(curve['mirror']['velocity'], mirror_teacher)
                regression = 0.5 * (regression + mirror_loss)
            loss = regression
            logs = {'regression_loss': float(reduce_loss(regression.detach()))}
            if self.config.distill_cfg['distribution_loss_weight'] != 0 and iters >= self.config.distill_cfg['dm_warmup_iters']:
                inputs = self.prepare_distribution_inputs(state, curve)
                distribution_loss, distribution_logs = self.distribution_loss(state, curve, inputs)
                loss = loss + distribution_loss
                logs.update(distribution_logs)
        else:
            inputs = self.prepare_distribution_inputs(state, curve)
            loss, logs = self.fake_loss(state, curve, inputs)
        loss.backward()
        self.update_data_free_rollout_state(state, carry)
        return logs
