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
from anyflow.trainers.trainer_minmax_h3 import MinMaxH3Trainer
from anyflow.utils.dist_util import fsdp2_wrap, reduce_loss, sync_value
from anyflow.utils.lora_util import filter_learnable_module, is_lora_checkpoint_path, load_pretrained_transformer_state
from anyflow.utils.random_util import AnyFlow2SeedMixin
from anyflow.utils.registry import TRAINER_REGISTRY


@TRAINER_REGISTRY.register()
class MinMaxH3AnyFlow2Trainer(AnyFlow2SeedMixin, MinMaxH3Trainer):
    """Trajectory regression and step-noise distribution matching."""

    config_name = 'minmax_h3_anyflow2_trainer.json'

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
        audio_scheduler_cfg=None,
        audio_cfg=None,
        dtype=torch.float,
        device='cpu',
        cpu_offload=False,
    ):

        super(MinMaxH3AnyFlow2Trainer, self).__init__(
            transformer_cfg=transformer_cfg,
            text_encoder_cfg=text_encoder_cfg,
            vae_cfg=vae_cfg,
            scheduler_cfg=scheduler_cfg,
            audio_scheduler_cfg=audio_scheduler_cfg,
            audio_cfg=audio_cfg,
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
        self.patch_size = tuple(transformer.config.patch_size)
        self.audio_in_channels = transformer.config.audio_in_channels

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
                lora_dropout=transformer_cfg['lora_config'].get('lora_dropout', 0.0),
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
        elif 'param_names_to_optimize' in transformer_cfg:
            self.set_params_to_optimize(transformer, transformer_cfg['param_names_to_optimize'], transformer_cfg.get('param_names_to_exclude', []))

        if transformer_cfg.get('enable_gradient_checkpoint', False):
            transformer.enable_gradient_checkpointing()

        return fsdp2_wrap(transformer, sharding_strategy='full', transformer_block_clsname='MiniMaxH3TransformerBlock', cpu_offload=cpu_offload)

    def _build_data_free_templates(self, condition):
        latent_shape = self.config.distill_cfg.get('data_free_latent_shape')
        if latent_shape is None:
            raise ValueError('`distill_cfg.data_free_latent_shape` is required for MiniMax H3 data-free AnyFlow2 training.')

        latents = torch.zeros((1, *latent_shape), device=self.config.device, dtype=torch.float32)
        layout = self.build_layout(condition['text_token_tags'], latents, condition['num_frames'])

        from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

        video_rows = patchify_video_latents(latents, self.patch_size).to(self.config.device)
        audio_rows = torch.zeros(layout['num_audio_latents'] * self.audio_channels, self.audio_in_channels, device=self.config.device, dtype=torch.float32)
        return dict(condition, **layout), video_rows, audio_rows

    def row_timestep_plan(
        self,
        layout,
        video_timestep,
        audio_timestep,
        video_r_timestep=None,
        audio_r_timestep=None,
        video_query_timesteps=None,
        audio_query_timesteps=None,
        video_query_r_timesteps=None,
        audio_query_r_timesteps=None,
    ):
        video_r_timestep = video_timestep if video_r_timestep is None else video_r_timestep
        audio_r_timestep = audio_timestep if audio_r_timestep is None else audio_r_timestep
        sequence_length = layout['position_ids'].shape[0]

        video_timestep = torch.as_tensor(video_timestep, dtype=torch.float32, device=self.config.device)
        audio_timestep = torch.as_tensor(audio_timestep, dtype=torch.float32, device=self.config.device)
        video_r_timestep = torch.as_tensor(video_r_timestep, dtype=torch.float32, device=self.config.device)
        audio_r_timestep = torch.as_tensor(audio_r_timestep, dtype=torch.float32, device=self.config.device)

        row_timesteps = video_timestep.expand(sequence_length).clone()
        row_r_timesteps = video_r_timestep.expand(sequence_length).clone()
        row_timesteps[layout['audio_indices']] = audio_timestep
        row_r_timesteps[layout['audio_indices']] = audio_r_timestep

        if video_query_timesteps is None:
            unique_pairs, timestep_indices = torch.unique(torch.stack((row_timesteps, row_r_timesteps), dim=-1), sorted=True, return_inverse=True, dim=0)
            return unique_pairs[:, 0], unique_pairs[:, 1], None, None, timestep_indices

        video_query_timesteps = torch.as_tensor(video_query_timesteps, dtype=torch.float32, device=self.config.device)
        audio_query_timesteps = torch.as_tensor(audio_query_timesteps, dtype=torch.float32, device=self.config.device)
        video_query_r_timesteps = torch.as_tensor(video_query_r_timesteps, dtype=torch.float32, device=self.config.device)
        audio_query_r_timesteps = torch.as_tensor(audio_query_r_timesteps, dtype=torch.float32, device=self.config.device)

        row_query_timesteps = video_query_timesteps.expand(sequence_length, -1).clone()
        row_query_r_timesteps = video_query_r_timesteps.expand(sequence_length, -1).clone()
        row_query_timesteps[layout['audio_indices']] = audio_query_timesteps
        row_query_r_timesteps[layout['audio_indices']] = audio_query_r_timesteps

        unique_rows, timestep_indices = torch.unique(torch.cat([row_timesteps[:, None], row_r_timesteps[:, None], row_query_timesteps, row_query_r_timesteps], dim=-1), sorted=True, return_inverse=True, dim=0)
        num_queries = row_query_timesteps.shape[1]
        return unique_rows[:, 0], unique_rows[:, 1], unique_rows[:, 2:2 + num_queries], unique_rows[:, 2 + num_queries:], timestep_indices

    def predict_velocity(
        self,
        transformer,
        video_rows,
        audio_rows,
        condition,
        video_timestep,
        audio_timestep,
        video_r_timestep=None,
        audio_r_timestep=None,
        video_query_timesteps=None,
        audio_query_timesteps=None,
        video_query_r_timesteps=None,
        audio_query_r_timesteps=None,
    ):
        layout = condition
        unique_timesteps, unique_r_timesteps, unique_query_timesteps, unique_query_r_timesteps, timestep_indices = self.row_timestep_plan(
            layout,
            video_timestep,
            audio_timestep,
            video_r_timestep=video_r_timestep,
            audio_r_timestep=audio_r_timestep,
            video_query_timesteps=video_query_timesteps,
            audio_query_timesteps=audio_query_timesteps,
            video_query_r_timesteps=video_query_r_timesteps,
            audio_query_r_timesteps=audio_query_r_timesteps,
        )
        model_timesteps = self.scheduler.convert_h3_timesteps(unique_timesteps)
        model_r_timesteps = self.scheduler.convert_h3_timesteps(unique_r_timesteps)
        model_query_timesteps = self.scheduler.convert_h3_timesteps(unique_query_timesteps) if unique_query_timesteps is not None else None
        model_query_r_timesteps = self.scheduler.convert_h3_timesteps(unique_query_r_timesteps) if unique_query_r_timesteps is not None else None

        kwargs = {
            'hidden_states': video_rows[None],
            'audio_hidden_states': audio_rows[None],
            'encoder_hidden_states': condition['prompt_embeds'],
            'timestep': model_timesteps,
            'timestep_indices': timestep_indices,
            'token_tags': layout['token_tags'],
            'position_ids': layout['position_ids'],
            'video_indices': layout['video_indices'],
            'audio_indices': layout['audio_indices'],
            'text_indices': layout['text_indices'],
            'return_dict': False,
        }
        if video_r_timestep is not None or audio_r_timestep is not None:
            kwargs['r_timestep'] = model_r_timesteps
        if unique_query_timesteps is not None:
            kwargs.update({'r_timestep': model_r_timesteps, 'query_timesteps': model_query_timesteps, 'query_r_timesteps': model_query_r_timesteps})
        return transformer(**kwargs)

    def construct_data_free_state(self, condition, train_generator=True):
        @torch.no_grad()
        def replay_student_rollout(video_rows, audio_rows, condition, step_idx):
            self.transformer.train()
            for index in range(step_idx):
                times = raw_timesteps[index:index + 2]
                video_t, video_r = self.scheduler.apply_shift(times)
                audio_t, audio_r = self.audio_scheduler.apply_shift(times)
                video_pred, audio_pred = self.predict_velocity(
                    self.transformer, video_rows, audio_rows, condition,
                    video_t, audio_t, video_r, audio_r,
                    video_query_timesteps=video_t[None], audio_query_timesteps=audio_t[None],
                    video_query_r_timesteps=video_r[None], audio_query_r_timesteps=audio_r[None],
                )
                video_rows = video_rows.float() + (video_t - video_r).float() * video_pred[0, 0].float()
                audio_rows = audio_rows.float() + (audio_t - audio_r).float() * audio_pred[0, 0].float()
            return video_rows, audio_rows

        device = condition['prompt_embeds'].device
        step_choices = self.config.distill_cfg['rollout_step_choices']
        with self._random_stream('rollout_choice'):
            choice_idx = sync_value(torch.randint(len(step_choices), (1,), device=device).item(), device)
        rollout_steps = int(step_choices[choice_idx])
        raw_timesteps = self.scheduler.get_raw_timesteps(rollout_steps, device=device)

        role = 'generator' if train_generator else 'fake'
        step_idx = self._rollout_step_indices[role].get(rollout_steps, 0) % rollout_steps
        carry = self._data_free_rollout_states[role].get(rollout_steps)
        if carry is None or step_idx == 0:
            condition, video_template, audio_template = self._build_data_free_templates(condition)
            with self._random_stream('initial_noise', 'video'):
                video_rows = torch.randn_like(video_template)
            with self._random_stream('initial_noise', 'audio'):
                audio_rows = torch.randn_like(audio_template)
            if step_idx > 0:
                video_rows, audio_rows = replay_student_rollout(video_rows, audio_rows, condition, step_idx)
        else:
            video_rows, audio_rows = carry['video_rows'], carry['audio_rows']
            condition = carry['condition']

        return {
            'video_rows': video_rows,
            'audio_rows': audio_rows,
            'condition': condition,
            't': raw_timesteps[step_idx],
            'r': raw_timesteps[step_idx + 1],
            'step_idx': step_idx,
            'r_step_idx': step_idx + 1,
            'rollout_steps': rollout_steps,
            'rollout_role': role,
        }

    def compute_student_curve(self, state, train_generator=True):
        video_rows, audio_rows = state['video_rows'].detach(), state['audio_rows'].detach()
        condition = state['condition']
        t, r = state['t'], state['r']
        with self._random_stream('query'):
            q = r + torch.rand_like(t) * (t - r)
        q = q.clamp(min=torch.nextafter(r, t), max=torch.nextafter(t, r))
        video_timestep, video_q_timestep, video_r_timestep = [self.scheduler.apply_shift(value) for value in (t, q, r)]
        audio_timestep, audio_q_timestep, audio_r_timestep = [self.audio_scheduler.apply_shift(value) for value in (t, q, r)]
        # FP32 shifts can move an in-range query just past a parent endpoint.
        video_q_timestep = video_q_timestep.clamp(min=video_r_timestep, max=video_timestep)
        audio_q_timestep = audio_q_timestep.clamp(min=audio_r_timestep, max=audio_timestep)
        video_delta_tq, video_delta_tr = video_timestep - video_q_timestep, video_timestep - video_r_timestep
        audio_delta_tq, audio_delta_tr = audio_timestep - audio_q_timestep, audio_timestep - audio_r_timestep

        video_query_timesteps = torch.stack([video_timestep, video_timestep, video_q_timestep])
        video_query_r_timesteps = torch.stack([video_r_timestep, video_q_timestep, video_q_timestep])
        audio_query_timesteps = torch.stack([audio_timestep, audio_timestep, audio_q_timestep])
        audio_query_r_timesteps = torch.stack([audio_r_timestep, audio_q_timestep, audio_q_timestep])
        mirror_regression = train_generator and self.config.distill_cfg.get('regression_mirror_raw', False)
        if mirror_regression:
            mirror_q = (t + r - q).clamp(min=torch.nextafter(r, t), max=torch.nextafter(t, r))
            mirror_video_timestep = self.scheduler.apply_shift(mirror_q).clamp(min=video_r_timestep, max=video_timestep)
            mirror_audio_timestep = self.audio_scheduler.apply_shift(mirror_q).clamp(min=audio_r_timestep, max=audio_timestep)
            video_query_timesteps = torch.cat([video_query_timesteps, torch.stack([video_timestep, mirror_video_timestep])])
            video_query_r_timesteps = torch.cat([video_query_r_timesteps, mirror_video_timestep.expand(2)])
            audio_query_timesteps = torch.cat([audio_query_timesteps, torch.stack([audio_timestep, mirror_audio_timestep])])
            audio_query_r_timesteps = torch.cat([audio_query_r_timesteps, mirror_audio_timestep.expand(2)])

        with torch.set_grad_enabled(train_generator):
            video_pred, audio_pred = self.predict_velocity(
                self.transformer, video_rows, audio_rows, condition,
                video_timestep, audio_timestep, video_r_timestep, audio_r_timestep,
                video_query_timesteps=video_query_timesteps, audio_query_timesteps=audio_query_timesteps,
                video_query_r_timesteps=video_query_r_timesteps, audio_query_r_timesteps=audio_query_r_timesteps,
            )
        video_pred, audio_pred = video_pred[0], audio_pred[0]
        video_to_r, audio_to_r = video_pred[0], audio_pred[0]
        video_to_q, audio_to_q = video_pred[1], audio_pred[1]
        video_q, audio_q = video_pred[2], audio_pred[2]
        with torch.set_grad_enabled(train_generator):
            q_video_rows = video_rows.detach().float() + video_delta_tq.float() * video_to_q.float()
            q_audio_rows = audio_rows.detach().float() + audio_delta_tq.float() * audio_to_q.float()
        curve = {
            'raw_timestep': q,
            'video_rows': q_video_rows, 'audio_rows': q_audio_rows,
            'video_velocity': video_q.float(), 'audio_velocity': audio_q.float(),
            'video_timestep': video_q_timestep, 'audio_timestep': audio_q_timestep,
        }
        if mirror_regression:
            with torch.no_grad():
                mirror_video_rows = video_rows.float() + (video_timestep - mirror_video_timestep).float() * video_pred[3].float()
                mirror_audio_rows = audio_rows.float() + (audio_timestep - mirror_audio_timestep).float() * audio_pred[3].float()
            curve['mirror'] = {
                'video_rows': mirror_video_rows, 'audio_rows': mirror_audio_rows,
                'video_velocity': video_pred[4].float(), 'audio_velocity': audio_pred[4].float(),
                'video_timestep': mirror_video_timestep, 'audio_timestep': mirror_audio_timestep,
            }
        distill_state = {'video_pred': video_to_r.detach(), 'audio_pred': audio_to_r.detach(), 'video_delta': video_delta_tr.detach(), 'audio_delta': audio_delta_tr.detach()}
        with torch.set_grad_enabled(train_generator):
            for name, velocity in (('video', video_to_q), ('audio', audio_to_q)):
                # Continue from x_q with the same t-to-q average velocity.
                curve[name + '_clean'] = curve[name + '_rows'] + curve[name + '_timestep'].float() * velocity.float()
        return curve, distill_state

    @torch.no_grad()
    def prepare_distribution_inputs(self, state, curve):
        lower, upper = state['r'], state['t']
        with self._random_stream('distribution_time'):
            tau = lower + torch.rand_like(upper) * (upper - lower)
        tau = tau.clamp(min=torch.nextafter(lower, upper), max=torch.nextafter(upper, lower))
        inputs = {'raw_timestep': tau}
        for name, scheduler in (('video', self.scheduler), ('audio', self.audio_scheduler)):
            start, end = scheduler.apply_shift(upper), scheduler.apply_shift(lower)
            timestep = scheduler.apply_shift(tau).clamp(min=torch.nextafter(end, start), max=torch.nextafter(start, end))
            clean = curve[name + '_clean'].detach()
            with self._random_stream('distribution_noise', name):
                noise = torch.randn_like(clean, dtype=torch.float32)
            # Re-noise the clean estimate; the kernel still starts at time zero.
            inputs[name + '_rows'] = scheduler.scale_local_noise(clean, torch.zeros_like(timestep), timestep, noise)
            inputs[name + '_timestep'] = timestep
            inputs[name + '_noise'] = noise
            if 'continuous_basis_cfg' in (self.config.get('discriminator_cfg') or {}):
                inputs[name + '_query_r_timestep'] = curve[name + '_timestep'].detach()
        return inputs

    def predict_fake_velocity(self, state, inputs):
        if 'continuous_basis_cfg' in (self.config.get('discriminator_cfg') or {}):
            video_t = self.scheduler.apply_shift(state['t'])
            audio_t = self.audio_scheduler.apply_shift(state['t'])
            zero = torch.zeros_like(inputs['raw_timestep'])
            video, audio = self.predict_velocity(
                self.discriminator, inputs['video_rows'], inputs['audio_rows'], state['condition'],
                inputs['video_timestep'], inputs['audio_timestep'], zero, zero,
                video_query_timesteps=video_t.reshape(-1), audio_query_timesteps=audio_t.reshape(-1),
                video_query_r_timesteps=inputs['video_query_r_timestep'].reshape(-1),
                audio_query_r_timesteps=inputs['audio_query_r_timestep'].reshape(-1))
            return video[0, 0].float(), audio[0, 0].float()
        video, audio = self.predict_velocity(
            self.discriminator, inputs['video_rows'], inputs['audio_rows'], state['condition'],
            inputs['video_timestep'], inputs['audio_timestep'])
        return video[0].float(), audio[0].float()

    def distribution_loss(self, state, curve, inputs):
        with torch.no_grad():
            fake = self.predict_fake_velocity(state, inputs)
            real = self.predict_teacher_velocity(state, inputs)
            gradients = []
            for name, scheduler, v_fake, v_real in zip(('video', 'audio'), (self.scheduler, self.audio_scheduler), fake, real):
                rows, timestep = inputs[name + '_rows'], inputs[name + '_timestep']
                real_score = scheduler.velocity_to_score(rows, timestep, v_real.float()).float()
                fake_score = scheduler.velocity_to_score(rows, timestep, v_fake.float()).float()
                conditional_score = scheduler.noise_to_score(inputs[name + '_noise'], torch.zeros_like(timestep), timestep).float()
                normalizer = (conditional_score - real_score).abs().mean().clamp_min(1e-6)
                gradients.append(torch.nan_to_num((fake_score - real_score) / normalizer))
        audio_weight = self.config.audio_cfg.get('loss_weight', 1.0)
        losses = [0.5 * self.config.distill_cfg['distribution_loss_weight'] * modality_weight * F.mse_loss(curve[name + '_clean'].double(), (curve[name + '_clean'].double() - gradient.double()).detach())
            for name, gradient, modality_weight in zip(('video', 'audio'), gradients, (1.0, audio_weight))]
        return sum(losses), {
            'video_distribution_loss': float(reduce_loss(losses[0].detach())),
            'audio_distribution_loss': float(reduce_loss(losses[1].detach())),
            'distribution_timestep': float(reduce_loss(inputs['raw_timestep'])),
        }

    def fake_loss(self, state, curve, inputs):
        velocities = self.predict_fake_velocity(state, inputs)
        audio_weight = self.config.audio_cfg.get('loss_weight', 1.0)
        losses = []
        for name, velocity, modality_weight in zip(
            ('video', 'audio'), velocities, (1.0, audio_weight),
        ):
            target = curve[name + '_clean'].detach().float() - inputs[name + '_noise'].detach().float()
            losses.append(modality_weight * F.mse_loss(velocity.float(), target))
        return sum(losses), {'video_fake_loss': float(reduce_loss(losses[0].detach())), 'audio_fake_loss': float(reduce_loss(losses[1].detach()))}

    def predict_teacher_velocity(self, state, curve):
        args = (curve['video_rows'], curve['audio_rows'], state['condition'], curve['video_timestep'], curve['audio_timestep'])
        with torch.no_grad():
            video, audio = self.predict_velocity(self.teacher, *args)
            return video[0].float(), audio[0].float()

    def update_data_free_rollout_state(self, state, distill_state):
        video_rows = state['video_rows'].float() + distill_state['video_delta'].float() * distill_state['video_pred'].float()
        audio_rows = state['audio_rows'].float() + distill_state['audio_delta'].float() * distill_state['audio_pred'].float()
        self._data_free_rollout_states[state['rollout_role']][state['rollout_steps']] = {
            'video_rows': video_rows.detach(),
            'audio_rows': audio_rows.detach(),
            'condition': state['condition'],
        }
        self._rollout_step_indices[state['rollout_role']][state['rollout_steps']] = state['r_step_idx']

    def _train_step(self, batch, iters=-1, train_generator=True):
        if not self.config.distill_cfg['data_free']:
            raise NotImplementedError('MinMaxH3AnyFlow2Trainer only supports data_free=True.')

        prompt_embeds, text_token_tags = self.encode_text_embedding(batch['prompts'])

        if 'pixel_values' in batch:
            num_frames = batch['pixel_values'].shape[1]
        else:
            latent_frames = self.config.distill_cfg['data_free_latent_shape'][1]
            num_frames = 1 if latent_frames == 1 else (latent_frames - self.vae.token_overlap) // self.vae.tokens_chunk_size * self.vae.config.clip_length + self.vae.frame_overlap

        condition = {'prompt_embeds': prompt_embeds, 'text_token_tags': text_token_tags, 'num_frames': num_frames}
        state = self.construct_data_free_state(condition, train_generator)

        if train_generator:
            self.transformer.train()
            curve, distill_state = self.compute_student_curve(state, train_generator=True)

            teacher_video, teacher_audio = self.predict_teacher_velocity(state, curve)
            video_loss = F.mse_loss(curve['video_velocity'], teacher_video)
            audio_loss = self.config.audio_cfg.get('loss_weight', 1.0) * F.mse_loss(curve['audio_velocity'], teacher_audio)
            if 'mirror' in curve:
                mirror_video, mirror_audio = self.predict_teacher_velocity(state, curve['mirror'])
                video_loss = 0.5 * (video_loss + F.mse_loss(curve['mirror']['video_velocity'], mirror_video))
                audio_loss = 0.5 * (audio_loss + self.config.audio_cfg.get('loss_weight', 1.0) * F.mse_loss(curve['mirror']['audio_velocity'], mirror_audio))
            loss = self.config.distill_cfg.get('trajectory_loss_weight', 1.0) * (video_loss + audio_loss)
            log_dict = {
                'video_regression_loss': float(reduce_loss(self.config.distill_cfg.get('trajectory_loss_weight', 1.0) * video_loss.detach())),
                'audio_regression_loss': float(reduce_loss(self.config.distill_cfg.get('trajectory_loss_weight', 1.0) * audio_loss.detach())),
            }
            dm_warmup_iters = self.config.distill_cfg.get('dm_warmup_iters', 0)
            if self.config.distill_cfg.get('distribution_loss_weight', 1) != 0 and (not dm_warmup_iters or iters >= dm_warmup_iters):
                self.discriminator.eval()
                inputs = self.prepare_distribution_inputs(state, curve)
                distribution_loss, distribution_logs = self.distribution_loss(state, curve, inputs)
                loss = loss + distribution_loss
                log_dict.update(distribution_logs)
        else:
            self.transformer.eval()
            self.discriminator.train()
            curve, distill_state = self.compute_student_curve(state, train_generator=False)
            inputs = self.prepare_distribution_inputs(state, curve)
            loss, log_dict = self.fake_loss(state, curve, inputs)
        loss.backward()

        self.update_data_free_rollout_state(state, distill_state)
        return log_dict
