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

import random

import torch
from diffusers.configuration_utils import register_to_config

from far.anyflow.ops import dmd_kl_grad, dmd_loss, tensor_step
from far.trainers.trainer_ltx2_anyflow_pretrain import LTX2_AnyFlow_Pretrain_Trainer
from far.utils.dist_util import reduce_loss
from far.utils.registry import TRAINER_REGISTRY


@TRAINER_REGISTRY.register()
class LTX2_AnyFlow_OnPolicy_Trainer(LTX2_AnyFlow_Pretrain_Trainer):

    config_name = "ltx2_anyflow_onpolicy_trainer.json"

    @register_to_config
    def __init__(
        self,
        transformer_cfg=None,
        real_cfg=None,
        discriminator_cfg=None,
        text_encoder_cfg=None,
        vae_cfg=None,
        scheduler_cfg=None,
        dmd_scheduler_cfg=None,
        rollout_cfg=None,
        dmd_cfg=None,
        flowmap_cfg=None,
        model_profile=None,
        checkpoint_path=None,
        checkpoint=None,
        connector_checkpoint=None,
        vae_checkpoint=None,
        gemma_root=None,
        dtype=torch.float,
        device="cpu",
    ):
        super().__init__(
            transformer_cfg=transformer_cfg,
            text_encoder_cfg=text_encoder_cfg,
            vae_cfg=vae_cfg,
            scheduler_cfg=scheduler_cfg or {},
            flowmap_cfg=flowmap_cfg,
            model_profile=model_profile,
            checkpoint_path=checkpoint_path,
            checkpoint=checkpoint,
            connector_checkpoint=connector_checkpoint,
            vae_checkpoint=vae_checkpoint,
            gemma_root=gemma_root,
            dtype=dtype,
            device=device,
        )

        if real_cfg is not None:
            real_cfg = self._transformer_cfg_with_defaults(real_cfg)
            self.real_score = self._load_ltx_transformer(real_cfg, trainable=False)
            self.real_score.requires_grad_(False)

        if discriminator_cfg is not None:
            discriminator_cfg = self._transformer_cfg_with_defaults(discriminator_cfg)
            self.discriminator = self._load_ltx_transformer(discriminator_cfg, trainable=True)

        if dmd_scheduler_cfg is not None and self.scheduler is None:
            from ltx_core.components.schedulers import LTX2Scheduler

            self.scheduler = LTX2Scheduler()

    def _sync_random_int(self, value, device):
        value = torch.tensor([value], device=device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast(value, src=0)
        return int(value.item())

    def _sync_random_float(self, value, device):
        value = torch.tensor([value], device=device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast(value, src=0)
        return float(value.item())

    def _rollout_attention_mask(self, batch_size, seq_len, metadata, device):
        if not self.flowmap_cfg.get("causal_generation", self.flowmap_cfg.get("causal_training", False)):
            return None
        from far.anyflow.causal_masks import ltx_layout_from_token_counts, to_dense_binary_mask

        token_counts = self._chunk_token_counts(metadata["frames"], metadata["height"], metadata["width"])
        layout = ltx_layout_from_token_counts([], token_counts, False, device=device)
        return to_dense_binary_mask(layout, batch_size, device)

    def training_rollout(self, latents, prompt_embeds, prompt_mask, metadata, num_inference_steps, grad_timestep=None):
        if self.scheduler is None:
            from ltx_core.components.schedulers import LTX2Scheduler

            self.scheduler = LTX2Scheduler()

        clean_video = self.video_patchifier.patchify(latents)
        positions = self._video_positions(latents, metadata)
        attention_mask = self._rollout_attention_mask(clean_video.shape[0], clean_video.shape[1], metadata, clean_video.device)
        sample = torch.randn_like(clean_video)
        sigmas = self.scheduler.execute(num_inference_steps, latent=latents).to(device=clean_video.device, dtype=clean_video.dtype)

        def inference_range(sample, sigma_steps):
            for idx in range(len(sigma_steps) - 1):
                sigma = sigma_steps[idx]
                next_sigma = sigma_steps[idx + 1]
                t = torch.full(
                    (sample.shape[0], sample.shape[1]),
                    sigma,
                    device=sample.device,
                    dtype=sample.dtype,
                )
                if self.config.rollout_cfg.get("use_mean_velocity", True):
                    r = torch.full_like(t, next_sigma)
                else:
                    r = t
                velocity = self.predict_video(sample, t, r, positions, prompt_embeds, prompt_mask, attention_mask)
                sample = tensor_step(sample, velocity, t - r)
            return sample

        if grad_timestep is None:
            return inference_range(sample, sigmas)

        prev_sigmas = sigmas[[0, grad_timestep]]
        current_sigmas = sigmas[grad_timestep : grad_timestep + 2]
        post_sigmas = sigmas[[grad_timestep + 1, -1]]
        sample = inference_range(sample, prev_sigmas)
        sample = inference_range(sample, current_sigmas)
        return inference_range(sample, post_sigmas)

    def _sample_dmd_timestep(self, batch_size, seq_len, device, dtype):
        min_t = self.config.dmd_cfg.get("min_timestep", 0.0)
        max_t = self.config.dmd_cfg.get("max_timestep", 1.0)
        t = torch.rand(batch_size, device=device, dtype=dtype) * (max_t - min_t) + min_t
        return t.view(batch_size, 1).expand(-1, seq_len).contiguous()

    def _compute_kl_grad(self, noisy_latent, pred_video, timesteps, positions, prompt_embeds, prompt_mask, attention_mask, normalization=True):
        fake_velocity = self.predict_video(
            noisy_latent,
            timesteps,
            timesteps,
            positions,
            prompt_embeds,
            prompt_mask,
            attention_mask,
            model=self.discriminator,
        )
        pred_fake_video = tensor_step(noisy_latent, fake_velocity, timesteps)

        real_velocity_cond = self.predict_video(
            noisy_latent,
            timesteps,
            timesteps,
            positions,
            prompt_embeds,
            prompt_mask,
            attention_mask,
            model=self.real_score,
        )
        pred_real_video_cond = tensor_step(noisy_latent, real_velocity_cond, timesteps)

        if self.config.dmd_cfg.get("real_guidance_scale"):
            if self.negative_prompt_embeds is None:
                raise ValueError("real_guidance_scale requires negative_embedding_path or negative_prompt")
            negative_context = self.negative_prompt_embeds.to(device=prompt_embeds.device, dtype=prompt_embeds.dtype)
            negative_context = negative_context.expand(prompt_embeds.shape[0], -1, -1)
            negative_mask = self.negative_prompt_mask
            if negative_mask is not None:
                negative_mask = negative_mask.to(prompt_embeds.device).expand(prompt_embeds.shape[0], -1)
            real_velocity_uncond = self.predict_video(
                noisy_latent,
                timesteps,
                timesteps,
                positions,
                negative_context,
                negative_mask,
                attention_mask,
                model=self.real_score,
            )
            pred_real_video_uncond = tensor_step(noisy_latent, real_velocity_uncond, timesteps)
            pred_real_video = pred_real_video_cond + (
                pred_real_video_cond - pred_real_video_uncond
            ) * self.config.dmd_cfg["real_guidance_scale"]
        else:
            pred_real_video = pred_real_video_cond

        return dmd_kl_grad(pred_fake_video, pred_real_video, pred_video, normalization=normalization)

    def generator_loss(self, latents, prompt_embeds, prompt_mask, metadata):
        self.transformer.train()
        self.real_score.eval()
        self.discriminator.eval()

        sample_step = self._sync_random_int(
            random.choice(self.config.rollout_cfg["num_inference_steps_list"]),
            latents.device,
        )
        grad_timestep = self._sync_random_int(random.randrange(0, sample_step), latents.device)

        pred_video = self.training_rollout(
            latents=latents,
            prompt_embeds=prompt_embeds,
            prompt_mask=prompt_mask,
            metadata=metadata,
            num_inference_steps=sample_step,
            grad_timestep=grad_timestep,
        )

        with torch.no_grad():
            positions = self._video_positions(latents, metadata)
            attention_mask = self._rollout_attention_mask(pred_video.shape[0], pred_video.shape[1], metadata, pred_video.device)
            timesteps = self._sample_dmd_timestep(
                pred_video.shape[0],
                pred_video.shape[1],
                pred_video.device,
                pred_video.dtype,
            )
            noise = torch.randn_like(pred_video)
            noisy_latent = (1 - timesteps.unsqueeze(-1)) * pred_video + timesteps.unsqueeze(-1) * noise
            grad = self._compute_kl_grad(
                noisy_latent=noisy_latent,
                pred_video=pred_video,
                timesteps=timesteps,
                positions=positions,
                prompt_embeds=prompt_embeds,
                prompt_mask=prompt_mask,
                attention_mask=attention_mask,
            )

        return dmd_loss(pred_video, grad, self.config.dmd_cfg["dmd_weight"])

    def discriminator_loss(self, latents, prompt_embeds, prompt_mask, metadata):
        self.transformer.eval()
        self.real_score.eval()
        self.discriminator.train()

        sample_step = self._sync_random_int(
            random.choice(self.config.rollout_cfg["num_inference_steps_list"]),
            latents.device,
        )
        grad_timestep = self._sync_random_int(random.randrange(0, sample_step), latents.device)

        with torch.no_grad():
            pred_video = self.training_rollout(
                latents=latents,
                prompt_embeds=prompt_embeds,
                prompt_mask=prompt_mask,
                metadata=metadata,
                num_inference_steps=sample_step,
                grad_timestep=grad_timestep,
            )

        positions = self._video_positions(latents, metadata)
        attention_mask = self._rollout_attention_mask(pred_video.shape[0], pred_video.shape[1], metadata, pred_video.device)
        timesteps = self._sample_dmd_timestep(pred_video.shape[0], pred_video.shape[1], pred_video.device, pred_video.dtype)
        noise = torch.randn_like(pred_video)
        noisy_latent = (1 - timesteps.unsqueeze(-1)) * pred_video + timesteps.unsqueeze(-1) * noise
        velocity = self.predict_video(
            noisy_latent,
            timesteps,
            timesteps,
            positions,
            prompt_embeds,
            prompt_mask,
            attention_mask,
            model=self.discriminator,
        )
        target = noise - pred_video
        return (velocity.float() - target.float()).pow(2).mean()

    def train_step(self, batch, iters=-1, train_generator=True):
        latents = self.extract_latents(batch)
        metadata = self._latent_metadata(batch, latents)
        prompt_embeds, prompt_mask = self.prepare_context(batch)

        dmd_batch_size = self.config.dmd_cfg["dmd_batch_size"]
        dmd_latents = latents[:dmd_batch_size]
        dmd_prompts = prompt_embeds[:dmd_batch_size]
        dmd_mask = prompt_mask[:dmd_batch_size] if prompt_mask is not None else None

        if train_generator:
            loss_dict = {}
            generator_loss = self.generator_loss(dmd_latents, dmd_prompts, dmd_mask, metadata)
            generator_loss.backward()
            loss_dict["generator_loss"] = float(reduce_loss(generator_loss))

            if self.config.dmd_cfg.get("cotrain_forward_kl", True):
                loss_dict.update(self.pixel_loss(latents, prompt_embeds, prompt_mask, metadata, iters))
            return loss_dict

        discriminator_loss = self.discriminator_loss(dmd_latents, dmd_prompts, dmd_mask, metadata)
        discriminator_loss.backward()
        return {"discriminator_loss": float(reduce_loss(discriminator_loss))}
