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
import sys
from pathlib import Path

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from einops import rearrange
from peft import LoraConfig, get_peft_model

from far.anyflow.causal_masks import ltx_layout_from_token_counts, to_dense_binary_mask
from far.anyflow.ops import (
    apply_diffusion_consistency_rows,
    central_difference,
    rescale_diffusion_consistency_loss,
    sample_endpoint_pair,
    target_with_derivative,
)
from far.utils.dist_util import fsdp2_wrap, reduce_loss
from far.utils.ema_util import ShardEMA
from far.utils.logger_util import get_logger
from far.utils.lora_util import filter_learnable_module
from far.utils.registry import TRAINER_REGISTRY


def _ensure_ltx_paths():
    repo_root = Path(__file__).resolve().parents[2]
    for rel_path in (
        "ltx-2-internal/packages/ltx-core/src",
        "ltx-2-internal/packages/ltx-trainer/src",
        "ltx-2-internal/packages/ltx-pipelines/src",
    ):
        path = str(repo_root / rel_path)
        if path not in sys.path:
            sys.path.insert(0, path)


def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    return cfg.get(key, default)


def _cfg_copy(cfg):
    return dict(cfg or {})


def _model_path(cfg):
    for key in ("model_path", "model_name", "checkpoint_path", "checkpoint", "pretrained_model_name_or_path"):
        if cfg is not None and cfg.get(key) is not None:
            return cfg[key]
    raise ValueError(
        "LTX2 trainer requires a transformer checkpoint path in "
        "model_path/model_name/checkpoint_path/checkpoint"
    )


def _load_ltx_profile_paths(model_profile):
    if model_profile is None:
        return {}
    try:
        from ltx_causal.model_profile import load_profile
    except ModuleNotFoundError as exc:
        if exc.name != "ltx_causal":
            raise
        return {}

    profile = load_profile(str(model_profile))
    return {
        "checkpoint_path": str(profile.paths.checkpoint_path),
        "connector_checkpoint": str(profile.paths.connector_checkpoint),
        "vae_checkpoint": str(profile.paths.vae_checkpoint),
        "gemma_root": str(profile.paths.gemma_root),
    }


def _first_path(*paths):
    for path in paths:
        if path is not None:
            return path
    return None


@TRAINER_REGISTRY.register()
class LTX2_AnyFlow_Pretrain_Trainer(nn.Module, ConfigMixin):

    config_name = "ltx2_anyflow_pretrain_trainer.json"

    @register_to_config
    def __init__(
        self,
        transformer_cfg=None,
        text_encoder_cfg=None,
        vae_cfg=None,
        scheduler_cfg=None,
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
        super().__init__()
        _ensure_ltx_paths()

        self.device = torch.device(device)
        self.dtype = dtype
        self.flowmap_cfg = flowmap_cfg or {}
        profile_paths = _load_ltx_profile_paths(model_profile)
        self.ltx_checkpoint_path = _first_path(checkpoint_path, checkpoint, profile_paths.get("checkpoint_path"))
        self.ltx_connector_checkpoint = _first_path(
            connector_checkpoint,
            profile_paths.get("connector_checkpoint"),
            self.ltx_checkpoint_path,
        )
        self.ltx_vae_checkpoint = _first_path(
            vae_checkpoint,
            profile_paths.get("vae_checkpoint"),
            self.ltx_checkpoint_path,
        )
        self.ltx_gemma_root = _first_path(gemma_root, profile_paths.get("gemma_root"))
        self.transformer_cfg = self._transformer_cfg_with_defaults(transformer_cfg)
        self.text_encoder_cfg = self._text_encoder_cfg_with_defaults(text_encoder_cfg)
        self.vae_cfg = self._vae_cfg_with_defaults(vae_cfg)
        self.text_encoder = None
        self.embeddings_processor = None
        self.negative_prompt_embeds = None
        self.negative_prompt_mask = None
        self.vae = None
        self.vae_decoder = None
        self.scheduler = None

        from ltx_core.components.patchifiers import VideoLatentPatchifier, get_pixel_coords
        from ltx_core.types import VIDEO_SCALE_FACTORS

        self.video_patchifier = VideoLatentPatchifier(patch_size=self.transformer_cfg.get("patch_size", 1))
        self.get_pixel_coords = get_pixel_coords
        self.video_scale_factors = VIDEO_SCALE_FACTORS

        if transformer_cfg is not None or self.ltx_checkpoint_path is not None:
            self.transformer = self._load_ltx_transformer(self.transformer_cfg, trainable=True)

        if text_encoder_cfg is not None:
            self._load_text_components(self.text_encoder_cfg)

        if vae_cfg is not None:
            self._load_video_vae(self.vae_cfg)

        if scheduler_cfg is not None:
            from ltx_core.components.schedulers import LTX2Scheduler

            self.scheduler = LTX2Scheduler()

    def _transformer_cfg_with_defaults(self, cfg):
        cfg = _cfg_copy(cfg)
        if self.ltx_checkpoint_path is not None and not any(
            cfg.get(key) is not None
            for key in ("model_path", "model_name", "checkpoint_path", "checkpoint", "pretrained_model_name_or_path")
        ):
            cfg["checkpoint_path"] = self.ltx_checkpoint_path
        return cfg

    def _text_encoder_cfg_with_defaults(self, cfg):
        cfg = _cfg_copy(cfg)
        if self.ltx_connector_checkpoint is not None and cfg.get("embeddings_processor_path") is None:
            cfg["embeddings_processor_path"] = self.ltx_connector_checkpoint
        if self.ltx_gemma_root is not None and cfg.get("text_encoder_path") is None and cfg.get("model_path") is None:
            cfg["text_encoder_path"] = self.ltx_gemma_root
        return cfg

    def _vae_cfg_with_defaults(self, cfg):
        cfg = _cfg_copy(cfg)
        if self.ltx_vae_checkpoint is not None and not any(
            cfg.get(key) is not None for key in ("model_path", "checkpoint_path", "checkpoint", "vae_checkpoint")
        ):
            cfg["checkpoint_path"] = self.ltx_vae_checkpoint
        return cfg

    def _load_ltx_transformer(self, model_cfg, trainable):
        from ltx_trainer.model_loader import load_transformer

        model = load_transformer(_model_path(model_cfg), device=self.device, dtype=self.dtype)
        model.setup_flowmap_model(
            deltatime_type=self.flowmap_cfg.get("deltatime_type", "r"),
            gate_value=self.flowmap_cfg.get("gate_value", 1.0),
        )

        if "lora_config" in model_cfg:
            lora_cfg = model_cfg["lora_config"]
            target_modules = lora_cfg.get("target_modules")
            if target_modules is None:
                target_modules = filter_learnable_module(model, lora_cfg["target_module_name"])
            lora_config = LoraConfig(
                r=lora_cfg["lora_rank"],
                lora_alpha=lora_cfg["lora_alpha"],
                target_modules=target_modules,
                lora_dropout=lora_cfg.get("lora_dropout", 0.0),
                bias="none",
            )
            model = get_peft_model(model, lora_config, adapter_name=lora_cfg.get("adapter_name", "real"))
            self._set_flowmap_trainable(model)

        if "pretrained_path" in model_cfg:
            state_dict = torch.load(model_cfg["pretrained_path"], map_location="cpu", weights_only=True)
            if "pretrained_weight" in model_cfg:
                state_dict = state_dict[model_cfg["pretrained_weight"]]
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            get_logger().info(
                f"Loaded LTX2 weight from {model_cfg['pretrained_path']}, "
                f"missing_keys: {missing_keys}, unexpected_keys: {unexpected_keys}"
            )

        if "param_names_to_optimize" in model_cfg:
            self.set_params_to_optimize(model, model_cfg["param_names_to_optimize"])
        elif not trainable:
            model.requires_grad_(False)

        if trainable and model_cfg.get("enable_gradient_checkpoint", False):
            base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
            base_model.set_gradient_checkpointing(True)

        if model_cfg.get("fsdp", True):
            model = fsdp2_wrap(
                model,
                transformer_block_clsname=model_cfg.get("transformer_block_clsname", "BasicAVTransformerBlock"),
            )
        return model

    def _set_flowmap_trainable(self, model):
        base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
        flowmap = getattr(base_model, "flowmap_adaln_single", None)
        if flowmap is not None:
            flowmap.requires_grad_(True)

    def _load_text_components(self, text_encoder_cfg):
        from ltx_trainer.model_loader import load_embeddings_processor, load_text_encoder

        checkpoint_path = text_encoder_cfg.get("embeddings_processor_path")
        if checkpoint_path is None:
            checkpoint_path = _model_path(self.transformer_cfg)
        self.embeddings_processor = load_embeddings_processor(checkpoint_path, device=self.device, dtype=self.dtype)
        self.embeddings_processor.requires_grad_(False)
        self.embeddings_processor.eval()

        text_encoder_path = (
            text_encoder_cfg.get("text_encoder_path")
            or text_encoder_cfg.get("gemma_root")
            or text_encoder_cfg.get("model_path")
        )
        if text_encoder_path is not None:
            self.text_encoder = load_text_encoder(
                text_encoder_path,
                device=self.device,
                dtype=text_encoder_cfg.get("dtype", self.dtype),
                load_in_8bit=text_encoder_cfg.get("load_in_8bit", False),
            )
            self.text_encoder.requires_grad_(False)
            self.text_encoder.eval()

        if "negative_embedding_path" in text_encoder_cfg:
            negative = torch.load(text_encoder_cfg["negative_embedding_path"], map_location="cpu", weights_only=False)
            self.negative_prompt_embeds = negative["video_prompt_embeds"].to(device=self.device, dtype=self.dtype)
            self.negative_prompt_mask = negative.get("prompt_attention_mask")
            if self.negative_prompt_mask is not None:
                self.negative_prompt_mask = self.negative_prompt_mask.to(device=self.device)
        elif text_encoder_cfg.get("negative_prompt") is not None and self.text_encoder is not None:
            self.negative_prompt_embeds, self.negative_prompt_mask = self._encode_prompts(
                [text_encoder_cfg["negative_prompt"]]
            )

    def _load_video_vae(self, vae_cfg):
        from ltx_trainer.model_loader import load_video_vae_decoder, load_video_vae_encoder

        checkpoint_path = (
            vae_cfg.get("model_path")
            or vae_cfg.get("vae_checkpoint")
            or vae_cfg.get("checkpoint_path")
            or vae_cfg.get("checkpoint")
            or _model_path(self.transformer_cfg)
        )
        self.vae = load_video_vae_encoder(checkpoint_path, device=self.device, dtype=self.dtype)
        self.vae.requires_grad_(False)
        self.vae.eval()

        if vae_cfg.get("load_decoder", False):
            self.vae_decoder = load_video_vae_decoder(checkpoint_path, device=self.device, dtype=self.dtype)
            self.vae_decoder.requires_grad_(False)
            self.vae_decoder.eval()

    def set_params_to_optimize(self, model, param_names_to_optimize):

        def should_train(name):
            return any(keyword in name for keyword in param_names_to_optimize)

        params_to_optimize = []
        params_to_fix = []

        for name, param in model.named_parameters():
            if should_train(name):
                param.requires_grad = True
                params_to_optimize.append(param)
                get_logger().info(f"optimizer params: {name}")
            else:
                param.requires_grad = False
                params_to_fix.append(param)
                get_logger().info(f"fix params: {name}")

        get_logger().info(f"#Trained Parameters: {sum(p.numel() for p in params_to_optimize) / 1e6} M")
        get_logger().info(f"#Fixed Parameters: {sum(p.numel() for p in params_to_fix) / 1e6} M")

    def set_ema_model(self, ema_decay, ema_warmup_step=0):
        if ema_decay is not None:
            self.ema = ShardEMA(self.transformer, decay=ema_decay, warmup_steps=ema_warmup_step)
            get_logger().info(f"enable EMA training with decay {ema_decay}, warmup_steps: {ema_warmup_step}")

    @torch.no_grad()
    def encode_latents(self, videos):
        if self.vae is None:
            raise ValueError("pixel_values were provided but no LTX video VAE encoder was configured")

        if videos.ndim != 5:
            raise ValueError(f"Expected pixel_values to have 5 dimensions, got {videos.shape}")
        if videos.shape[1] != 3:
            videos = rearrange(videos, "b f c h w -> b c f h w")

        return self.vae(videos.to(device=self.device, dtype=self.dtype))

    def extract_latents(self, batch):
        if "latents" in batch:
            latents = batch["latents"]
            if isinstance(latents, dict):
                latents = latents["latents"]
            return latents.to(device=self.device, dtype=self.dtype)
        return self.encode_latents(batch["pixel_values"].to(device=self.device, dtype=self.dtype))

    def _latent_metadata(self, batch, latents):
        batch_latents = batch.get("latents")
        if isinstance(batch_latents, dict):
            fps = batch_latents.get("fps")
            fps = fps[0].item() if fps is not None else self.flowmap_cfg.get("fps", 24)
            return {
                "frames": int(batch_latents.get("num_frames", latents.new_tensor([latents.shape[2]]))[0].item()),
                "height": int(batch_latents.get("height", latents.new_tensor([latents.shape[3]]))[0].item()),
                "width": int(batch_latents.get("width", latents.new_tensor([latents.shape[4]]))[0].item()),
                "fps": fps,
            }
        return {"frames": latents.shape[2], "height": latents.shape[3], "width": latents.shape[4], "fps": self.flowmap_cfg.get("fps", 24)}

    def _video_positions(self, latents, metadata):
        from ltx_core.types import VideoLatentShape

        latent_shape = VideoLatentShape(
            batch=latents.shape[0],
            channels=latents.shape[1],
            frames=metadata["frames"],
            height=metadata["height"],
            width=metadata["width"],
        )
        latent_coords = self.video_patchifier.get_patch_grid_bounds(latent_shape, device=latents.device)
        positions = self.get_pixel_coords(latent_coords, scale_factors=self.video_scale_factors, causal_fix=True)
        positions = positions.to(dtype=latents.dtype)
        positions[:, 0, ...] = positions[:, 0, ...] / metadata["fps"]
        return positions

    @torch.no_grad()
    def _encode_prompts(self, prompts):
        if self.text_encoder is None or self.embeddings_processor is None:
            raise ValueError("Raw prompts require text_encoder_cfg with Gemma and embeddings processor paths")

        if isinstance(prompts, str):
            prompts = [prompts]

        prompt_embeds = []
        prompt_masks = []
        for prompt in prompts:
            hidden_states, attention_mask = self.text_encoder.encode(prompt)
            processed = self.embeddings_processor.process_hidden_states(hidden_states, attention_mask)
            prompt_embeds.append(processed.video_encoding.to(device=self.device, dtype=self.dtype))
            prompt_masks.append(processed.attention_mask.to(device=self.device))
        return torch.cat(prompt_embeds, dim=0), torch.cat(prompt_masks, dim=0)

    def _process_conditions(self, conditions):
        has_audio_connector = (
            self.embeddings_processor is not None
            and getattr(self.embeddings_processor, "audio_connector", None) is not None
        )
        if "video_prompt_embeds" in conditions:
            video_features = conditions["video_prompt_embeds"].to(device=self.device, dtype=self.dtype)
            audio_features = conditions.get("audio_prompt_embeds") if has_audio_connector else None
        else:
            video_features = conditions["prompt_embeds"].to(device=self.device, dtype=self.dtype)
            audio_features = conditions.get("audio_prompt_embeds", conditions.get("prompt_embeds")) if has_audio_connector else None

        if audio_features is not None:
            audio_features = audio_features.to(device=self.device, dtype=self.dtype)

        mask = conditions.get("prompt_attention_mask")
        if mask is None:
            return video_features, None

        mask = mask.to(device=self.device)
        if conditions.get("processed", False) or self.embeddings_processor is None:
            return video_features, mask

        from ltx_core.text_encoders.gemma import convert_to_additive_mask

        if audio_features is None and has_audio_connector:
            audio_features = video_features
        additive_mask = convert_to_additive_mask(mask, video_features.dtype)
        video_embeds, _, attention_mask = self.embeddings_processor.create_embeddings(
            video_features,
            audio_features,
            additive_mask,
        )
        return video_embeds.to(dtype=self.dtype), attention_mask

    def prepare_context(self, batch):
        if "conditions" in batch:
            return self._process_conditions(batch["conditions"])
        if "prompt_embeds" in batch:
            prompt_embeds = batch["prompt_embeds"].to(device=self.device, dtype=self.dtype)
            prompt_mask = batch.get("prompt_attention_mask")
            return prompt_embeds, prompt_mask.to(device=self.device) if prompt_mask is not None else None
        return self._encode_prompts(batch["prompts"])

    def _apply_text_dropout(self, prompt_embeds, prompt_mask):
        drop_text_ratio = _cfg_get(self.text_encoder_cfg, "drop_text_ratio", 0.0)
        if drop_text_ratio <= 0:
            return prompt_embeds, prompt_mask
        if self.negative_prompt_embeds is None:
            raise ValueError("drop_text_ratio requires negative_embedding_path or negative_prompt")

        mask = torch.rand(prompt_embeds.shape[0], device=prompt_embeds.device) < drop_text_ratio
        prompt_embeds = prompt_embeds.clone()
        prompt_embeds[mask] = self.negative_prompt_embeds.to(prompt_embeds)[0]
        if prompt_mask is not None and self.negative_prompt_mask is not None:
            prompt_mask = prompt_mask.clone()
            prompt_mask[mask] = self.negative_prompt_mask.to(prompt_mask.device)[0]
        return prompt_embeds, prompt_mask

    def sample_timestep(self, batch_size, dtype, device):
        t, r = sample_endpoint_pair(batch_size, dtype=dtype, device=device)
        endpoints = apply_diffusion_consistency_rows(
            t,
            r,
            self.flowmap_cfg["diffusion_ratio"],
            self.flowmap_cfg["consistency_ratio"],
        )
        return endpoints.t, endpoints.r, endpoints.is_diffusion

    def _first_frame_conditioning_mask(self, batch_size, seq_len, height, width, device):
        probability = self.flowmap_cfg.get("first_frame_conditioning_p", self.transformer_cfg.get("i2v_prob", 0.0))
        conditioning_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
        if probability <= 0 or height * width >= seq_len:
            return conditioning_mask

        per_sample = torch.rand(batch_size, device=device) < probability
        conditioning_mask[per_sample, : height * width] = True
        return conditioning_mask

    def _chunk_token_counts(self, num_frames, height, width):
        chunk_partition = self.flowmap_cfg.get("chunk_partition")
        if chunk_partition is None:
            chunk_partition = [1] * num_frames
        if sum(chunk_partition) != num_frames:
            raise ValueError(f"LTX chunk_partition must sum to latent frames {num_frames}, got {chunk_partition}")
        return [int(chunk_len) * height * width for chunk_len in chunk_partition]

    def _build_training_sequence(self, noisy_video, clean_video, t, r, positions, metadata):
        use_causal_mask = self.flowmap_cfg.get("causal_training", False)
        use_clean_teacher = self.flowmap_cfg.get("clean_teacher_forcing", use_causal_mask)

        if not use_clean_teacher:
            attention_mask = None
            if use_causal_mask:
                token_counts = self._chunk_token_counts(metadata["frames"], metadata["height"], metadata["width"])
                layout = ltx_layout_from_token_counts([], token_counts, False, device=noisy_video.device)
                attention_mask = to_dense_binary_mask(layout, noisy_video.shape[0], noisy_video.device)
            return noisy_video, t, r, positions, attention_mask, noisy_video.shape[1]

        token_counts = self._chunk_token_counts(metadata["frames"], metadata["height"], metadata["width"])
        layout = ltx_layout_from_token_counts([], token_counts, True, device=noisy_video.device)
        attention_mask = to_dense_binary_mask(layout, noisy_video.shape[0], noisy_video.device)
        zero_t = torch.zeros_like(t)
        return (
            torch.cat([noisy_video, clean_video], dim=1),
            torch.cat([t, zero_t], dim=1),
            torch.cat([r, zero_t], dim=1),
            torch.cat([positions, positions], dim=2),
            attention_mask,
            noisy_video.shape[1],
        )

    def predict_video(self, latent, t, r, positions, prompt_embeds, prompt_mask, attention_mask=None, model=None):
        from ltx_core.model.transformer.modality import Modality

        model = model or self.transformer
        sigma = t.max(dim=1).values
        video = Modality(
            enabled=True,
            latent=latent,
            sigma=sigma,
            timesteps=t,
            r_timesteps=r,
            positions=positions,
            context=prompt_embeds,
            context_mask=prompt_mask,
            attention_mask=attention_mask,
        )
        video_pred, _ = model(video=video, audio=None, perturbations=None)
        return video_pred

    @torch.no_grad()
    def compute_central_difference(
        self,
        sequence,
        clean_velocity,
        t,
        r,
        positions,
        prompt_embeds,
        prompt_mask,
        attention_mask,
        guidance,
    ):
        active_tokens = clean_velocity.flatten(2).abs().sum(dim=-1) > 0

        def forward_fn(sample, t_eps, r_eps):
            t_eps = torch.where(active_tokens, t_eps, t)
            r_eps = torch.where(active_tokens, r_eps, r)
            return self.predict_video(
                sample,
                t_eps,
                r_eps,
                positions,
                prompt_embeds,
                prompt_mask,
                attention_mask,
            )

        epsilon = self.flowmap_cfg["epsilon"]
        return central_difference(
            forward_fn,
            sequence,
            clean_velocity,
            t,
            r,
            eps=epsilon,
            sample_eps_scale=self.flowmap_cfg.get("sample_eps_scale", epsilon),
            guidance=guidance,
        )

    def pixel_loss(self, latents, prompt_embeds, prompt_mask, metadata, iters):
        self.transformer.train()
        prompt_embeds, prompt_mask = self._apply_text_dropout(prompt_embeds, prompt_mask)
        bidirection_loss = self.train_bidirection(latents, prompt_embeds, prompt_mask, metadata, iters)
        bidirection_loss.backward()
        return {"bidirection_loss": float(reduce_loss(bidirection_loss))}

    def train_bidirection(self, latents, prompt_embeds, prompt_mask, metadata, iters):
        batch_size = latents.shape[0]
        clean_video = self.video_patchifier.patchify(latents)
        positions = self._video_positions(latents, metadata)
        noise = torch.randn_like(clean_video)

        t, r, is_diffusion = self.sample_timestep(batch_size, dtype=self.dtype, device=clean_video.device)
        t = t.view(batch_size, 1).expand(-1, clean_video.shape[1]).contiguous()
        r = r.view(batch_size, 1).expand(-1, clean_video.shape[1]).contiguous()

        loss_mask = torch.ones(batch_size, clean_video.shape[1], dtype=torch.bool, device=clean_video.device)
        conditioning_mask = self._first_frame_conditioning_mask(
            batch_size,
            clean_video.shape[1],
            metadata["height"],
            metadata["width"],
            clean_video.device,
        )
        loss_mask = loss_mask & ~conditioning_mask
        t = torch.where(conditioning_mask, torch.zeros_like(t), t)
        r = torch.where(conditioning_mask, torch.zeros_like(r), r)

        noisy_video = (1 - t.unsqueeze(-1)) * clean_video + t.unsqueeze(-1) * noise
        noisy_video = torch.where(conditioning_mask.unsqueeze(-1), clean_video, noisy_video)

        sequence, sequence_t, sequence_r, positions, attention_mask, output_seq_len = self._build_training_sequence(
            noisy_video,
            clean_video,
            t,
            r,
            positions,
            metadata,
        )
        sequence_velocity = torch.cat([noise - clean_video, torch.zeros_like(clean_video)], dim=1)
        if sequence.shape[1] == clean_video.shape[1]:
            sequence_velocity = noise - clean_video

        velocity_pred = self.predict_video(
            sequence,
            sequence_t,
            sequence_r,
            positions,
            prompt_embeds,
            prompt_mask,
            attention_mask,
        )[:, :output_seq_len]
        target = noise - clean_video

        if _cfg_get(self.text_encoder_cfg, "fuse_guidance_scale") is not None:
            guidance = self.text_encoder_cfg["fuse_guidance_scale"]
            if self.negative_prompt_embeds is None:
                raise ValueError("fuse_guidance_scale requires negative_embedding_path or negative_prompt")
            negative_context = self.negative_prompt_embeds.to(device=prompt_embeds.device, dtype=prompt_embeds.dtype)
            negative_context = negative_context.expand(prompt_embeds.shape[0], -1, -1)
            negative_mask = self.negative_prompt_mask
            if negative_mask is not None:
                negative_mask = negative_mask.to(prompt_embeds.device).expand(prompt_embeds.shape[0], -1)
            with torch.no_grad():
                velocity_uncond = self.predict_video(
                    sequence,
                    sequence_t,
                    sequence_r,
                    positions,
                    negative_context,
                    negative_mask,
                    attention_mask,
                )[:, :output_seq_len]
            velocity_pred = (velocity_pred - (1 - guidance) * velocity_uncond) / guidance
        else:
            guidance = 1.0

        dF_dt = self.compute_central_difference(
            sequence,
            sequence_velocity,
            sequence_t,
            sequence_r,
            positions,
            prompt_embeds,
            prompt_mask,
            attention_mask,
            guidance,
        )[:, :output_seq_len]
        target = target_with_derivative(target, t - r, dF_dt)

        loss = (velocity_pred.float() - target.float()).pow(2)
        loss = loss * loss_mask.unsqueeze(-1)
        denom = (loss_mask.sum(dim=1) * loss.shape[-1]).clamp(min=1)
        loss = loss.sum(dim=(1, 2)) / denom
        loss = rescale_diffusion_consistency_loss(loss, is_diffusion)
        return loss.mean()

    def train_step(self, batch, iters=-1, train_generator=True):
        latents = self.extract_latents(batch)
        metadata = self._latent_metadata(batch, latents)
        prompt_embeds, prompt_mask = self.prepare_context(batch)
        return self.pixel_loss(latents, prompt_embeds, prompt_mask, metadata, iters)

    def sample(self, val_dataloader, cfg, global_step=0):
        get_logger().info("LTX2 AnyFlow validation sampling is not wired into the FAR validation pipelines.")

    def validate(self, val_dataloader, cfg, global_step=0):
        get_logger().info("LTX2 AnyFlow validation is not wired into the FAR metric pipelines.")

    def validate_i2v(self, val_dataloader, cfg, global_step=0):
        get_logger().info("LTX2 AnyFlow i2v validation is not wired into the FAR metric pipelines.")

    def eval_performance(self, cfg, global_step=0):
        return {}

    def eval_i2v_performance(self, cfg, global_step=0):
        return {}
