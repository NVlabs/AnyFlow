# AnyFlow + LTX2 Required Implementation Plan

## Code Read Conclusion

AnyFlow support belongs in the existing AnyFlow trainer/model seams, not in a
new framework layer.

The current `far/main.py` outer loop already supports new trainer classes. It
requires the trainer object to expose:

```text
train_step(batch, iters, train_generator)
sample(...)
transformer.parameters()
discriminator.parameters() for DMD
set_ema_model(...)
ema.step(...), ema.state_dict(), ema.load_state_dict(...)
```

Therefore LTX support must conform to this contract by naming the LTX velocity
model `self.transformer` and the LTX DMD discriminator `self.discriminator`.
Do not add a runtime protocol and do not rewrite logging, optimizer setup,
checkpointing, or EMA.

The required LTX work is in these places:

```text
LTX transformer time conditioning:
  ltx-2-internal/packages/ltx-core/src/ltx_core/model/transformer/modality.py
  ltx-2-internal/packages/ltx-core/src/ltx_core/model/transformer/transformer_args.py
  ltx-2-internal/packages/ltx-core/src/ltx_core/model/transformer/model.py
  ltx-2-internal/packages/ltx-core/src/ltx_core/model/transformer/model_configurator.py
  ltx-2-internal/packages/ltx-core/src/ltx_core/multigpu/transformer/sequence_parallel.py
  ltx-2-internal/packages/ltx-core/src/ltx_core/modality_tiling.py

Shared AnyFlow math and masks:
  far/anyflow/__init__.py
  far/anyflow/ops.py
  far/anyflow/causal_masks.py
  far/models/transformer_far_wan_model.py

Wan duplicate removal:
  far/trainers/trainer_wan_anyflow_pretrain.py
  far/trainers/trainer_far_wan_anyflow_pretrain.py
  far/trainers/trainer_wan_anyflow_onpolicy.py
  far/trainers/trainer_far_wan_anyflow_onpolicy.py

LTX AnyFlow trainers:
  far/trainers/trainer_ltx2_anyflow_pretrain.py
  far/trainers/trainer_ltx2_anyflow_onpolicy.py
```

No new LTX pipeline is required for training. The LTX trainer implements
`sample` by using the existing LTX validation/sampler primitives. DMD rollout
lives in the LTX on-policy trainer because `far/main.py` calls the trainer, not
a pipeline.

## Required Patch

### 1. LTX FlowMap Time Conditioning

Modify `ltx_core.model.transformer.Modality`:

```python
@dataclass(frozen=True)
class Modality:
    ...
    timesteps: torch.Tensor
    r_timesteps: torch.Tensor | None = None
```

`Modality.split` already handles tensors and `None`; no custom split logic is
needed.

Modify `TransformerArgsPreprocessor`:

- Accept `flowmap_adaln`, `flowmap_deltatime_type`, and `flowmap_gate_value`.
- Preserve current `_prepare_timestep(modality.timesteps, self.adaln, ...)`.
- Add `_prepare_flowmap_delta(modality.timesteps, modality.r_timesteps)`.
- Add the gated flowmap embedding to both outputs used by LTX:
  `timesteps` for transformer blocks and `embedded_timestep` for output
  projection.
- Preserve native LTX behavior with `r_timesteps is None`.

Do not change `timestep_embedding.py`. LTX uses `AdaLayerNormSingle` for the
transformer timestep path; the flowmap projection belongs beside the existing
AdaLN modules in `model.py`.

Modify `LTXModel`:

- Add constructor config:
  `flowmap_enabled`, `flowmap_deltatime_type`, `flowmap_gate_value`.
- In `_init_video`, create `self.flowmap_adaln_single` when flowmap is enabled.
- In `_init_preprocessors`, pass `flowmap_adaln_single` into the video
  preprocessor.
- Leave `forward` structurally unchanged. It already accepts `Modality` and
  returns raw velocity.
- Do not use `X0Model` for AnyFlow training.

Modify `model_configurator.py`:

- Read the three flowmap config fields and pass them to `LTXModel`.

Modify sequence utilities:

- `sequence_parallel.pad_modality_for_uniform_sharding`: pad `r_timesteps` when
  present.
- `sequence_parallel.tile_modality_for_rank`: tile `r_timesteps` when present.
- `modality_tiling.tile_modality`: tile `r_timesteps` when present.

Budget: `+130 / -0`.

### 2. Shared AnyFlow Ops

Add `far/anyflow/ops.py`.

This file contains small tensor functions, not trainer classes:

```python
@dataclass
class EndpointBatch:
    t: torch.Tensor
    r: torch.Tensor
    is_diffusion: torch.Tensor

def sample_endpoint_pair(batch_size, *, device, dtype) -> tuple[torch.Tensor, torch.Tensor]: ...
def apply_diffusion_consistency_rows(t, r, diffusion_ratio, consistency_ratio) -> EndpointBatch: ...
def central_difference(forward_fn, sample, base_velocity, endpoints, eps, scale) -> torch.Tensor: ...
def target_with_derivative(base_velocity, delta_t, dF_dt) -> torch.Tensor: ...
def rescale_diffusion_consistency_loss(loss, is_diffusion) -> torch.Tensor: ...
def tensor_step(sample, velocity, delta_t) -> torch.Tensor: ...
```

Wan passes already-shifted/scaled `t`, `r`, and `delta_t = (t-r)/1000`.
LTX passes normalized sigma `t`, `r`, and `delta_t = t-r`.

Modify Wan pretrain trainers:

- Replace local `sample_timestep` row-policy body with `ops.py`.
- Replace local central-difference arithmetic with `ops.py`.
- Replace local target formula and diffusion/consistency rescale with `ops.py`.
- Keep Wan loading, UMT5, VAE, LoRA, FSDP, validation, and public class names.

Budget: `+120 / -120`.

### 3. Shared Causal Mask Predicate

Add `far/anyflow/causal_masks.py`.

Required shared semantics come from
`FAR_Wan_Transformer3DModel._build_causal_mask`:

```text
token order:
  context tokens -> noisy target tokens -> clean teacher tokens -> padding

base rule:
  query chunk >= key chunk

clean teacher present:
  clean query cannot attend noisy key
  noisy query attends noisy key only in the same chunk
  noisy query cannot attend same-chunk clean teacher key
```

Functions:

```python
@dataclass
class CausalTokenLayout:
    real_seq_len: int
    padded_seq_len: int
    chunk_id: torch.Tensor
    region: torch.Tensor
    output_token_mask: torch.Tensor

def causal_allowed(layout, q_idx, k_idx) -> torch.Tensor: ...
def wan_layout_from_far_cfg(far_cfg, clean_hidden_states) -> CausalTokenLayout: ...
def ltx_layout_from_token_counts(context_counts, target_counts, clean_teacher) -> CausalTokenLayout: ...
def to_flex_block_mask(layout, device) -> BlockMask: ...
def to_dense_binary_mask(layout, batch_size, device) -> torch.Tensor: ...
```

Modify `FAR_Wan_Transformer3DModel._build_causal_mask`:

- Build `CausalTokenLayout` from `far_cfg`.
- Materialize FlexAttention mask through `to_flex_block_mask`.
- Keep the method signature unchanged.

LTX causal training uses `to_dense_binary_mask(...)` as
`Modality.attention_mask`.

Budget: `+150 / -80`.

### 4. LTX AnyFlow Pretrain Trainer

Add `far/trainers/trainer_ltx2_anyflow_pretrain.py`.

The class conforms to `far/main.py` directly:

```python
@TRAINER_REGISTRY.register()
class LTX2_AnyFlow_Pretrain_Trainer(nn.Module, ConfigMixin):
    self.transformer = loaded LTX velocity model

    def set_ema_model(...): ...
    def encode_text_embedding(...): ...
    def extract_latents(...): ...
    def train_bidirection(...): ...
    def train_causal(...): ...
    def train_step(...): ...
    def sample(...): ...
```

Use existing LTX primitives:

- `ltx_trainer.model_loader.load_transformer`
- `ltx_trainer.model_loader.load_video_vae_encoder`
- `ltx_trainer.model_loader.load_text_encoder`
- `ltx_trainer.model_loader.load_embeddings_processor`
- `ltx_core.components.patchifiers.VideoLatentPatchifier`
- `ltx_trainer.training_strategies.base_strategy._create_per_token_timesteps`
- LTX position generation logic from the existing training strategies

Input batch handling:

- Accept existing AnyFlow batch keys: `latents`, `pixel_values`, `prompts`.
- Accept LTX precomputed batch keys: `latents`, `conditions`.
- Keep raw video VAE encoding local to the LTX trainer.
- Keep Gemma prompt encoding local to the LTX trainer.

Bidirectional pretrain:

- Patchify clean LTX latents.
- Sample `t`, `r` with `ops.py` row policy.
- Noise with `(1 - t) * clean + t * noise`.
- Build `Modality(timesteps=t, r_timesteps=r)`.
- Call `self.transformer(video=modality, audio=None, perturbations=None)`.
- Compute central difference with `ops.py`.
- Compute AnyFlow target with `ops.py`.
- Loss only on denoised target tokens.

Causal pretrain:

- Build context/noisy/clean-teacher token sequence in LTX token space.
- Use shared `ltx_layout_from_token_counts` and `to_dense_binary_mask`.
- Set context and clean-teacher `timesteps/r_timesteps` to zero.
- Set noisy target `timesteps/r_timesteps` to endpoint sigmas.
- Drop context and clean-teacher predictions before loss.

Budget: `+360 / -0`.

### 5. DMD / On-Policy

DMD is required.

Add `far/trainers/trainer_ltx2_anyflow_onpolicy.py`.

The class inherits the LTX pretrain trainer and conforms to `far/main.py`:

```python
@TRAINER_REGISTRY.register()
class LTX2_AnyFlow_OnPolicy_Trainer(LTX2_AnyFlow_Pretrain_Trainer):
    self.transformer = generator velocity model
    self.real_score = frozen real-score velocity model
    self.discriminator = trainable discriminator velocity model

    def _compute_kl_grad(...): ...
    def generator_loss(...): ...
    def discriminator_loss(...): ...
    def train_step(...): ...
```

Add DMD helper functions to `far/anyflow/ops.py`:

```python
def dmd_kl_grad(fake_x0, real_x0, pred_video, normalization=True) -> torch.Tensor: ...
def dmd_loss(pred_video, grad, weight) -> torch.Tensor: ...
```

Modify Wan and FAR Wan on-policy trainers:

- Keep their constructors and rollout pipeline usage.
- Replace duplicated `_compute_kl_grad` inner math with the shared DMD helper.
- Keep Wan/FAR tensor layout conversions in the Wan/FAR trainer methods.

LTX on-policy rollout:

- Generate chunks with repeated full-sequence causal forwards.
- Feed generated previous chunks as explicit context tokens.
- Keep gradient only through `grad_timestep`.
- Use `ops.tensor_step(sample, velocity, t-r)`.
- Do not add LTX KV-cache generation in this patch.

Budget: `+320 / -80`.

## Required Budget

```text
LTX FlowMap time conditioning:
  +130 / -0

Shared AnyFlow ops:
  +120 / -120

Shared causal masks:
  +150 / -80

LTX pretrain trainer:
  +360 / -0

DMD/on-policy:
  +320 / -80

Required total:
  +1,080 / -280

Net required growth:
  +800
```

This is still substantial because DMD and causal LTX training are both in scope.
It is no longer a framework rewrite.

## Non-Changes

Do not modify these for the required patch:

- `far/main.py` logging.
- `far/main.py` optimizer/checkpoint/EMA structure.
- Wan validation pipelines.
- A generic `AnyFlowTrainingRuntime` protocol.
- A generic `ModelAdapter` hierarchy.
- A generic `RolloutPolicy` hierarchy.
- LTX KV-cache causal generation.
- Audio.
- `X0Model` for AnyFlow training.

## Verification

Required tests:

- Existing Wan pretrain `train_step` still runs.
- Existing FAR Wan pretrain `train_step` still runs.
- Existing Wan on-policy `train_step(..., train_generator=True)` still runs.
- Existing Wan on-policy `train_step(..., train_generator=False)` still runs.
- Shared `causal_masks.py` reproduces Wan `_build_causal_mask` decisions.
- LTX native forward with `r_timesteps is None` is unchanged.
- LTX forward with `r_timesteps` changes timestep conditioning.
- LTX bidirectional AnyFlow pretrain runs one forward/backward batch.
- LTX causal AnyFlow pretrain runs one forward/backward batch.
- LTX causal mask blocks future chunks from earlier queries.
- LTX context and clean-teacher tokens produce zero loss.
- LTX on-policy generator step produces gradients only through `grad_timestep`.
- LTX discriminator step targets `noise - clean`.

## Final Position

The correct design is not a universal AnyFlow framework. The correct design is:

- keep `far/main.py` unchanged by making LTX trainers obey the existing trainer
  contract;
- patch LTX only at its native `Modality` and timestep-preprocessor boundary;
- share only the AnyFlow math that is already duplicated in Wan/FAR Wan;
- share the causal mask predicate because Wan and LTX must obey the same FAR
  causal teacher-forcing semantics;
- keep LTX loading, prompt encoding, patchification, and validation in the LTX
  trainer using existing LTX primitives.
