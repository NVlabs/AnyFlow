# LTX2 Internal Pseudocode

This document is a compressed functional summary of `ltx-2-internal/`.
It is intended to preserve behavior, call contracts, data shapes, and
implementation-specific choices with fewer lines than the codebase.

## Source Scope

Read scope for this summary:

- Workspace metadata:
  - `ltx-2-internal/README.md`
  - `ltx-2-internal/pyproject.toml`
- Core package:
  - `packages/ltx-core/src/ltx_core/types.py`
  - `packages/ltx-core/src/ltx_core/tools.py`
  - `packages/ltx-core/src/ltx_core/utils.py`
  - `packages/ltx-core/src/ltx_core/batch_split.py`
  - `packages/ltx-core/src/ltx_core/tiling.py`
  - `packages/ltx-core/src/ltx_core/modality_tiling.py`
  - `packages/ltx-core/src/ltx_core/components/*.py`
  - `packages/ltx-core/src/ltx_core/model/transformer/*.py`
  - `packages/ltx-core/src/ltx_core/model/transformer/guidance/*.py`
  - `packages/ltx-core/src/ltx_core/text_encoders/gemma/*.py`
  - `packages/ltx-core/src/ltx_core/text_encoders/gemma/encoders/*.py`
  - `packages/ltx-core/src/ltx_core/model/video_vae/*.py`
  - `packages/ltx-core/src/ltx_core/model/audio_vae/*.py`
  - `packages/ltx-core/src/ltx_core/conditioning/**/*.py`
  - `packages/ltx-core/src/ltx_core/loader/*.py`
  - `packages/ltx-core/src/ltx_core/block_streaming/*.py`
  - `packages/ltx-core/src/ltx_core/quantization/*.py`
  - `packages/ltx-core/src/ltx_core/multigpu/**/*.py`
- Pipeline package:
  - `packages/ltx-pipelines/src/ltx_pipelines/utils/*.py`
  - `packages/ltx-pipelines/src/ltx_pipelines/*.py`
  - `packages/ltx-pipelines/src/ltx_pipelines/multigpu/*.py`
- Trainer package:
  - `packages/ltx-trainer/src/ltx_trainer/*.py`
  - `packages/ltx-trainer/src/ltx_trainer/training_strategies/*.py`
  - `packages/ltx-trainer/configs/*.yaml`
  - `packages/ltx-trainer/scripts/*.py`
- Bench package:
  - `packages/ltx-bench/src/ltx_bench/*.py`
  - benchmark tests were read at the harness level only; they exercise
    component and pipeline timing/memory, not production model semantics.

Tests are not expanded line by line here unless they document runtime behavior.

## Workspace And Packages

```text
workspace:
  packages:
    ltx-core:
      owns model components, transformer, VAE, text encoders, conditioning,
      loaders, quantization, streaming, and multi-GPU primitives

    ltx-pipelines:
      owns inference orchestration, CLI args, reusable pipeline blocks,
      denoisers, sampling loops, and multi-GPU pipeline wrappers

    ltx-trainer:
      owns fine-tuning config, datasets, preprocessing scripts, training
      strategies, validation sampling, checkpoint save/load, and LoRA export

    ltx-bench:
      owns pytest benchmark plugin, CUDA timing/memory instrumentation,
      pipeline monkey patches, GCS trend/report utilities
```

Important package contract:

```text
ltx-core is the semantic base.
ltx-pipelines and ltx-trainer import ltx-core instead of reimplementing
patchification, schedulers, conditioning, VAE, transformer, or loaders.
```

## Core Data Types

### Media And Shapes

```text
Video:
  tensor-like media container, normally pixel video in [F, C, H, W] or
  [B, C, F, H, W] depending call site

Audio:
  waveform: Tensor[..., samples]
  sampling_rate: int

SpatioTemporalScaleFactors:
  time: int
  height: int
  width: int

VideoLatentShape:
  batch, channels, frames, height, width
  from_torch_shape(shape)
  upscale(scale):
    frames -> 1 + (frames - 1) * scale.time
    height -> height * scale.height
    width -> width * scale.width
```

LTX video VAE scale factors are usually:

```text
video_downscale_factors = (time=8, height=32, width=32)

pixel frames F must normally satisfy:
  F = 8 * k + 1

latent frames:
  F_latent = 1 + (F_pixel - 1) / 8
```

Audio latent conventions:

```text
Audio VAE latents:
  shape [B, C, T, Freq]
  default latent channels: 8
  default frequency bins: 16
```

### Modality

`ltx_core.model.transformer.modality.Modality` is the transformer input unit.

```text
Modality:
  latent: Tensor[B, tokens, channels]
  sigma: Tensor[B] or Tensor[B, tokens] style scalar/noise level
  timesteps: Tensor[B, tokens] or compatible tensor
  positions: Tensor[B, axes, tokens, 2]
  context: Tensor[B, context_tokens, context_dim] or None
  context_attention_mask: Tensor[...] or None
  attention_mask: Tensor[B, tokens, tokens] or key mask or None
  enabled: bool
```

Video positions:

```text
VideoLatentPatchifier:
  latent input: [B, C, F, H, W]
  latent tokens: [B, F * H * W, C]
  positions:
    shape [B, 3, tokens, 2]
    axis 0 = time
    axis 1 = height
    axis 2 = width
    positions are expressed in latent coordinates and pixel/time coordinates
    video scale defaults to time=8, height=32, width=32
    time positions divide by fps where needed
```

Audio positions:

```text
AudioPatchifier:
  latent input: [B, C, T, Freq]
  tokens: [B, T, C * Freq]
  positions:
    shape [B, 1, T, 2]
    represents audio time in seconds, using sample rate, hop length, and
    latent downsample factors
```

### LatentState

Pipeline code uses `LatentState` rather than passing bare tensors.

```text
LatentState:
  latent: patchified latent tokens
  denoise_mask: per-token mask; 1 means denoise, 0 means keep clean token
  positions: patchifier positions
  clean_latent: clean token values for conditioned/frozen regions
  attention_mask: optional self-attention mask
```

Invariant used by denoising loops:

```text
post_process_latent(state, denoised):
  return denoised * denoise_mask + clean_latent * (1 - denoise_mask)
```

This is how hard conditioning, frozen modalities, temporal masks, and clean
reference tokens survive each diffusion step.

## Latent Tools And Patchifiers

### VideoLatentTools

```text
VideoLatentTools(spec):
  spec includes:
    height, width, num_frames, fps, device, dtype
    initial_latent optional

  create_state(generator=None):
    if initial_latent exists:
      latent = initial_latent
    else:
      latent = zeros latent tensor with VAE-compressed shape

    patchify latent into tokens and positions
    clean_latent = patchified latent
    denoise_mask = ones_like token mask
    return LatentState

  patchify(latent):
    return VideoLatentPatchifier.patchify(latent)

  unpatchify(tokens):
    return VideoLatentPatchifier.unpatchify(tokens) to [B, C, F, H, W]

  clear_conditioning(state):
    remove appended conditioning tokens and reset masks for final decode
```

Conditioning, Gaussian noising, and `frozen` are not applied by
`VideoLatentTools` itself. Pipeline helpers build the base state with the tools,
then apply conditioning items, then noising, and then frozen masks.

### AudioLatentTools

```text
AudioLatentTools(spec):
  create_state(generator=None):
    create or use initial audio latent
    patchify [B, C, T, Freq] to [B, T, C * Freq]
    build positions in seconds
    initialize clean_latent and denoise_mask

  unpatchify(tokens):
    restore [B, C, T, Freq]
```

### Patchifier Rule

```text
patchify:
  keep token ordering stable:
    video: f major, then h, then w
    audio: time major
  carry positions alongside tokens
  do not mix codec shape and transformer shape at call sites
```

Position tensors carry interval bounds. The default transformer config consumes
those intervals as midpoint indices for RoPE (`use_middle_indices_grid=True`);
legacy direct 3-D positions are only valid when that mode is disabled.

This is a major abstraction point: LTX separates codec tensors from transformer
tokens; AnyFlow/Wan currently does this inside the Wan transformer/pipeline path.

## Schedulers, Noisers, And Diffusion Steps

LTX uses sigma-space schedules and x0 denoising. It does not use the AnyFlow
`t / T` flow-map scheduler directly.

### LTX2Scheduler

```text
LTX2Scheduler.execute(
  num_inference_steps,
  latent=None,
  max_shift=2.05,
  base_shift=0.95,
  stretch=True,
  terminal=0.1
):
  if latent is not None:
    token_count = product(latent.shape[2:])
  else:
    token_count = 4096

  sigmas = linspace(1.0, 0.0, num_inference_steps + 1)

  shift = exp interpolation based on token_count:
    anchor 1024 -> base_shift
    anchor 4096 -> max_shift

  shifted_sigmas = time_shift(sigmas, shift)

  if stretch:
    stretch so the final nonzero sigma maps to terminal
    keep last sigma at 0

  return shifted_sigmas
```

Most pipeline and trainer validation calls do not pass a latent, so the schedule
uses the default 4096-token shift. Calls that pass an explicit latent, such as
some HQ stage paths, get a shape-derived shift.

### LinearQuadraticScheduler

```text
LinearQuadraticScheduler.execute(steps):
  create piecewise linear/quadratic sigma sequence
  return sigmas ending at 0
```

### BetaScheduler

```text
BetaScheduler.execute(steps):
  use scipy beta PPF to create beta-distributed sigmas
  apply Flux-style time shift
  optionally stretch to terminal
  return sigmas ending at 0
```

### TimestepSampler

Trainer timestep sampler:

```text
TimestepSampler(mode):
  uniform:
    sigma ~ U(0, 1)

  shifted_logit_normal:
    with 10% probability:
      fallback to uniform sigma
    otherwise:
      z ~ Normal(0, 1)
      sigma = sigmoid(z)
      apply token-count shift using 1024/4096 anchors
      percentile-stretch the shifted distribution
      reflect/clamp near epsilon bounds to avoid invalid endpoints

  fallback:
    uniform
```

### GaussianNoiser

```text
GaussianNoiser.apply(latent, noise, sigma, denoise_mask):
  mask = denoise_mask broadcast to latent shape
  return noise * mask * sigma + latent * (1 - mask * sigma)
```

This means clean conditioning tokens are not fully noised when their
`denoise_mask` is 0 or reduced by strength.

### EulerDiffusionStep

```text
EulerDiffusionStep.step(sample, denoised, sigma, sigma_next):
  velocity = (sample - denoised) / sigma
  return sample + velocity * (sigma_next - sigma)
```

LTX transformer is wrapped as an x0 model, so the stepper receives denoised x0.

### EulerCfgPpDiffusionStep

```text
EulerCfgPpDiffusionStep.step(sample, denoised_cond, denoised_uncond, sigma, sigma_next):
  use uncond denoised prediction to compute derivative
  apply CFG++ correction
  optionally add ancestral noise
  return next sample
```

Requires denoiser output to include an unconditional prediction.

### Res2sDiffusionStep

```text
Res2sDiffusionStep:
  computes second-order SDE coefficients
  injects stochastic noise between substeps
  used by HQ audio-video denoising loop
```

## Transformer Model

### Config And Model Type

```text
LTXModelType:
  VIDEO_ONLY
  AUDIO_ONLY
  AUDIO_VIDEO

LTXModelConfigurator.from_config(config):
  validate checkpoint metadata fields
  instantiate LTXModel with transformer args
  choose audio/video paths based on model type

Video-only configurator:
  constructs only video path
```

### LTXModel Forward Contract

```text
LTXModel.forward(video: Modality | None, audio: Modality | None, perturbations):
  preprocess video args if video enabled
  preprocess audio args if audio enabled

  for each transformer block:
    if AV model:
      run BasicAVTransformerBlock with video/audio streams
    else:
      run single-stream blocks for enabled modality

  project outputs back to latent token channels

  return:
    video_velocity: Tensor[B, video_tokens, video_channels] or None
    audio_velocity: Tensor[B, audio_tokens, audio_channels] or None
```

`LTXModel` predicts velocity. In pipelines the model is normally wrapped:

```text
X0Model.forward(video, audio, perturbations):
  video_velocity, audio_velocity = LTXModel(...)

  for each modality:
    denoised = to_denoised(latent, velocity, modality.timesteps)
      usually denoised = latent - per_token_sigma * velocity

  return denoised_video, denoised_audio
```

Pipeline helpers build `Modality.timesteps` from the scalar denoising sigma and
the denoise mask, normally `timesteps = denoise_mask * sigma`. Conditioned or
frozen tokens can therefore carry smaller or zero effective timesteps even while
the loop is at a nonzero scalar sigma. `LegacyX0Model` exists for scalar sigma
conventions.

### TransformerArgsPreprocessor

```text
preprocess_modality(modality):
  latent = input projection(latent)

  timestep_emb = sinusoidal/MLP timestep embedding(
    modality.timesteps * timestep_scale_multiplier
  )

  if prompt AdaLN enabled:
    aggregate context embedding contributes to AdaLN conditioning

  context = text projection/context connector output
  context_attention_mask:
    convert binary mask to additive attention bias

  rope = build RoPE from modality.positions

  self_attention_mask:
    convert [0,1] masks to additive attention bias when present

  return TransformerArgs(
    hidden_states,
    adaln conditioning,
    prompt context,
    masks,
    rope
  )
```

### MultiModalTransformerArgsPreprocessor

```text
for AV model:
  preprocess video and audio independently
  compute cross positional encoding from temporal positions
  compute cross-attention AdaLN/gates from source/target modality timesteps
  pass cross-modality sigma info into block
```

### BasicAVTransformerBlock

```text
BasicAVTransformerBlock.forward(video_args, audio_args, perturbations):
  keep pre-AV snapshots of video/audio hidden states

  video stream:
    if video enabled:
      video self-attn with AdaZero
      optional STG perturbation can skip/alter selected self-attn blocks
      video text cross-attn

  audio stream:
    if audio enabled:
      audio self-attn with AdaZero
      optional STG perturbation
      audio text cross-attn

  AV cross attention:
    if both streams enabled:
      audio_to_video_attn uses video queries with audio keys/values
      video_to_audio_attn uses audio queries with video keys/values
      gates/AdaLN control contribution
      selected STG mode can perturb cross attention

  feed-forward:
    video FFN with AdaLN gate
    audio FFN with AdaLN gate

  return updated video/audio args
```

Block names and roles:

```text
attn1:
  self-attention for modality stream
attn2:
  text cross-attention
video_to_audio_attn, audio_to_video_attn:
  source-to-target AV cross attention, only in AV model
  target modality is the query stream; source modality supplies keys/values
ff:
  gated feed-forward
```

### Attention Backend

```text
Attention.forward(x, context=None, mask=None, rope=None):
  q/k/v linear projections
  q and k RMSNorm
  apply RoPE through pre-attention op
  choose backend:
    FA3/FA4 when available and supported
    xFormers when available
    PyTorch SDPA fallback
  if mask present:
    FA3/FA4 paths excluded
    use xFormers or SDPA masked path
  optional per-head gate
  output projection
```

### Timestep Embedding

```text
timestep_embedding(timesteps):
  sinusoidal embedding
  MLP projection
  used by AdaLN and output layers

timesteps are sigma-space values in LTX, not AnyFlow integer t/r pairs.
```

### Perturbations And STG

```text
BatchedPerturbationConfig:
  identifies batch items and blocks to perturb
  perturbation modes can target:
    video self-attention
    audio self-attention
    video/audio cross attention

Guided denoisers batch perturbed and unperturbed requests together when
max_batch_size allows.
```

## Text Encoding

### GemmaTextEncoder

```text
GemmaTextEncoder.encode(text, padding_side):
  tokenizer encodes fixed-length prompt
  model.model(...) returns hidden states
  return:
    hidden_states
    prompt_attention_mask
```

Prompt enhancement:

```text
enhance_prompt(prompt):
  call Gemma generate() with system prompt
  return enhanced prompt text
```

The T2V system prompt is stored under:

```text
ltx_core/text_encoders/gemma/prompts/gemma_t2v_system_prompt.txt
```

### EmbeddingsProcessor

```text
EmbeddingsProcessor.process_hidden_states(hidden_states, attention_mask, padding_side):
  normalize padding layout:
    convert masks to the expected additive/binary form
    stable-sort valid tokens before pad tokens when converting to right padding
    apply the same token order to features

  feature_extractor(hidden_states, mask, padding_side):
    V1:
      stack selected hidden layers
      masked per-batch/per-layer norm
      aggregate embedding
      for AV, same features may feed video/audio branches

    V2:
      per-token RMS norm
      dual aggregate embeddings for video/audio inner dims

  video_connector(features, mask):
    may replace padded tokens with learnable registers
    run 1D transformer connector with RoPE
    RMSNorm
    return video_prompt_embeds

  audio_connector(features, mask):
    same shape contract for audio branch

  return EmbeddingsProcessorOutput:
    video_context
    audio_context optional
    attention_mask
```

Preprocessing scripts deliberately save pre-connector features:

```text
process_captions.py:
  text_encoder.encode(prompt, padding_side="left")
  embeddings_processor.feature_extractor(...)
  save:
    video_prompt_embeds
    prompt_attention_mask
    audio_prompt_embeds if available

training:
  embeddings_processor.create_embeddings(...) applies connector at train time
```

## VAE And Codecs

### Video VAE Encoder

```text
VideoEncoder.forward(video):
  input video expected [B, C, F, H, W], values normalized to [-1, 1]
  encode through causal/spatiotemporal VAE
  output latents [B, C_latent, F_latent, H_latent, W_latent]
  normalize latents with per-channel stats
```

Tiled encode:

```text
tiled_encode(video, tiling_config):
  crop to valid frame shape if needed
  split spatial/temporal tiles
  encode tiles independently
  blend overlaps with linear masks
  concatenate/accumulate to latent tensor
```

Trainer preprocessing also has a script-local tiled encoder:

```text
tiled_encode_video(vae, video, tile_size=512, tile_overlap=128):
  validate tile size and overlap divisible by 32
  if video fits one tile:
    return vae(video)
  for spatial tile:
    encode tile
    feather tile output in latent space
    accumulate output and weights
  return output / weights
```

### Video VAE Decoder

```text
VideoDecoder.forward(latents, timestep=None, generator=None):
  denormalize latent stats
  optionally inject decoder noise and timestep conditioning
  run decoder upblocks
  unpatchify/decode to [B, C, F, H, W]
  output pixel values in [-1, 1]
```

Tiled decode:

```text
tiled_decode(latents, tiling_config):
  split latent temporal/spatial tiles
  decode each tile
  map latent tile coordinates to pixel coordinates
  blend overlap zones
  yield decoded chunks
```

Memory efficient decode can swap decoder forward at instance level; bench code
patches both class forward and memory-efficient forward.

### Audio VAE And Vocoder

```text
AudioProcessor.waveform_to_mel(Audio):
  resample/convert waveform as needed
  compute mel spectrogram

AudioEncoder.forward(mel):
  encode mel spectrogram to latent [B, C, T, Freq]
  normalize latent stats

AudioDecoder.forward(latent):
  denormalize
  decode latent to mel spectrogram

Vocoder.forward(mel):
  synthesize waveform
```

Helper functions:

```text
encode_audio(audio_vae_encoder, audio_processor, audio):
  waveform -> mel -> audio latent
  save [C, T, Freq] plus duration metadata

decode_audio(audio_vae_decoder, vocoder, latent):
  latent -> mel -> waveform
```

## Conditioning

Conditioning is represented by `ConditioningItem` subclasses that mutate a
`LatentState`.

### VideoConditionByLatentIndex

```text
VideoConditionByLatentIndex(latent, latent_frame_index, strength):
  locate generated latent tokens for frame index
  replace latent tokens with condition latent tokens
  clean_latent = condition values
  denoise_mask = 1 - strength for those tokens
```

Used for first-frame/image conditioning.

### VideoConditionByReferenceLatent

```text
VideoConditionByReferenceLatent(reference_latent, strength, downscale_factor, mask):
  patchify reference latent
  optionally downscale spatial positions by reference_downscale_factor
  append reference tokens after generated tokens
  set appended clean_latent to reference values
  set appended denoise_mask = 1 - strength
  update attention mask only if an attention mask already exists
  optional attention-strength mask creates per-token attention strength
```

Used for IC-LoRA/video-to-video reference conditioning.
Core conditioning appends reference tokens, but trainer `VideoToVideoStrategy`
and trainer `ValidationSampler` prepend reference tokens before target/noisy
tokens. Reference token ordering is therefore a mode-specific contract, not a
single universal LTX layout.

### VideoConditionByKeyframeIndex

```text
VideoConditionByKeyframeIndex(keyframe_latent, frame_index, strength):
  patchify keyframe
  offset time positions to target frame
  append keyframe tokens
  denoise_mask = 1 - strength
```

Used by keyframe interpolation.

### AudioConditionByReferenceLatent

```text
AudioConditionByReferenceLatent(reference_audio_latent, strength):
  expects already patchified audio reference tokens plus positions
  append audio reference tokens and positions
  denoise_mask = 1 - strength
```

### TemporalRegionMask

```text
TemporalRegionMask(start_time, end_time):
  for tokens inside interval:
    denoise_mask = 1
  outside interval:
    denoise_mask = 0
```

Used by retake/inpainting style pipelines.

### ConditioningItemAttentionStrengthWrapper

```text
wrapper(conditioning_item, attention_strength):
  run wrapped item to append tokens
  build/update attention mask with scalar or tensor strength
```

Important contract:

```text
conditioning tokens may be appended to token sequence.
reference/keyframe conditioning does not materialize an attention mask when the
incoming state has no mask; absence of a mask means full attention.
AttentionStrengthWrapper is the path that forces explicit scalar/tensor
attention-strength structure.
pipeline must call clear_conditioning before VAE decode.
```

## Pipeline Blocks

### PromptEncoder

```text
PromptEncoder.__call__(prompt, negative_prompt, enhance_prompt):
  build Gemma text encoder
  optionally enhance positive prompt
  encode positive prompt
  encode negative prompt if guidance needs it
  free Gemma if lifecycle says so
  build embeddings processor
  process hidden states into video/audio prompt embeddings
  return EmbeddingsProcessorOutput for positive and negative
```

### DiffusionStage

```text
DiffusionStage(
  transformer_builder,
  scheduler,
  diffusion_step,
  denoising_loop=euler_denoising_loop,
  quantization/offload/compile/lora options,
):
  owns transformer lifecycle for one generation stage

DiffusionStage.run(video_spec, audio_spec, prompt_embeds, guider, generator):
  build VideoLatentTools and optional AudioLatentTools
  pipeline helper creates LatentState for each modality:
    initial latent or zeros from latent tools
    apply conditionings
    apply Gaussian noise through noiser where denoise mask permits
    apply frozen masks after noising
  build transformer through configured model builder:
    single GPU
    block streaming
    quantized
    compiled
    multi-GPU wrapper
  wrap LTXModel in X0Model
  optionally wrap in BatchSplitAdapter for max batch size
  call denoising_loop
  clear conditioning
  unpatchify states
  return video/audio latents
```

### ImageConditioner

```text
ImageConditioner.__call__(image, frame_idx, strength, crf):
  load/preprocess image
  optionally encode/decode through video compression path
  encode to video latent through VAE encoder
  return VideoConditionByLatentIndex
```

### VideoUpsampler

```text
VideoUpsampler.__call__(latent):
  build learned spatial upsampler model
  upsample video latent by 2x spatially
  return upsampled latent for stage 2
```

### VideoDecoder

```text
VideoDecoder.__call__(video_latent, tiling_config):
  build video VAE decoder
  if tiling:
    decode chunks and concatenate
  else:
    decode full latent
  normalize [-1, 1] to [0, 1] for media output
```

### AudioDecoder

```text
AudioDecoder.__call__(audio_latent):
  build audio VAE decoder and vocoder
  latent -> mel -> waveform
```

## Denoisers And Guidance

### SimpleDenoiser

```text
SimpleDenoiser(model, prompt_embeds):
  denoise(video_state, audio_state, sigma):
    build Modality objects with positive context only
    call model once
    return DenoisedLatentResult(cond=denoised)
```

Distilled pipelines use this path: no CFG/STG by default.

### GuidedDenoiser

```text
GuidedDenoiser(model, positive_context, negative_context, guider):
  denoise(video_state, audio_state, sigma, step_index):
    create batched requests:
      cond prompt
      uncond text prompt if CFG enabled
      perturbed request if STG enabled
      isolated modality request if modality guidance enabled

    concatenate requests along batch when max_batch_size permits
    call model through BatchSplitAdapter if needed
    split outputs into:
      cond
      uncond
      perturbed
      modality_isolated

    guided = guider.calculate(cond, uncond, perturbed, modality_isolated, sigma)
    return DenoisedLatentResult(
      denoised=guided,
      cond=cond,
      uncond=uncond,
      ptb=perturbed,
      mod=modality_isolated
    )
```

### FactoryGuidedDenoiser

```text
FactoryGuidedDenoiser:
  stores sigma bins -> guider params
  for each step:
    build/select MultiModalGuider according to sigma
    delegate to GuidedDenoiser
```

### MultiModalGuider

```text
calculate(cond, uncond_text, uncond_perturbed, uncond_modality):
  result = cond
  if cfg enabled:
    result += (cfg_scale - 1) * (cond - uncond_text)
  if stg enabled:
    result += stg_scale * (cond - uncond_perturbed)
  if modality guidance enabled:
    result += (modality_scale - 1) * (cond - uncond_modality)
  if rescale enabled:
    rescale guided prediction std toward cond std
  if skip_step applies:
    skip selected guidance contribution for periodic steps
  return result
```

Separate guider params exist for video and audio.

## Denoising Loops

### Euler Loop

```text
euler_denoising_loop(states, sigmas, denoiser, stepper):
  for i in range(len(sigmas) - 1):
    sigma = sigmas[i]
    sigma_next = sigmas[i + 1]

    denoised = denoiser.denoise(states, sigma, step_index=i)

    for modality:
      denoised_mod = post_process_latent(state, denoised.modality)
      state.latent = stepper.step(state.latent, denoised_mod, sigma, sigma_next)

  return states
```

### Gradient-Estimating Euler Loop

```text
gradient_estimating_euler_denoising_loop:
  keep previous velocity estimate
  for each step:
    denoise to x0
    velocity = (sample - x0) / sigma
    correct current update using previous velocity estimate
    if final sigma_next == 0:
      can set sample directly to denoised x0
```

### Res2s Audio-Video Loop

```text
res2s_audio_video_denoising_loop:
  for each adjacent sigma pair:
    compute intermediate substep sigma = sqrt(sigma * sigma_next)
    denoise at sigma
    run first RK/SDE step with noise injection
    denoise at substep
    run second step
    optional bongmath refinement
  if last sigma is 0:
    final denoise to x0
```

Used by HQ two-stage pipelines.

### Euler CFG++ Loop

```text
euler_cfg_pp_denoising_loop:
  denoiser must produce cond and uncond predictions
  use EulerCfgPpDiffusionStep
```

## Inference Pipelines

### DistilledPipeline

```text
DistilledPipeline.__call__(prompt, output size, seed):
  prompt_encoder positive only

  stage 1:
    half or configured resolution
    fixed distilled sigmas:
      [1.0, 0.99375, ..., 0]
    SimpleDenoiser
    video/audio latent generation

  optional upsample:
    learned spatial upsampler

  stage 2:
    fixed stage 2 sigmas:
      [0.909375, 0.725, 0.421875, 0]
    distilled LoRA/refinement model
    SimpleDenoiser

  decode video
  decode audio if present
  save/return media
```

### TI2VidOneStagePipeline

```text
TI2VidOneStagePipeline.__call__:
  encode positive and negative prompts
  encode optional conditioning images
  scheduler = LTX2Scheduler or configured scheduler
  guider = FactoryGuidedDenoiser(video/audio guidance params)
  one DiffusionStage at full target resolution
  decode video/audio
```

### TI2VidTwoStagesPipeline

```text
TI2VidTwoStagesPipeline.__call__:
  stage 1:
    half spatial resolution
    full model
    guided denoising with CFG/STG/modality guidance

  upsample:
    learned latent spatial upsampler

  stage 2:
    distilled LoRA/refinement model
    simple or lower-guidance denoising

  decode
```

### TI2VidTwoStagesHQPipeline

```text
HQ variant:
  uses LTX_2_3_HQ defaults
  stage 1 and stage 2 can apply distilled LoRA strengths separately
  uses res2s_audio_video_denoising_loop
  supports audio-video generation
```

### ICLoraPipeline

```text
ICLoraPipeline.__call__(reference_video, prompt):
  encode reference video into latent
  append reference tokens through VideoConditionByReferenceLatent
  use LoRA metadata:
    reference_downscale_factor
  optional conditioning attention mask
  distilled style generation
  optional stage 2 skip
```

### A2VidPipelineTwoStage

```text
A2VidPipelineTwoStage.__call__(input_audio, prompt):
  decode/process input audio
  encode audio latent
  mark audio modality frozen
  denoise video conditioned on audio
  output original or decoded audio for fidelity
```

### KeyframeInterpolationPipeline

```text
KeyframeInterpolationPipeline.__call__(keyframes):
  encode keyframes
  append keyframe latent tokens at requested frame indices
  generate in-between video tokens
  decode
```

### RetakePipeline

```text
RetakePipeline.__call__(source_video, start_time, end_time):
  encode source video/audio to latents
  create TemporalRegionMask
  outside mask:
    denoise_mask = 0, keep clean source
  inside mask:
    denoise_mask = 1, regenerate
  choose distilled/simple or full/guided mode
  decode retaken media
```

### Multi-GPU Pipelines

```text
MGPUContext:
  decorator API:
    @entrypoint: driver-only function
    @pipeline: factory run on every rank
    @worker_init: optional per-rank setup
  launch() uses torch distributed elastic multiprocessing

DistributedPipeline:
  wraps pipeline so driver rank returns media and worker ranks execute
  cooperative model calls/decode calls

SequenceParallelBuilder:
  wraps SingleGPUModelBuilder
  injects video self-attention all2all module ops
  builds SequenceParallelModelWrapper

TiledDataParallelBuilder:
  wraps SingleGPUModelBuilder
  builds TiledDataParallelModelWrapper
  requires VideoLatentTools in build kwargs

DistributedVideoDecoder:
  each rank decodes assigned latent tiles
  workers send decoded tiles to driver queue
  driver blends tiles into temporal batches
```

## Model Loading, LoRA, Offload, Quantization

### SingleGPUModelBuilder

```text
SingleGPUModelBuilder(
  model_class_configurator,
  model_path,
  model_sd_ops=None,
  module_ops=(),
  loras=(),
  model_loader=SafetensorsModelStateDictLoader,
  registry=DummyRegistry,
  lora_load_device=cpu,
  fuse_rule=bf16_fuse_rule,
):
  model_config():
    read safetensors metadata from first shard

  meta_model(config, module_ops):
    with torch.device("meta"):
      instantiate configurator.from_config(config)
    apply matching ModuleOps mutators

  build(device, dtype):
    create meta model
    load base state dict through loader, registry, and sd_ops
    if LoRA strengths all zero:
      load base weights, cast dtype
    else:
      load LoRA state dicts
      apply_loras(base, loras, fuse_rule)
      load fused weights
    if meta params/buffers remain uninitialized:
      warn and return meta_model as-is
    else:
      move initialized model to device and return it
```

### State-Dict Ops

```text
SDOps:
  mapping is a tuple of:
    ContentMatching(prefix, suffix)
    ContentReplacement(content, replacement)
    SDKeyValueOperation(key_matcher, operation)

  apply_to_key(key):
    require at least one matcher
    apply string replacements
    optional allowed_keys filter
    return new key or None

LTXV_LORA_COMFY_RENAMING_MAP:
  remove "diffusion_model." prefix

LTXV_LORA_COMFY_TARGET_MAP:
  map LoRA A/B keys to target .weight keys for allowed-key discovery
```

### LoRA Fusion

```text
affected_weight_keys(lora_sds):
  for keys ending ".lora_A.weight":
    target = prefix + ".weight"

for each affected weight:
  products = matching (A, B, strength)
  delta = sum((B * strength) @ A)
  fused = fuse_rule(weight, delta, model_sd)

bf16_fuse_rule:
  aggregate in bfloat16
  delta.add_(weight)
  output dtype = original weight dtype
```

Streaming and distributed builders reuse the same fusion logic; quantization
policies can provide a different `FuseRule`.

### StreamingModelBuilder

```text
StreamingModelBuilder.build(target_device, dtype, cpu_slots_count, gpu_slots_count):
  create meta model
  locate ModuleList of transformer blocks by blocks_attr
  scan safetensors headers:
    partition keys into block keys and non-block keys

  if cpu_slots_count >= num_blocks:
    RAM streaming:
      load full state dict to CPU
      fuse LoRAs into pinned CPU block buffers
      load non-block weights to GPU
      source = PinnedWeightSource
  else:
    disk streaming:
      load non-block weights to GPU
      create DiskWeightSource for block weights
      create LoraSource objects for lazy per-block fusion

  create GPU WeightPool and copy stream
  create WeightsProvider(source, gpu_pool, lora_sources)
  return BlockStreamingWrapper(model, blocks, provider)
```

### BlockStreamingWrapper

```text
for each block:
  register forward_pre_hook:
    weights = provider.get(block_idx)
    assign tensors into block params/buffers

  register forward_hook:
    record compute-done CUDA event
    provider.release(block_idx, event)

forward(*args, **kwargs):
  delegate to wrapped model

teardown():
  remove hooks
  provider.cleanup()
```

### WeightsProvider

```text
get(block_idx):
  if block in GPU cache:
    return cached weights
  if cache full:
    evict oldest, respecting compute-done event
  acquire GPU buffer
  cpu_weights = source.get(block_idx)
  enqueue H2D copy on copy stream
  if lora_sources:
    fuse block LoRAs into GPU weights
  make current stream wait for H2D event
  cache and return weights

release(block_idx, compute_done_event):
  remember event before buffer reuse
```

### QuantizationPolicy

```text
QuantizationPolicy:
  sd_ops: state-dict transformation
  module_ops: meta-module transformations
  model_configurator: optional alternate configurator
  fuse_rule: LoRA fusion rule compatible with quantized layout
```

Known policies in factory code include FP8 cast and FP8 scaled-matmul variants.

### TransformerWeightTracker

```text
TransformerWeightTracker(group):
  stores clean sharded state dict once
  creates zero-copy broadcast view into cached registry weights

apply_loras_(target_sd, loras, builder):
  if requested LoRAs match current:
    no-op
  if all strengths zero:
    restore clean weights from stored shards
  else:
    reset local target shard to clean
    load only local LoRA keys
    fuse LoRAs in-place
    broadcast fused shards into target_sd across ranks
```

Used by sequence-parallel and tiled-data-parallel builders for hot-swapping LoRAs.

## Multi-GPU Primitives

### Sequence Parallel Transformer

```text
pad_modality_for_uniform_sharding(video, world_size):
  pad video token dimension to multiple of world_size
  pad latent/timesteps/positions
  if no attention mask:
    create key-only padding mask
  else:
    extend dense attention mask
  return padded modality and original token count

tile_modality_for_rank(video, rank, world_size):
  split tokens uniformly
  return local token shard and token counts

SequenceParallelModelWrapper.forward(video, audio, perturbations):
  if no video:
    delegate
  pad video
  tile video for rank
  set all2all sequence lengths on AttentionManager
  barrier
  local_output = model(video_tile, audio, perturbations)
  gather video output tokens from all ranks
  unpad to original token count
  return gathered video and audio
```

Module ops patch video self-attention and video/audio cross-attention to all2all
attention implementations.

### Tiled Data Parallel Transformer

```text
TiledDataParallelModelWrapper.forward(video, audio, perturbations):
  if no video:
    delegate

  helper = VideoModalityTilingHelper(tile_count_config, video_tools)
  all tiles assigned round-robin across ranks

  for local tile:
    tiled_video, context = helper.tile_modality(video, tile)
    tile_video_out, audio_out = model(tiled_video, audio, perturbations)
    blended = helper.blend(tile_video_out, tile, context)
    accumulate denoised_video
    accumulate denoised_audio if present

  all_reduce denoised_video sum
  if audio output:
    all_reduce audio sum
    divide by total tile count

  return denoised_video, denoised_audio
```

Conditioning tokens appended after generated tokens are filtered per tile by
position overlap or negative time coordinates.

### Distributed Video Decoder

```text
DistributedVideoDecoder.decode_video(latent, tiling_config):
  reject incompatible combination:
    MGPU temporal tiling plus single-GPU temporal tiling

  all_tiles = create_tiles(latent_shape, temporal/spatial splits)
  my_tiles = round-robin subset for this rank

  for tile in my_tiles:
    latent_slice = latent[..., tile.in_coords]
    raw = decoder.tiled_decode(...) or decoder.forward(...)
    decoded_tile = raw -> [F, H, W, C] in [0,1] plus pixel tile coords

  if worker:
    queue.put(rank, my_tiles)
    return empty iterator

  if driver:
    collect all worker tile lists
    sort by rank for deterministic accumulation
    compute summed blend weights
    gather frames into temporal batches across devices
    return iterator of decoded frame batches
```

## Trainer

### Config

`LtxTrainerConfig` is a Pydantic config composed from:

```text
model:
  checkpoint path
  text encoder path
  dtype
  model type options

lora:
  enable flag
  rank
  alpha
  dropout
  target_modules

optimization:
  learning rate
  optimizer
  gradient accumulation
  max grad norm
  max train steps

acceleration:
  mixed precision
  gradient checkpointing
  FSDP/DDP options

data:
  precomputed dataset paths
  batch size
  with_audio
  first-frame conditioning probability
  reference latent options

validation:
  prompts, seeds, frame/resolution params
  CFG/STG settings
  reference/image conditioning settings

checkpoints:
  output dir
  save interval
  resume/no_resume

flow_matching:
  timestep sampling mode
  shift/stretch params

hub/wandb:
  optional logging/upload
```

### LtxvTrainer Initialization

```text
LtxvTrainer.__init__(config):
  choose training strategy:
    TextToVideoStrategy
    VideoToVideoStrategy

  create Accelerator
  load text encoder and embeddings processor as needed
  precompute/cache validation prompt embeddings

  load transformer, VAE/audio components through model_loader
  if LoRA enabled:
    attach PEFT LoRA to transformer target modules
  else:
    unfreeze transformer for full fine-tuning

  configure optimizer and LR scheduler
  load checkpoint state unless no_resume
  prepare model/optimizer/dataloaders with accelerator
```

FSDP and LoRA detail:

```text
if FSDP + LoRA:
  transformer is cast to fp32 for PEFT stability

DDP:
  find_unused_parameters=True
```

### Training Loop

```text
train():
  while global_step < max_train_steps:
    for batch in dataloader:
      with accelerator.accumulate(transformer):
        loss, metrics = _training_step(batch)
        accelerator.backward(loss)
        clip grads if configured
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

      log loss, sigma stats, LR
      validate at interval
      save checkpoint at interval
```

### Training Step

```text
_training_step(batch):
  batch contains:
    video latents [B, C, F, H, W]
    prompt features and attention mask
    optional audio latents
    optional reference latents

  prompt_embeds = embeddings_processor.create_embeddings(
    precomputed video/audio prompt features,
    prompt_attention_mask
  )

  model_inputs = strategy.prepare_model_inputs(batch, prompt_embeds)

  output = transformer(
    video=Modality(...),
    audio=Modality(...) optional,
    perturbations=none
  )

  loss = strategy.compute_loss(output, model_inputs)
  return loss, metrics including sigma
```

### TextToVideoStrategy

```text
prepare_model_inputs(batch):
  x0_video = batch video latent
  patchify video to tokens/positions

  if first-frame conditioning sampled:
    condition first latent frame:
      clean token at frame 0
      timestep 0 for conditioning tokens
      loss mask excludes conditioning tokens

  sample sigma per batch/token
  noise = randn_like(x0)
  noisy = (1 - sigma) * x0 + sigma * noise
  target = noise - x0

  video timesteps:
    sigma for target tokens
    0 for conditioning tokens

  if with_audio:
    patchify audio latent
    use same sigma convention
    target_audio = noise_audio - x0_audio
    include audio loss across all audio tokens unless masked

  return ModelInputs

compute_loss(output_velocity, target):
  masked MSE over non-conditioning tokens
  average per batch
```

This is standard flow matching velocity training in sigma space.

### VideoToVideoStrategy

IC-LoRA/reference-video training:

```text
prepare_model_inputs(batch):
  x0_target = target video latent
  ref = reference video latent

  patchify target and reference
  optionally scale reference spatial positions by reference_downscale_factor

  sample sigma for target
  target_noisy = (1 - sigma) * x0_target + sigma * noise
  target_velocity = noise - x0_target

  reference tokens:
    clean latent
    timestep 0
    no loss

  concatenate:
    latent = [reference_tokens, target_noisy_tokens]
    positions = [reference_positions, target_positions]
    timesteps = [0, sigma]

  loss mask:
    only target non-conditioning tokens

checkpoint metadata:
  save reference_downscale_factor for inference IC-LoRA
```

### Dataset

`PrecomputedDataset` reads `.pt` outputs produced by scripts.

```text
PrecomputedDataset:
  discovers .precomputed folders:
    conditions/
    latents/
    audio_latents/ optional
    reference_latents/ optional

  align samples by relative path
  load torch files

  caption feature file:
    video_prompt_embeds
    prompt_attention_mask
    audio_prompt_embeds optional

  video latent file:
    latents [C, F, H, W]
    num_frames, height, width, fps

  legacy support:
    if latents are old patchified [seq_len, C]:
      reshape back to [C, F, H, W]

  audio/reference files:
    same relative path convention
```

### Checkpoints And LoRA Export

```text
save_checkpoint():
  save accelerator state for resume
  if LoRA:
    export PEFT LoRA weights as safetensors
    key prefix "diffusion_model." for ComfyUI-compatible format
    save metadata such as reference_downscale_factor
  else:
    save full transformer
```

## Validation Sampler

The trainer inference path is `ValidationSampler`, also used by
`scripts/inference.py`.

```text
GenerationConfig:
  prompt
  negative_prompt
  height, width, num_frames, frame_rate
  num_inference_steps
  guidance_scale
  stg_scale, stg_blocks, stg_mode
  seed
  condition_image optional
  reference_video optional
  generate_audio
  include_reference_in_output
```

```text
ValidationSampler.generate(config, device):
  set generator seed
  encode prompt and negative prompt through text encoder/processor
  build VideoLatentTools and optional AudioLatentTools
  encode condition_image if provided
  encode reference_video if provided
  create initial random latent states
  wrap transformer in X0Model
  compute sigmas with LTX2Scheduler

  for each sigma pair:
    run cond/uncond/STG passes as requested
    combine predictions with CFG/STG
    post_process_latent with denoise_mask
    Euler step to sigma_next

  unpatchify
  decode video with tiled decode if configured
  decode audio if requested
  optionally concatenate reference video into output
  return video, audio
```

## Trainer Scripts

### train.py

```text
main(config_path, disable_progress_bars):
  load YAML
  validate with LtxTrainerConfig
  trainer = LtxvTrainer(config)
  trainer.train(disable_progress_bars)
```

Resume is automatic unless config sets `checkpoints.no_resume: true`.

### process_dataset.py

```text
preprocess_dataset(
  dataset_file,
  caption_column,
  video_column,
  resolution_buckets,
  output_dir,
  lora_trigger,
  vae_tiling,
  decode,
  model_path,
  text_encoder_path,
  reference_column optional,
  reference_downscale_factor,
  with_audio,
  overwrite,
):
  validate CSV/JSON/JSONL dataset
  output_base = output_dir or dataset_dir/.precomputed

  compute_captions_embeddings -> conditions/
  compute_latents -> latents/

  if with_audio:
    compute audio latents -> audio_latents/

  if reference_column:
    if downscale_factor > 1 and multiple buckets:
      error due ambiguous bucket matching
    compute scaled reference buckets
    compute_latents(reference_column) -> reference_latents/

  if decode:
    LatentsDecoder decodes video/reference/audio for verification
```

### process_captions.py

```text
CaptionsDataset:
  read CSV/JSON/JSONL
  require caption_column and media_column
  output path = media_path.with_suffix(".pt")
  prepend lora_trigger if provided
  optionally remove common LLM caption prefixes

compute_captions_embeddings:
  create interleaved rank shard through accelerate.PartialState
  skip existing outputs unless overwrite
  load Gemma text encoder
  load embeddings processor
  force batch_size=1 because tokenizer lacks batch support

  for prompt:
    hidden_states, mask = text_encoder.encode(prompt, padding_side="left")
    video_features, audio_features = embeddings_processor.feature_extractor(...)
    atomic save:
      video_prompt_embeds
      prompt_attention_mask
      audio_prompt_embeds optional
```

Atomic save:

```text
tmp = output.with_suffix(".pt.tmp.<pid>")
torch.save(data, tmp)
tmp.replace(output)
```

### process_videos.py

```text
parse_resolution_buckets("WxHxF;..."):
  convert to [(F, H, W), ...]
  require W,H divisible by 32
  require F % 8 == 1

MediaDataset:
  read media paths from CSV/JSON/JSONL
  filter videos with fewer frames than smallest bucket
  image path:
    load RGB
    choose nearest bucket by aspect ratio, then more frames/larger area
    resize/crop
    normalize to [-1, 1]
    output [C, 1, H, W]
  video path:
    read up to max target frames
    choose nearest bucket
    resize/crop center or random
    trim frames
    normalize frames to [-1, 1]
    output [C, F, H, W]
  if with_audio:
    torchaudio.load video path
    trim/pad waveform to processed video duration

compute_latents:
  create rank-sharded dataloader
  skip existing video/audio outputs unless overwrite
  load video VAE encoder bf16
  if with_audio:
    force batch_size=1
    load audio VAE encoder fp32
    load AudioProcessor

  for batch:
    video_latents = encode_video(vae, video, tiling)
    save:
      latents [C, F_latent, H_latent, W_latent]
      num_frames, height, width, fps

    if with_audio and audio present:
      waveform -> mel -> audio VAE encoder
      save:
        latents [C, T, Freq]
        num_time_steps
        frequency_bins
        duration
```

### decode_latents.py

```text
LatentsDecoder:
  load video VAE decoder
  optionally load audio VAE decoder and vocoder

decode(latents_dir, output_dir):
  recurse *.pt
  load latent file
  if old patchified [seq_len, C]:
    reshape to [C, F, H, W]
  add batch, cast bf16
  decode with tiled or full decoder
  convert [1, C, F, H, W] -> [F, C, H, W] in [0,1]
  if one frame:
    save PNG
  else:
    save MP4 at stored fps or 24

decode_audio:
  if old patchified [seq_len, C]:
    reshape to [C, T, Freq]
  audio VAE decoder -> mel
  vocoder -> waveform
  save WAV
```

### inference.py

```text
parse args:
  checkpoint, text_encoder_path, optional lora_path
  prompt/negative_prompt
  height/width/frames/fps/steps
  guidance_scale
  STG scale/blocks/mode
  seed
  condition_image optional
  reference_video optional
  skip_audio
  output paths

load_model(...):
  transformer
  VAE encoder if image/reference conditioning needed
  video decoder
  audio decoder/vocoder if audio enabled
  text encoder

if lora_path:
  load safetensors
  strip "diffusion_model." prefix
  infer target module paths from ".lora_A/B." keys
  infer rank from first lora_A weight
  wrap transformer with PEFT LoraConfig(r=rank, alpha=rank)
  set PEFT model state dict

load condition image/reference video if provided
build GenerationConfig
ValidationSampler.generate(...)
save MP4 with optional audio
save separate WAV if requested
```

### caption_videos.py And captioning.py

```text
CaptionerType:
  qwen_omni
  gemini_flash

MediaCaptioningModel:
  caption(path, fps, include_audio, clean_caption) -> string
  supports_audio property
  helpers detect image/video extensions
  clean common VLM caption prefixes

QwenOmniCaptioner:
  model id: Qwen/Qwen2.5-Omni-7B
  loads Qwen2_5OmniThinkerForConditionalGeneration
  loads Qwen2_5OmniProcessor
  optional 8-bit quantization
  build chat with required Qwen system prompt
  if video and include_audio:
    apply_chat_template(load_audio_from_video=True, use_audio_in_video=True)
  generate deterministic text
  remove generated fake "Human" turns
  clean caption optionally

GeminiFlashCaptioner:
  model id: gemini-flash-lite-latest
  require GEMINI_API_KEY or GOOGLE_API_KEY
  upload file
  wait until processing complete
  generate content with default or custom instruction
  delete uploaded file
```

```text
caption_media:
  collect image/video files recursively or non-recursively
  load existing captions from TXT/CSV/JSON/JSONL
  skip existing unless override
  use ThreadPoolExecutor
  num_workers > 1 allowed only for Gemini cloud captioner
  save every SAVE_INTERVAL completions
  output paths are relative to output file directory
```

Default caption instruction asks for:

```text
[VISUAL]
[SPEECH]
[SOUNDS]
[TEXT]
```

Video-only instruction asks for:

```text
[VISUAL]
[TEXT]
```

### compute_reference.py

```text
compute_reference(images):
  if RGB:
    convert to grayscale
  normalize to [0,1]
  for each image:
    cv2.Canny(threshold1=100, threshold2=200)
  stack edge masks
  convert to 3 channels

process_media(input_path, output_json):
  output_json must already exist
  read dataset JSON from caption_videos.py
  for each media_path:
    reference_path = media_stem + "_reference" + suffix
    read video
    compute Canny frames in batches
    save reference video
    add reference_path field to JSON
```

### split_scenes.py

```text
create_detector(type):
  content -> ContentDetector
  adaptive -> AdaptiveDetector
  threshold -> ThresholdDetector
  histogram -> HistogramDetector

parse_timecode:
  frames: "123"
  seconds: "12.5s"
  timecode: "HH:MM:SS[.nnn]"

detect_and_split_scenes:
  open video through PySceneDetect
  create SceneManager and optional StatsManager
  add detector with threshold/min_scene_len/etc
  detect scenes with optional frame_skip/duration
  filter scenes shorter than requested duration
  truncate to max_scenes
  save stats if requested
  split with ffmpeg
  optionally save preview images and HTML report
```

## Pipeline CLI Args

Common parser behavior:

```text
basic_arg_parser:
  checkpoint or distilled_checkpoint
  gemma root
  prompt, output, seed
  --lora PATH [STRENGTH] repeated:
    resolves existing path
    stores LoraPathStrengthAndSDOps with Comfy prefix-removal map
  --enhance-prompt
  --offload none|cpu|disk
  --max-batch-size
  --quantization fp8-cast|fp8-scaled-mm:
    deferred resolution after checkpoint path is known
  --compile [KEY=VALUE...]:
    parses into CompilationConfig
```

Generation parser adds:

```text
--height
--width
--num-frames
--frame-rate
--image PATH FRAME_IDX STRENGTH [CRF] repeated
```

One-stage parser adds video/audio guidance:

```text
negative prompt
video cfg/stg/rescale/stg-blocks/a2v/skip-step
audio cfg/stg/rescale/stg-blocks/v2a/skip-step
```

Two-stage parser adds:

```text
--distilled-lora
--spatial-upsampler-path
```

HQ parser adds separate distilled LoRA strengths for stage 1 and stage 2.

## Config Files

### ltx2_av_lora.yaml

```text
strategy: text_to_video
with_audio: true
LoRA:
  rank: 32
  alpha: 32
  target modules:
    to_k
    to_q
    to_v
    to_out.0
first_frame_conditioning_probability: 0.5
learning_rate: 1e-4
max_train_steps: 2000
precision: bf16
timestep_sampler: shifted_logit_normal
validation:
  STG block: 29
```

### ltx2_v2v_ic_lora.yaml

```text
strategy: video_to_video
LoRA:
  rank: 32
  alpha: 32
  target modules include:
    attn1
    attn2
    ff
first_frame_conditioning_probability: 0.2
learning_rate: 2e-4
reference_latents enabled
validation:
  reference videos
  stg_v mode
checkpoint metadata:
  reference_downscale_factor
```

## Bench Package

`ltx-bench` is not part of generation/training semantics, but it documents
runtime performance expectations and stage boundaries.

### pytest Plugin

```text
pytest options:
  --bench
  --nsys
  --bench-mode timing|memory
  --bench-output
  --bench-warmup
  --bench-repeats
  --bench-gcs-upload
  --bench-gcs-bucket

bench_run fixture:
  calls ltx_bench.core.benchmark
  appends BenchmarkResult to session collection

sessionfinish:
  save_run(results)
  in memory mode:
    generate memory graphs for pipeline results
  optionally upload JSONL to GCS
```

### BenchmarkResult

```text
BenchmarkResult:
  bench_type
  model_name
  bench_mode
  timing:
    all_wall_times_ms
    all_gpu_times_ms
    median properties gpu_time_ms/wall_time_ms
  memory:
    peak_vram_mb
    peak_uss_mb
    peak_rss_mb
    peak_non_evictable_mb
    memory_timeline
    gpu utilization samples
  metadata:
    git commit/branch
    GPU name
    dtype
    resolution
    timestamp
    extra dict
```

### Benchmark Measurement

```text
benchmark(fn, warmup, repeats, bench_mode):
  timing mode:
    run warmups
    for repeat:
      CUDA synchronize before start
      CUDA event start/end
      wall perf_counter
    return median-ready timings

  memory mode:
    run warmups
    reset CUDA peak stats
    start MemoryTimelineTracker:
      background polls /proc/<pid>/smaps_rollup and CUDA allocated/reserved
    start GpuUtilizationTracker:
      background polls NVML every 100 ms
    run repeats
    stop trackers
    derive peak USS/RSS/non-evictable from peak USS sample
```

### Pipeline Instrumentation

```text
BenchInstrument:
  activate()
  patch(callable, region, aggregate=False)
  patch_tqdm()
  run benchmarked pipeline once
  deactivate() restores patches
  collect_stages(result)

patch_pipeline_stages(denoising_loop):
  patches:
    PromptEncoder build/encode/process
    DiffusionStage build/run
    denoising loop
    LoRA fusion single-GPU and multi-GPU
    video/audio decode
    spatial upsample
    image conditioner
    cleanup memory
    tqdm stats

patch_streaming_stages:
  provider get
  H2D copy
  weight pool init
  streaming builder build

patch_disk_streaming_stages:
  disk reads
  disk source
  lazy LoRA block fusion

patch_ram_streaming_stages:
  pinned source build
```

### Reports And Trends

```text
save_run:
  run_dir = output / git_commit or timestamp
  write {mode}_results.jsonl
  generate {mode}_REPORT.md
  merge same-name benchmarks by latest result

merge_reports:
  combine timing_results and memory_results by benchmark name
  render unified markdown

download_trend:
  read GCS bucket ltx-2-internal-bench-results
  collect latest runs for branch/mode
```

## Important Coupling Points

### LTX Denoising Is X0/Sigma-Centric

```text
model core predicts velocity
X0Model converts velocity -> denoised x0
samplers step in sigma space using denoised x0
trainer target is noise - x0
```

Any shared AnyFlow/LTX abstraction must not assume Wan-style:

```text
timestep: integer training index
r_timestep: second integer endpoint
model output: flow-map velocity between x_t and x_r
scheduler step: x_t - (t/T - r/T) * u
```

Those are Wan/AnyFlow adapter details, not universal model details.

### LTX Tokenizes Before Transformer

```text
VAE latent tensor -> patchifier -> Modality token tensor
conditioning may append tokens
transformer sees Modality objects
clear_conditioning before VAE decode
```

The shared abstraction should make tokenization and conditioning adapter-owned.

### Prompt Encoding Is Model-Specific

```text
Wan:
  UMT5 text encoder
  hidden states passed to Wan transformer
  negative embeddings can be pre-extracted

LTX:
  Gemma text encoder
  feature extractor plus connector
  video/audio contexts can differ
```

Prompt encoding belongs in a model adapter or conditioning adapter, not in the
algorithm loop.

### Codec Is Model-Specific

```text
Wan:
  Wan VAE latent channels/patching/time layout

LTX:
  Video VAE scale factors 8/32/32
  optional audio VAE and vocoder
  patchifier positions are explicit transformer inputs
```

### Guidance Is Also Model-Specific At The Batch Shape Level

```text
Wan CFG:
  often duplicate prompt embeddings and latents
  transformer receives timestep/r_timestep

LTX CFG/STG/modality guidance:
  creates multiple Modality requests
  can batch cond/uncond/perturbed/modality-isolated passes
  output is combined by MultiModalGuider
```

The common algorithm can ask for `denoise(state, condition, sigma_or_t)`;
the adapter should decide how many forward passes and what batch layout.

### Loader Should Be Reused, Not Rewritten

```text
LTX has:
  SingleGPUModelBuilder
  StreamingModelBuilder
  SequenceParallelBuilder
  TiledDataParallelBuilder
  QuantizationPolicy
  TransformerWeightTracker

An LTX AnyFlow integration should call these builders instead of manually
loading safetensors, applying LoRA, or reimplementing offload/quantization.
```

## Quirks And Risks

```text
process_captions.py:
  batch_size > 1 is accepted by CLI but forced to 1 because Gemma tokenizer
  path currently lacks batched tokenization support.

process_videos.py:
  with_audio forces batch_size=1.

process_dataset.py:
  scaled reference_downscale_factor with multiple resolution buckets is rejected
  to avoid ambiguous bucket matching.

decode_latents.py:
  supports old patchified latent files and new non-patchified files.

inference.py:
  LoRA target modules are inferred from checkpoint keys using full module paths;
  alpha is set equal to detected rank.

conditionings:
  appended reference/keyframe tokens must be cleared before decode.

multi-GPU sequence parallel:
  requires uniform token sharding; pads tokens and masks padded keys.

distributed video decoder:
  cannot combine MGPU temporal tiling with single-GPU temporal tiling.

streaming:
  block streaming relies on the checkpoint key prefix matching `blocks_prefix`
  and on module ops preserving meta parameter layout expectations.
```

## Minimal Semantic Summary

```text
LTX training:
  load precomputed VAE latents and pre-connector text features
  connector creates prompt context
  patchify video/audio latents to Modality tokens
  sample sigma
  noisy = (1 - sigma) * x0 + sigma * noise
  target velocity = noise - x0
  transformer predicts velocity
  masked MSE against target
  optional LoRA/PEFT save

LTX inference:
  encode prompt with Gemma + connectors
  build initial noisy latent states
  apply image/reference/audio/temporal conditioning by masks and appended tokens
  for sigma schedule:
    transformer velocity -> X0Model denoised x0
    combine cond/uncond/STG/modality predictions if guided
    post-process clean conditioned tokens
    Euler/Res2s/CFG++ step
  clear appended conditioning
  unpatchify latents
  VAE/vocoder decode
```
