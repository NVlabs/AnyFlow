# AnyFlow Wan Pseudocode

This file is a compact implementation-equivalent summary of the AnyFlow/Wan
code under `far/`, the AnyFlow configs under `options/`, `demo.py`, and the
conversion/data-preparation scripts. It intentionally keeps the Wan-specific
tensor contracts visible because those are the places a second model family
must either implement the same adapter contract or get a separate late branch.

## Source Scope

Covered files:

- Entry/demo/scripts: `far/main.py`, `demo.py`, `scripts/convert_model/convert_anyflow_to_diffusers.py`, `scripts/extract_negative_embedding.py`.
- Models/scheduler/pipelines: `far/models/*`, `far/schedulers/scheduling_flowmap_euler_discrete.py`, `far/pipelines/*`.
- Trainers: `far/trainers/trainer_wan_teacher.py`, `trainer_wan_anyflow_pretrain.py`, `trainer_wan_anyflow_onpolicy.py`, `trainer_far_wan_anyflow_pretrain.py`, `trainer_far_wan_anyflow_onpolicy.py`, `convert_lora_into_base.py`.
- Data/metrics/utils: all Python files under `far/data`, `far/data/web_dataset`, `far/metrics`, `far/utils`.
- Configs: all YAMLs under `options/train/anyflow` and `options/test/anyflow`.

## High-Level Algorithm

AnyFlow trains a video diffusion transformer to predict a flow-map velocity
between two endpoints `t` and `r`, instead of only predicting the standard
velocity from `x_t` to clean latents.

```text
given clean latent x0 and Gaussian noise eps:
    v = eps - x0
    x_t = t * eps + (1 - t) * x0
    model predicts u_theta(x_t, t, r, prompt)
    scheduler step from t to r:
        x_r = x_t - (t - r) * u_theta

pretrain target:
    estimate dF/dt by central difference through the same model
    target = v - (t - r) * dF/dt

on-policy stage:
    differentiably roll out the student for a random inference budget
    train generator with a DMD gradient from fake-score discriminator vs
    frozen real-score teacher
    train discriminator on generated samples with standard velocity loss
```

There are two architecture modes:

```text
bidirectional Wan:
    all frames are full-resolution latent patches
    transformer forward uses is_causal=False and no self-attention mask
    supports T2V inference and prefix context in rollout code

causal FAR-Wan:
    video latent frames are partitioned into chunks, e.g. [1,3,3,3,3,3,3,2]
    oldest chunks can be compressed by larger patch size, newest chunks stay full-res
    transformer forward uses causal chunk masks and optional KV cache
    supports T2V, I2V, V2V by treating image/video prefix frames as fixed context
```

## Registries

`far/utils/registry.py`:

```text
Registry(name):
    _obj_map = {}
    register(obj=None):
        if decorator form, register class/function by __name__
        assert no duplicate key
    get(name):
        return object or raise KeyError

global registries:
    PIPELINE_REGISTRY
    TRAINER_REGISTRY
    MODEL_REGISTRY
    DATASET_REGISTRY
    TRANSFORM_REGISTRY
```

Auto-import modules fill registries:

```text
far/models/__init__.py:
    import every *_model.py
    build_model(model_type) -> MODEL_REGISTRY[model_type]

far/pipelines/__init__.py:
    import every pipeline_*.py
    build_pipeline(pipeline_type) -> PIPELINE_REGISTRY[pipeline_type]

far/trainers/__init__.py:
    import every trainer_*.py
    build_trainer(trainer_type) -> TRAINER_REGISTRY[trainer_type]

far/data/__init__.py:
    import every *_dataset.py in far/data
    build_dataset(dataset_opt):
        copy options, pop "type", instantiate DATASET_REGISTRY[type](**opts)
    build_dataloader(dataset_opt):
        pop dataloader_cfg from original dict, build BaseDataLoader
```

`far/models/transformer_wan_model.py` only registers Diffusers'
`WanTransformer3DModel`; the AnyFlow code actually uses
`FAR_Wan_Transformer3DModel` for both bidirectional and FAR paths.

## Launcher And Training Engine

`far/main.py`:

```text
main:
    cfg = OmegaConf.load(config_path) merged with CLI overrides
    cfg = plain Python container
    if cfg.mode == "train": BaseTrainer(cfg).train()
    else: BaseTrainer(cfg).evaluate()
```

`BaseTrainer.__init__(cfg)`:

```text
store cfg
setup_dist_env()
setup_seed()
set_path_logger(cfg)
log full cfg

if mode in ["train", "eval"]:
    setup_model()
    build_eval_dataloader()
    wandb_logger = None
    global_step = "final"

if mode == "train":
    setup_wandb()
    setup_ema_model()
    build_train_dataloader()
    setup_optimizer()
    setup_lr_scheduler()
    global_step = 0
    resume_checkpoint()
    msg_logger = MessageLogger(cfg, global_step)
```

Distributed setup:

```text
dist_init():
    if already initialized: return
    try RANK/LOCAL_RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT:
        init nccl process group with 30 minute timeout
        set cuda device to LOCAL_RANK
    except any error:
        set env rank/world/local_rank to single-process defaults
        print "warning: dist not init"

BaseTrainer.setup_dist_env:
    dist_init()
    cudnn deterministic True, benchmark False
    dtype = bfloat16 if cfg.mixed_precision else float32
    device = cuda:current_device
    rank/world_size from env/dist

BaseTrainer.setup_seed:
    seed = cfg.manual_seed + rank
    seed random, numpy, torch CPU, torch CUDA

fsdp2_wrap(module, sharding_strategy="hybrid_full", mixed_precision=True,
           cpu_offload=False, transformer_block_clsname=None,
           sync_module_state=True):
    if sync_module_state:
        rank0 takes module.state_dict(), all other ranks use {}
    mixed precision policy:
        if mixed_precision:
            param_dtype = bfloat16
            reduce_dtype = float32
            cast_forward_inputs = False
        else:
            default MixedPrecisionPolicy()
    offload_policy = CPUOffloadPolicy if cpu_offload else OffloadPolicy
    world_size = env WORLD_SIZE
    gpus_per_node = env LOCAL_WORLD_SIZE default 1
    num_nodes = world_size // gpus_per_node
    if sharding_strategy in {"hybrid_full", "hybrid_zero2"}:
        device_mesh = init_device_mesh("cuda", (num_nodes, gpus_per_node),
                                      names=("replication","sharding"))
    else:
        device_mesh = init_device_mesh("cuda", (world_size,))
    if transformer_block_clsname:
        fully_shard every submodule whose type name matches it,
        reshard_after_forward=True, using same mesh/mp/offload policies
    fully_shard the root module with reshard_after_forward=True
    if sync_module_state:
        broadcast full CPU-offloaded state_dict from rank0 using FSDP state API
    return module

other dist_util helpers:
    is_main_process -> dist uninitialized or rank 0
    dist_barrier -> dist.barrier if initialized
    get_dist_rank -> int env RANK default 0
    get_world_size -> dist.get_world_size if initialized else 1
    destroy_process_group -> barrier then destroy if initialized
    check_video -> decord-load path and require a readable first frame
    all_ranks_path_exists -> all_reduce a CUDA scalar of check_video(path)
    reduce_loss -> all_reduce detached loss and divide by world size
```

Model setup:

```text
setup_model:
    train_cls = build_trainer(cfg.train.train_pipeline)
    train_pipeline = train_cls(**cfg.models, device=self.device, dtype=self.dtype)

setup_ema_model:
    if cfg.train.ema_decay:
        train_pipeline.set_ema_model(decay, warmup_step)
```

Data:

```text
build_train_dataloader:
    train_dataloader = build_dataloader(cfg.datasets.train)

build_eval_dataloader:
    build optional dataloaders:
        val -> self.val_dataloader
        val_i2v -> self.i2v_val_dataloader
        sample -> self.sample_dataloader
        sample_i2v -> self.i2v_sample_dataloader
        sample_v2v -> self.v2v_sample_dataloader
    missing entries become None

init_train_dataloader:
    epoch = global_step // len(train_dataloader.data_loader)
    batch_iter = global_step - epoch * len(data_loader)
    train_dataloader.set_state(epoch, batch_iter)
```

Optimizers/schedulers:

```text
setup_optimizer:
    optim_g.type must be AdamW
    optimizer_g trains train_pipeline.transformer params with requires_grad
    if cfg.train.optim_d exists:
        optimizer_d trains train_pipeline.discriminator params with requires_grad

setup_lr_scheduler:
    only "constant_with_warmup" supported
    lr_scheduler_g = transformers.get_constant_schedule_with_warmup
    optional lr_scheduler_d likewise
```

Train loop:

```text
while global_step <= cfg.train.total_iter:
    if global_step != 0 and global_step % save_eval_checkpoint_freq == 0:
        save_checkpoint("step_{global_step}", only_model_state_dict=True)

    if global_step % cfg.val.sample_freq == 0 and not skip_first_eval_at_step0:
        compute_metric = (global_step % cfg.val.eval_freq == 0 and global_step != 0)
        evaluate(compute_metric)

    log_dict = {}
    train_generator = global_step % discriminator_update_ratio == 0

    if train_generator:
        batch = train_dataloader.get_next_batch()
        optimizer_g.zero_grad(set_to_none=True)
        g_loss_dict = train_pipeline.train_step(batch, iters=global_step, train_generator=True)
        if max_grad_norm configured:
            clip train_pipeline.transformer params
        optimizer_g.step()
        lr_scheduler_g.step()
        if ema enabled:
            train_pipeline.ema.step(transformer, step=global_step)
    else:
        g_loss_dict = {}

    if optimizer_d exists:
        batch = train_dataloader.get_next_batch()
        optimizer_d.zero_grad(set_to_none=True)
        d_loss_dict = train_pipeline.train_step(batch, iters=global_step, train_generator=False)
        if max_grad_norm configured:
            clip discriminator params
        optimizer_d.step()
        lr_scheduler_d.step()

    global_step += 1

    every print_freq:
        log iter, lrs, losses, grad norms, step_time, cuda memory
        optionally wandb train/*

    every save_checkpoint_freq:
        save_checkpoint("checkpoint")

    every clean_cache_freq default 10:
        dist barrier, cuda empty_cache, gc.collect, barrier
```

Evaluation:

```text
evaluate(compute_metric=True):
    if sample_dataloader: train_pipeline.sample(sample_dataloader, cfg, global_step)
    if i2v_sample_dataloader: same
    if v2v_sample_dataloader: same
    clear cache

    if compute_metric and val_dataloader:
        train_pipeline.validate(val_dataloader, cfg, global_step)
        if cfg.val.eval_cfg exists:
            eval_info = train_pipeline.eval_performance(cfg, global_step)
            log and optional wandb eval/*
    clear cache

    if compute_metric and i2v_val_dataloader:
        train_pipeline.validate_i2v(...)
        if cfg.val.eval_cfg exists:
            eval_info = train_pipeline.eval_i2v_performance(...)
            log and optional wandb eval/*
    clear cache
```

Checkpointing:

```text
get_train_state(only_model_state_dict=False):
    include global_step and world_size
    if ema:
        include ema single full state for eval ckpt, else shard EMA state
    if only_model_state_dict:
        include full/cpu model_state_dict_g and return
    include FSDP model+optimizer state for generator
    include generator lr scheduler
    if discriminator:
        include FSDP model+optimizer state and lr scheduler for discriminator
    include Python/numpy/torch/cuda RNG states for this rank

resume_checkpoint:
    load_path = cfg.path.pretrain_network if set else cfg.path.models
    checkpoint_path = load_path/checkpoint
    if exists:
        load state with torch.distributed.checkpoint
        set global_step
        restore transformer/optimizer_g
        restore discriminator/optimizer_d if present
        restore EMA if present
        restore LR schedulers
        restore RNG states only if saved world_size == current world_size
    else:
        start new run

save_checkpoint("checkpoint"):
    save full train state to models/checkpoint_
    rank0 removes old temp, then moves checkpoint_ to checkpoint

save_checkpoint("step_N", only_model_state_dict=True):
    save model-only distributed checkpoint to models/step_N
    rank0 converts DCP to step_N.pt and removes DCP directory
```

## Data Loading

`BaseDataLoaderConfig`:

```text
batch_size_per_gpu=32
num_workers=0
drop_last=False
seed=0
shuffle=False
prefetch_factor=None
persistent_workers=False
shuffle_chunk_size=None
```

`DistributedRangedSampler`:

```text
init(dataset, num_replicas, rank, shuffle, seed, drop_last, num_samples, shuffle_chunk_size):
    num_samples = len(dataset) unless explicit
    num_samples_per_rank = floor(num_samples / replicas) if drop_last else ceil
    if shuffle_chunk_size:
        ranges = local rank contiguous ranges split into chunks
    epoch = 0
    iter_index = 0

__iter__:
    if shuffle:
        random permutation seeded by seed + epoch
        pad to replicas * samples_per_rank if not drop_last
        take this rank slice
        yield indices after iter_index
    elif shuffle_chunk_size:
        shuffle chunk order and shuffle inside each chunk
        skip completed items before iter_index
    else:
        yield contiguous rank slice after iter_index, wrapping modulo num_samples
```

`BaseDataLoader`:

```text
build sampler with world_size/rank
DataLoader(..., sampler=sampler, pin_memory=True, default_collate, seeded generator)
set_state(epoch, batch_index):
    sampler.set_epoch(epoch)
    sampler.set_iter_index(batch_index * batch_size_per_gpu)
    reset iterator
get_next_batch:
    next iterator
    on StopIteration: increment sampler epoch, recreate iterator, return first batch
```

Datasets:

```text
T2VTarDataset(meta_path, num_frames, data_dtype):
    inherits WebDataset(data_dir=None, meta_path=meta_path)
    if data_dtype == ".mp4":
        transform = Resize((480,832)) + Normalize([0.5]*3, [0.5]*3)

    __getitem__(index), with retry up to 3 random alternate indices:
        sample = self.dataset[index]
        if ".mp4":
            video_stream = sample[".mp4"]; annotation = sample[".json"]
            frames = VideoLoader_Imageio_Backend(video_stream).get_frames(num_frames, target_fps=16)
            assert frame count == num_frames
            pixel_values = torch(frames/255).permute(T,H,W,C -> T,C,H,W)
            pixel_values = resize+normalize to [-1,1]
            return {"pixel_values": pixel_values, "prompts": annotation["captions"][0]}
        if ".pth":
            latents = sample[".pth"]; annotation = sample[".json"]
            if num_frames set: latents = latents[:, :num_frames]
            return {"latents": latents, "prompts": annotation["captions"][0]}

PromptDataset(prompt_path, preprocess_cfg):
    load JSON list
    optional Resize(height,width)
    item:
        prompt = entry.prompt or read entry.prompt_file
        if entry.image:
            image = RGB PIL -> resize -> ToTensor -> unsqueeze time
            return index,prompt,image
        elif entry.video:
            decord read video, select frames by target_fps, take num_cond_frames
            convert to [T,C,H,W] float in [0,1], resize
            return index,prompt,video
        else:
            return index,prompt

VBenchT2VDataset(json_path, num_samples_per_prompt):
    load VBench prompt metadata
    duplicate each prompt num_samples_per_prompt times
    video_path = "{prompt_en}-{idx}.mp4"
    seed = global sample index

VBenchI2VDataset(json_path, image_dir, num_samples_per_prompt):
    same as VBenchT2VDataset
    item also prefixes image_name with image_dir
```

Video helpers:

```text
select_frame_indices(total_frames, original_fps, target_fps):
    accumulator_step = target_fps / original_fps
    start with frame 0
    for each source frame: accumulate; when >=1, select frame and subtract 1

VideoLoader_Imageio_Backend:
    can read path or BytesIO; BytesIO is written to temporary mp4
    count frames, get fps default 30
    get_frames(num_frames, target_fps):
        select frame indices and take first num_frames
        read imageio frames and stack numpy [T,H,W,C]

VideoLoader:
    decord path/BytesIO reader
    random_sample_frames supports interval and optional random_start
    get_contiguous_frames(num_frames) returns decord batch
```

WIDS/WebDataset:

```text
generate_meta(data_dir, cache_dir, save_path, processes):
    find all *.tar recursively
    for each tar:
        count unique basenames in tar
        record {"url": abs_tar_path, "nsamples": count, "filesize": size}
    write {"wids_version": 1, "shardlist": sorted(records)}

WebDataset(data_dir=None, meta_path=None, transformations="PIL"):
    choose meta_path directly or data_dir/wids-meta.json
    uuid = sha256(meta_path)[:8]
    dataset = ShardListDataset(
        meta_path,
        cache_dir="~/.cache/wids_cache/{user}-{uuid}",
        transformations=transformations,
        base=""
    )

ShardListDataset:
    if shards is path/IO:
        load and resolve dataset descriptor JSON
        descriptor can have immediate shardlist and nested datasets/source_url
        each shard must include url and nsamples
    cumulative shard lengths map global index -> shard index + inner index
    local cache path can come from explicit cache_dir/localname/env/default
    LRUShards opens IndexedTarSamples for each shard URL
    __getitem__:
        load sample from shard
        annotate __dataset__, __index__, __shard__, __shardindex__
        apply transformations, usually default_decoder

default_decoder:
    decode .txt/.cls/.json/.npy/.mp/msgpack/.pt/.pth/.pickle/.mp4/images
    .mp4 remains BytesIO for later video loader

IndexedTarSamples:
    open tar path/stream, optionally validate md5
    use MMIndexedTar by mmap by default, else TarFileReader
    group files by same basename
    __getitem__ returns {extension: BytesIO, "__key__": basename}

MMIndexedTar:
    mmap tar file
    walk tar headers manually, skipping pax headers
    index file names and byte offsets
    get_file(i) returns (name, BytesIO(data))

TarFileReader:
    fallback tarfile reader
    optionally load/save .index pickle of file names and offsets

download_and_open:
    as implemented asserts os.path.exists(remote), opens remote path directly,
    tracks open file objects, and does not download remote URLs in normal use
```

Tar utility:

```text
generate_tar(data_format, data_list, tar_path):
    for each (prefix, data):
        for each suffix:
            if mode is file_path: tar.add(data[suffix], arcname=prefix+suffix)
            if mode is data: serialize .json/.jpg/.npy/.npz/.pth into BytesIO
            create TarInfo with mtime/user/group and add file

SingleTarDataset:
    mmap a single tar and index samples by prefix/ext
    __getitem__ decodes .json/images/.npy/.mp4
    for .mp4:
        read target num_frames at target_fps
        require frame count and approximate aspect ratio
        resize/normalize to [-1,1] as sample["video"]
```

## FlowMapDiscreteScheduler

`far/schedulers/scheduling_flowmap_euler_discrete.py`:

```text
config:
    num_train_timesteps default 1000
    shift default 1.0
    weight_type default "gaussian"

__init__:
    set_timesteps(num_train_timesteps, device="cpu")
    set_train_weight(weight_type)

apply_shift(sigmas):
    if shift == 1: return sigmas
    return shift * sigmas / (1 + (shift - 1) * sigmas)

set_timesteps(num_inference_steps, device):
    timesteps = linspace(1, 0, num_inference_steps + 1)[:-1]
    timesteps = apply_shift(timesteps)
    self.timesteps = timesteps * num_train_timesteps

scale_noise(sample=x0, timestep=t_raw, noise=eps):
    t = t_raw / num_train_timesteps
    reshape t to broadcast over sample/noise dims
    return t * eps + (1 - t) * x0

step(model_output=u, timestep=t_raw, sample=x_t, r_timestep=r_raw):
    t = t_raw / num_train_timesteps
    r = r_raw / num_train_timesteps
    reshape t,r to broadcast over u dims
    prev_sample = sample - (t - r) * u
    return FlowMapEulerDiscreteSchedulerOutput(prev_sample)

set_train_weight(weight_type):
    if gaussian:
        y = exp(-2 * ((t - T/2) / T)^2)
        weights = (y - min(y)) * (T / sum(y-min(y)))
    if beta08:
        x = timesteps / T
        y = x^1.0 * (1-x)^0.5
        weights = y * (T / sum(y))
    if uniform:
        weights = ones_like(timesteps)

get_train_weight(timesteps):
    for each requested timestep, find closest self.timesteps index
    return precomputed weight on requested device

adaptive_weighting(loss, p=1, eps=1e-3):
    return loss / (loss.detach() + eps)^p
```

## Wan/FAR Transformer Model

`far/models/transformer_far_wan_model.py` modifies Diffusers Wan.

### Attention Helpers

```text
apply_rotary_emb(hidden_states, freqs):
    view hidden last dim as complex pairs in float64
    multiply by complex rotary freqs
    return real-flattened tensor cast back to original dtype

WanSelfAttnProcessor2_0(attn, hidden_states, encoder_hidden_states=None,
                        attention_mask=None, rotary_emb=None,
                        kv_cache=None, kv_cache_flag=None):
    if encoder_hidden_states is None: use hidden_states
    q,k,v = attn projections
    optional q/k norms
    reshape to [B, heads, seq, head_dim]

    if kv_cache:
        if kv_cache_flag.is_cache_step:
            split current k/v into compressed prefix and full suffix
            write into kv_cache["compressed_cache"] and kv_cache["full_cache"]
        else:
            prepend cached compressed tokens, cached full tokens, then current k/v

    if rotary_emb: apply to q and k
    if attention_mask is None:
        use scaled_dot_product_attention
    else:
        pad q/k/v sequence length to multiple of 128
        use compiled flex_attention with block_mask
        truncate output back to original query length
    reshape back to [B, seq, dim], output projection/dropout

WanCrossAttnProcessor2_0:
    q from hidden_states, k/v from encoder_hidden_states
    optional q/k norm, optional rotary, SDPA, output projection
```

### Embeddings

```text
WanImageEmbedding:
    FP32LayerNorm(in_features)
    FeedForward(in_features -> out_features, gelu)
    FP32LayerNorm(out_features)

WanTimeTextImageEmbedding:
    original one-time Wan conditioning
    forward_timestep(timestep [B,F], encoder_hidden_states, token_per_frame):
        flatten B*F
        Timesteps sinusoidal projection
        TimestepEmbedding -> temb
        SiLU + Linear -> timestep_proj of size inner_dim*6
        unflatten to [B,F,*] and repeat_interleave tokens per frame
    forward(timestep, r_timestep, encoder_hidden_states, image=None, far_cfg, clean_timestep, is_causal):
        if causal:
            embed full-frame timesteps with full_token_per_frame
            embed compressed-frame timesteps with compressed_token_per_frame
            optional clean_timestep appends a clean full-frame copy
            text_embedder projects text
            optional image_embedder projects image states
        else:
            embed all full frames with full_token_per_frame
            project text and optional image
        return temb, timestep_proj, projected text, projected image

    caveat:
        the clean_timestep branch calls forward_timestep with an argument shape
        that does not match this class's forward_timestep signature. In normal
        AnyFlow flow-map use, setup_flowmap_model replaces this class with
        WanTwoTimeTextImageEmbedding before clean_hidden_states is used.

WanTwoTimeTextImageEmbedding:
    flow-map conditioning replacement
    has time_embedder and delta_embedder
    deltatime_type:
        "r"   -> delta_timestep = r_timestep
        "t-r" -> delta_timestep = timestep - r_timestep
    forward_timestep(timestep, delta_timestep, token_per_frame):
        temb = time_embedder(sinusoidal(timestep))
        delta = delta_embedder(sinusoidal(delta_timestep))
        rt_emb = (1 - gate) * temb + gate * delta
        timestep_proj = Linear(SiLU(rt_emb))
        repeat per frame token count
    forward has same causal/full/compressed split as one-time embedder
```

`setup_flowmap_model()`:

```text
replace condition_embedder with WanTwoTimeTextImageEmbedding
copy original time_embedder into time_embedder and delta_embedder
copy time_proj, text_embedder, image_embedder
delete old embedder
```

### Rotary Position Embedding

```text
WanRotaryPosEmbed(attention_head_dim, patch_size, compressed_patch_size, max_seq_len):
    split head dim into temporal/spatial freq dimensions
    build 1D complex RoPE freqs for t,h,w

avg_pool_complex(freq, kernel_size, stride):
    average pool real and imaginary parts separately
    renormalize pooled complex values to unit magnitude

_forward_full_frame(num_frames, H_patches, W_patches):
    build full-res t/h/w frequency grid

_forward_compressed_frame(num_frames, H_compressed, W_compressed):
    downscale each 1D frequency axis by compressed_patch_size / patch_size
    build compressed t/h/w frequency grid

forward(far_cfg, clean_hidden_states=None, is_causal=True):
    if causal:
        full freqs for all total frames
        compressed freqs for all total frames
        take compressed freqs for first num_compressed_frames
        take full freqs for remaining frames
        flatten token grids
        if clean_hidden_states exists, append a second copy of full freqs
        return {"query": freqs[None,None], "key": same}
    else:
        full freqs for all frames only
```

### Transformer Block

```text
WanTransformerBlock.forward(hidden_states, encoder_hidden_states,
                            temb=timestep_proj, rotary_emb, attention_mask,
                            kv_cache=None, kv_cache_flag=None):
    scale_shift_table + temb -> 6 vectors:
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa
    self attention:
        norm1(hidden) * (1 + scale_msa) + shift_msa
        attn1(... rotary, mask, cache)
        residual add gated by gate_msa
    cross attention:
        optional norm2, attn2 over encoder_hidden_states
        residual add
    feed-forward:
        norm3(hidden) * (1 + c_scale_msa) + c_shift_msa
        ffn
        residual add gated by c_gate_msa
```

### FAR_Wan_Transformer3DModel

Config:

```text
patch_size default (1,2,2)
compressed_patch_size optional
full_chunk_limit optional
chunk_partition optional
num_attention_heads, attention_head_dim, in/out channels, text_dim, freq_dim,
ffn_dim, num_layers, qk norm, image_dim, added_kv_proj_dim, rope_max_seq_len
gate_value optional
deltatime_type optional
```

Constructor:

```text
inner_dim = heads * head_dim
rope = WanRotaryPosEmbed(...)
patch_embedding = Conv3d(in_channels -> inner_dim, kernel=stride=patch_size)
condition_embedder = WanTimeTextImageEmbedding(...)
blocks = num_layers WanTransformerBlock
norm_out = FP32LayerNorm
proj_out = Linear(inner_dim -> out_channels * prod(patch_size))
scale_shift_table = parameter [1,2,inner_dim]
if compressed_patch_size configured: setup_far_model()
if deltatime_type configured: setup_flowmap_model()
```

`setup_far_model()`:

```text
far_patch_embedding = Conv3d(kernel=stride=compressed_patch_size)
initialize far_patch_embedding weight by trilinear interpolation of original
patch_embedding weight from patch_size to compressed_patch_size
copy patch_embedding bias
recreate rope with compressed_patch_size
```

Patch/unpatch:

```text
_unpack_latent_sequence(latents [B,N,Cout*patch_area], num_frames, height, width, patch_size_spatial):
    reshape sequence to [B,T,C,H,W] reversing spatial patchify

forward_far_patchify(hidden_states [B,C,T,H,W], far_cfg, clean_hidden_states=None):
    split into compressed frames before num_compressed_frames and full frames after
    full frames -> patch_embedding -> flatten tokens
    if clean_hidden_states: patchify clean copy and append to full tokens
    compressed frames -> far_patch_embedding -> flatten tokens
    concat compressed tokens then full/noisy tokens then optional clean tokens

forward_far_patchify_inference(hidden_states):
    full patch_embedding only for current generated chunk
```

Causal mask:

```text
_build_causal_mask(far_cfg, clean_hidden_states, device, dtype):
    context tokens = num_compressed_frames * compressed_token_per_frame
    noise tokens = num_full_frames * full_token_per_frame
    optional clean tokens = same length as noise tokens
    real_seq_len = context + noise (+ clean)
    padded_seq_len = ceil(real_seq_len / 128) * 128
    frame_idx assigns each token a chunk id; padding gets 0

    if clean copy exists:
        base causal rule: q_chunk >= kv_chunk
        disallow padding
        disallow clean queries attending to noisy keys
        noisy queries may attend to noisy keys only in the same chunk/frame index
        disallow noisy queries attending to clean keys with same frame index
        return flex_attention block mask
    else:
        allow only q_chunk >= kv_chunk and non-padding
```

Forward dispatch:

```text
forward(*args, **kwargs):
    if kwargs.is_causal default True:
        if kv_cache exists:
            if kv_cache_flag.is_cache_step: return _forward_cache(...)
            else: return _forward_inference(...)
        else:
            return _forward_train(...)
    else:
        return _forward_bidirection(...)
```

Bidirectional forward:

```text
_forward_bidirection(hidden_states [B,F,C,H,W], timestep [B,F], r_timestep [B,F],
                     encoder_hidden_states, image_states=None, is_causal=False):
    rearrange to [B,C,F,H,W]
    far_cfg only contains total_frames, full_frame_shape, full_token_per_frame
    rotary_emb = full-frame RoPE
    patch_embedding all frames -> tokens
    condition_embedder(..., is_causal=False)
    optional concat image states before text states
    attention_mask = None
    run every block, optionally gradient checkpointed
    output conditioning:
        if temb is [B,seq,dim], use sequence-wise shift/scale
        else use batch-wise shift/scale
    norm_out, proj_out, unpatch to [B,F,C,H,W]
    return tuple or Transformer2DModelOutput
```

Causal training forward:

```text
_forward_train(hidden_states [B,F,C,H,W], chunk_partition, timestep, r_timestep,
               encoder_hidden_states, clean_hidden_states=None, clean_timestep=None):
    rearrange hidden and optional clean to [B,C,F,H,W]
    compute full_token_per_frame and compressed_token_per_frame
    total_chunks = len(chunk_partition)
    if total_chunks > full_chunk_limit:
        num_full_chunk = full_chunk_limit
        num_compressed_chunk = total_chunks - full_chunk_limit
    else:
        num_full_chunk = total_chunks
        num_compressed_chunk = 0
    far_cfg includes total frames, full/compressed frame counts, patch shapes,
    token counts, and chunk_partition
    attention_mask = _build_causal_mask(...)
    rotary_emb = rope(far_cfg, clean_hidden_states)
    hidden tokens = forward_far_patchify(...)
    temb,timestep_proj,text,image = condition_embedder(... clean_timestep)
    optional concat image+text
    run blocks with mask
    norm/proj output
    if clean copy existed: drop clean-copy tokens
    drop compressed context tokens
    unpatch remaining full/noisy tokens to [B,num_full_frames,C,H,W]
```

KV-cache encode forward:

```text
_forward_cache(hidden_states for generated prefix, chunk_partition, timestep=0, r=0,
               kv_cache, kv_cache_flag.is_cache_step=True):
    build far_cfg using full_chunk_limit - 1, so one cache slot is left for next chunk
    compute num_full_tokens and num_compressed_tokens to write
    build causal mask and RoPE
    patchify full prefix with compressed old chunks as needed
    condition embed
    run blocks; attention processor writes k/v into each layer's cache
    return None, kv_cache
```

KV-cache inference forward:

```text
_forward_inference(hidden_states for current chunk, chunk_partition up to current,
                   timestep, r_timestep, kv_cache, kv_cache_flag.is_cache_step=False):
    current hidden_states are only current full chunk
    total_chunks = 1 + num_cached_chunks
    determine how many cached chunks are compressed vs full
    set kv_cache_flag.num_cached_full_tokens and num_cached_compressed_tokens
    no attention mask; cache prepend supplies context
    patchify current chunk with full patch_embedding
    RoPE for full sequence; query RoPE sliced to current chunk length
    condition embed
    run blocks; attention processor prepends cached compressed/full k/v
    norm/proj/unpatch only current chunk frames
    return output, kv_cache
```

## Pipelines

Both pipelines clean prompts with `ftfy`, HTML unescape, whitespace collapse,
UMT5 tokenize/encode, and pad hidden states to `max_sequence_length`.

Shared prompt/latent helpers:

```text
_get_t5_prompt_embeds(prompt, num_videos_per_prompt, max_sequence_length, device, dtype):
    prompt list -> prompt_clean
    tokenizer(... padding=max_length, attention_mask)
    text_encoder(input_ids, mask).last_hidden_state
    trim each sample to real seq_len, pad back to max_sequence_length
    repeat for num_videos_per_prompt

encode_prompt(prompt, negative_prompt, do_cfg, prompt_embeds, negative_prompt_embeds):
    infer batch size
    if prompt_embeds missing: call _get_t5_prompt_embeds(prompt)
    if classifier-free guidance and negative missing:
        validate type/length
        encode negative prompt
    return prompt_embeds, negative_prompt_embeds

check_inputs:
    height,width divisible by 16
    callback tensor inputs must be in ["latents","prompt_embeds","negative_prompt_embeds"]
    prompt and prompt_embeds are mutually exclusive
    negative_prompt and negative_prompt_embeds mutually exclusive
    must provide prompt or prompt_embeds
    prompt/negative_prompt types must be str/list

prepare_latents(batch_size, channels, height, width, num_frames):
    num_latent_frames = (num_frames - 1) // vae_scale_factor_temporal + 1
    sample randn [B,C,T,H/scale,W/scale]
    rearrange to [B,T,C,H,W]

vae_encode(context_sequence raw in [0,1]):
    map to [-1,1]
    VAE encode to normalized latents
    return [B,T,C,H,W]

encode_latents(videos [B,T,C,H,W], sample):
    rearrange to [B,C,T,H,W]
    moments = vae._encode(videos)
    split mu/logvar
    normalize with vae.config.latents_mean and 1/latents_std
    if sample: DiagonalGaussianDistribution([mu, normalized logvar]).sample()
    else: mu
```

### WanAnyFlowPipeline

Bidirectional inference/training rollout:

```text
training_rollout(context_sequence=None, num_inference_steps, grad_timestep,
                 latents [B,T,C,H,W], prompt_embeds, negative_prompt_embeds,
                 guidance_scale=1):
    self._guidance_scale = guidance_scale
    if negative_prompt_embeds given:
        prompt_embeds = concat(uncond, cond)
    if context_sequence: context_length = context_sequence.shape[1]

    scheduler.set_timesteps(num_inference_steps)
    timesteps = scheduler.timesteps appended with 0

    inference_range(latents, timesteps_subset):
        for each adjacent t,r:
            if t == r: continue
            latent_model_input = concat(latents, latents) if cfg guidance else latents
            timestep = full [B,F] filled with t
            r_timestep = full [B,F] filled with r if use_mean_velocity else timestep
            if context_sequence:
                overwrite latent_model_input prefix with context_sequence
                timestep prefix = 0
                r_timestep prefix is not zeroed
                with deltatime_type="r", fixed context tokens still receive r/delta conditioning
            noise_pred = transformer(..., is_causal=False)[0]
            if cfg guidance:
                noise_uncond, noise_cond = chunk(noise_pred, 2)
                noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            latents = scheduler.step(noise_pred, t, latents, r).prev_sample
        return latents

    if grad_timestep is None:
        return inference_range(latents, full timesteps)
    else:
        run three ranges:
            [first timestep, grad_timestep]
            [grad_timestep, grad_timestep+1]
            [grad_timestep+1, final zero]
        no detach/no_grad boundary is inserted by the pipeline itself; all three
        coarse segments remain differentiable if called under grad mode
        if CFG negative embeddings are passed, code concatenates uncond/cond once
        at rollout entry and again in this grad_timestep branch, creating a
        likely prompt-batch mismatch
```

Public call:

```text
__call__(prompt, context_sequence=None, negative_prompt=None, height=480,width=832,
         num_frames=81, num_inference_steps=50, guidance_scale=1,
         num_videos_per_prompt=1, generator, latents, prompt_embeds,
         negative_prompt_embeds, output_type="np", max_sequence_length=512):
    check_inputs
    if num_frames % vae_temporal_scale != 1:
        round down then add 1; minimum 1
    infer batch_size from prompt/prompt_embeds
    prompt_embeds, negative = encode_prompt(... do_cfg = guidance_scale > 1)
    cast prompt embeddings to bfloat16
    init_latents = prepare_latents(... dtype float32) -> bfloat16 [B,T,C,H,W]
    if context_sequence:
        context_sequence = vae_encode(context_sequence raw tensor)
        context_length = context_sequence.shape[1]
    latents = training_rollout(...)
    if context_sequence: force final latents prefix = context_sequence
    rearrange to [B,C,T,H,W]
    if output_type != "latent":
        denormalize latents with vae mean/std
        vae.decode
        video_processor.postprocess_video
    maybe_free_model_hooks
    return WanPipelineOutput(frames=video)
```

### FARWanAnyFlowPipeline

FAR single-chunk inference:

```text
inference(num_inference_steps, guidance_scale, latents [B,current_chunk,C,H,W],
          prompt_embeds, negative_prompt_embeds, kv_cache, kv_cache_flag,
          grad_timestep, chunk_partition up to current chunk):
    if negative_prompt_embeds: prompt_embeds = concat(uncond, cond)
    scheduler timesteps appended with zero

    inference_range:
        for each t,r:
            latent_model_input = concat latents for CFG if needed
            timestep/r_timestep = [B,current_chunk] filled with t/r
            noise_pred, _ = transformer(
                hidden_states=latent_model_input,
                timestep=timestep, r_timestep=r_timestep,
                encoder_hidden_states=prompt_embeds,
                chunk_partition=chunk_partition,
                kv_cache=kv_cache,
                kv_cache_flag=deepcopy(kv_cache_flag),
                return_dict=False
            )
            CFG combine if needed
            latents = scheduler.step(noise_pred, t, latents, r).prev_sample
    if grad_timestep None: run full range
    else:
        run split ranges around grad_timestep with no detach/no_grad boundary
        if CFG negative embeddings are passed, the same double concat of
        uncond/cond prompt embeddings occurs as in WanAnyFlowPipeline
```

FAR rollout:

```text
training_rollout(context_sequence=None, num_inference_steps, grad_timestep,
                 latents [B,C,T,H,W], prompt_embeds, negative_prompt_embeds,
                 guidance_scale=1, use_kv_cache=True):
    self._guidance_scale = guidance_scale
    rearrange latents to [B,T,C,H,W]
    chunk_partition = transformer.config.chunk_partition
    assert T == sum(chunk_partition)

    full_token_per_frame = latent_H/patch_h * latent_W/patch_w
    compressed_token_per_frame = latent_H/compressed_h * latent_W/compressed_w

    if use_kv_cache:
        for each transformer layer:
            full_cache shape:
                [2, B_or_2B, heads,
                 full_chunk_limit * max(chunk_partition) * full_token_per_frame,
                 head_dim]
            compressed_cache shape:
                [2, B_or_2B, heads,
                 (num_chunks - full_chunk_limit + 1) * max_chunk * compressed_token_per_frame,
                 head_dim]
        kv_cache_flag = {"num_cached_chunks": 0, "is_cache_step": False}
    else:
        kv_cache = None; kv_cache_flag = None

    output = zeros_like(init_latents)

    if context_sequence:
        if "latent" key: context latents are [B,C,T,H,W] -> [B,T,C,H,W]
        else:
            assert raw frames count is 4n+1
            context latents = vae_encode(context_sequence["raw"])
        current_context_length = context latents length
        output prefix = context latents
        num_context_chunks = first chunk index whose cumulative frames cover context length
    else:
        num_context_chunks = 0

    for chunk_idx in range(num_chunks):
        if chunk_idx >= num_context_chunks:
            current noisy init latents = init_latents slice for this chunk
            pred_latents = inference(...,
                latents=current slice,
                chunk_partition=chunk_partition[:chunk_idx+1],
                kv_cache=kv_cache, kv_cache_flag=kv_cache_flag)
            output current slice = pred_latents

        if chunk_idx < num_chunks - 1:
            kv_cache = encode_kv_cache(... output prefix through current chunk ...)

    return output rearranged to [B,C,T,H,W]
```

Cache encoding:

```text
encode_kv_cache(kv_cache, kv_cache_flag, chunk_partition, chunk_idx,
                output [B,T,C,H,W], prompt_embeds, negative_prompt_embeds):
    kv_cache_flag.is_cache_step = True
    if CFG: prompt_embeds = concat(uncond, cond)
    latents = output prefix up to sum(chunk_partition)
    latent_model_input = duplicate for CFG and cast bfloat16
    timestep = r_timestep = zeros [B,prefix_frames]
    _, kv_cache = transformer(... chunk_partition, timestep=0, r=0,
                              kv_cache, deepcopy(kv_cache_flag),
                              return_dict=False)
    kv_cache_flag.num_cached_chunks += 1
    kv_cache_flag.is_cache_step = False
    return kv_cache
```

Public FAR call:

```text
__call__(..., show_progress=True, use_kv_cache=True):
    same prompt/latent prep as WanAnyFlowPipeline
    init_latents after prepare_latents [B,T,C,H,W] are rearranged to [B,C,T,H,W]
    latents = training_rollout(context_sequence, ..., latents=init_latents, ...)
    decode or return latent as in bidirectional pipeline
```

Implementation note: `show_progress` and public `use_kv_cache` are accepted by
`__call__`, but `__call__` does not pass `use_kv_cache` into
`training_rollout`. Also, `training_rollout(use_kv_cache=False)` would still
call `encode_kv_cache` later, so cache use is effectively required.

## Trainers

All trainer classes are `nn.Module, ConfigMixin` and are registered by name.

Shared Wan trainer setup patterns:

```text
load transformer:
    build_model(transformer_cfg.model_type).from_pretrained(model_name, subfolder="transformer")
    for AnyFlow trainers, if no deltatime_type:
        register gate_value/deltatime_type from flowmap_cfg
        setup_flowmap_model()
    for FAR trainers, if no compressed_patch_size:
        register far_config compressed_patch_size/full_chunk_limit/chunk_partition
        setup_far_model()
    optional PEFT LoRA:
        LoraConfig(r, alpha, target_modules=filter_learnable_module(...),
                   dropout=0, bias="none")
        get_peft_model(..., adapter_name="real")
        filter_learnable_module returns "all-linear" for that exact sentinel;
        otherwise it requires a list of substrings and only returns matching
        torch.nn.Linear module names. Non-linear modules are silently not LoRA
        targets through this helper.
    optional pretrained_path:
        state = torch.load(path)[pretrained_weight]
        load_state_dict(strict=False)
    optional param_names_to_optimize:
        parameters whose names include any listed keyword require_grad=True
        all others require_grad=False
    optional gradient checkpointing
    fsdp2_wrap(transformer, transformer_block_clsname="WanTransformerBlock")

load text encoder:
    tokenizer = AutoTokenizer.from_pretrained(model_name/tokenizer, use_fast=False)
    text_encoder = UMT5EncoderModel.from_pretrained(model_name/text_encoder)
    freeze and eval
    fsdp2_wrap(text_encoder, transformer_block_clsname="UMT5Block", sync_module_state=False)
    optional negative_embedding_path:
        load negative_prompt_embeds to device/dtype
        set drop_text_ratio

load VAE:
    AutoencoderKLWan.from_pretrained(model_name/vae)
    freeze/eval, move device/dtype

load scheduler:
    FlowMapDiscreteScheduler.from_pretrained(model_name/scheduler, **scheduler_cfg)

set_ema_model:
    ShardEMA(transformer, decay, warmup_steps)

encode_latents and encode_text_embedding:
    same VAE/text logic as pipelines, max text sequence length 512
```

`set_params_to_optimize`:

```text
for each named parameter:
    if any keyword is substring of name: requires_grad=True
    else: requires_grad=False
log trained/fixed names and parameter counts
```

`sample_timestep` for flow-map trainers:

```text
t1,t2 = random uniform [B]
t = max(t1,t2); r = min(t1,t2)

global_start_idx = rank * batch_size
total_global_bsz = world_size * batch_size
n_diffusion = round(diffusion_ratio * total_global_bsz)
n_consistency = round(consistency_ratio * total_global_bsz)

for each local sample:
    if global index < n_diffusion:
        r = t
        is_diffusion = True
    elif global index < n_diffusion + n_consistency:
        r = 0
    else:
        keep random r < t
return t,r,is_diffusion
```

### WanTeacherTrainer

Purpose: train a standard guided teacher with LoRA, not flow-map conditioning.

```text
train_step(batch):
    latents = batch.latents or VAE encode batch.pixel_values
    prompt_embeds = batch.prompt_embeds or text encode batch.prompts
    return pixel_loss(latents, prompt_embeds)

pixel_loss:
    transformer.train()
    with probability drop_text_ratio per sample:
        replace prompt_embeds with negative_embedding
    loss = train_bidirection(latents, prompt_embeds)
    loss.backward()
    return {"bidirection_loss": reduced loss}

train_bidirection:
    latents [B,C,T,H,W] -> [B,T,C,H,W]
    noise = randn_like(latents)
    t = logit_normal density sample [B], repeat per frame
    timesteps = apply_shift(t) * T_train
    broadcast random train_i2v from rank0
    if train_i2v < transformer_cfg.i2v_prob:
        timesteps[:,0] = 0
    noisy_latents = scheduler.scale_noise(latents, timesteps, noise)
    noise_pred = transformer(noisy_latents, timestep=timesteps,
                             r_timestep=timesteps, is_causal=False)[0]
    target = noise - latents
    if fuse_guidance_scale configured:
        noise_pred_uncond = transformer(... negative_embedding ...)[0]
        noise_pred = (noise_pred - (1-guidance)*noise_pred_uncond) / guidance
    loss = mean over all non-batch dims of (noise_pred - target)^2
    return mean batch loss
```

Sampling/eval:

```text
sample:
    if EMA exists: sample with EMA, then non-EMA
_sample_bidirectional:
    swap EMA into transformer if requested
    build cfg.val.val_pipeline, normally WanAnyFlowPipeline
    for each PromptDataset item, num_inference_steps, seed:
        detect task: image -> i2v, video -> v2v, else t2v
        context_sequence is raw tensor or None
        skip if all ranks already have valid video path
        run pipeline, draw red rectangle on context frames, export mp4
    restore EMA

validate:
    swap EMA if exists
    build val pipeline
    for each VBench item:
        save_path = visualization/validation/iter_N/samples/item.video_path
        skip if all ranks have valid video
        prompt = item.aug_prompt_en
        seed = item.seed
        run pipeline with num_vbench_inference_steps, export mp4
    restore EMA

eval_performance:
    VBenchEvaluator(...).evaluate(save_root_dir)
```

### Wan_AnyFlow_Pretrain_Trainer

Purpose: train bidirectional AnyFlow flow-map student.

```text
pixel_loss:
    transformer.train()
    optional per-sample text drop to negative_embedding
    loss = train_bidirection(latents, prompt_embeds, iters)
    loss.backward()
    return {"bidirection_loss": reduce_loss(loss)}

compute_central_difference(noisy_latents, latents, noise, t, r, prompt_embeds, guidance):
    u_func(x,t,r) = transformer(x, timestep=t, r_timestep=r,
                                encoder_hidden_states=prompt_embeds,
                                is_causal=False)[0]
    v = noise - latents
    t_plus = t + epsilon
    x_plus = noisy_latents + v * epsilon / num_train_timesteps
    pred_plus = u_func(x_plus, t_plus, r)
    t_minus = t - epsilon
    x_minus = noisy_latents - v * epsilon / num_train_timesteps
    pred_minus = u_func(x_minus, t_minus, r)
    return (pred_plus - pred_minus) / (2 * epsilon * guidance)

train_bidirection:
    latents [B,C,T,H,W] -> [B,T,C,H,W]
    noise = randn_like
    t,r,is_diffusion = sample_timestep(B)
    repeat t,r per frame
    t,r = apply_shift(*) * num_train_timesteps
    optional i2v: broadcast random; if < i2v_prob set t[:,0]=0
    noisy_latents = scheduler.scale_noise(latents, t, noise)
    noise_pred = transformer(noisy_latents, timestep=t, r_timestep=r,
                             is_causal=False)[0]
    if fuse_guidance_scale:
        guidance = configured scale
        noise_pred_uncond = transformer(... negative_embedding ...)[0]
        noise_pred = (noise_pred - (1-guidance)*noise_pred_uncond) / guidance
    else guidance=1
    dF_dt = compute_central_difference(...)
    target = (noise - latents) - (t-r)[...,None,None,None] * dF_dt
    loss_per_sample = mean((noise_pred-target)^2 over all non-batch dims)
    weight = scheduler.get_train_weight(t)
    loss_per_sample = mean over frames(loss_per_sample * weight)
    scale non-diffusion losses:
        gather losses and is_diffusion across ranks
        scale_weight = mean(global diffusion losses) / (local non-diffusion losses + 1e-5)
        loss[~is_diffusion] *= scale_weight
    return mean loss
```

Sampling/validation is the same as `WanTeacherTrainer`, but uses
`WanAnyFlowPipeline` and deletes invalid exported validation videos.

### FAR_Wan_AnyFlow_Pretrain_Trainer

Purpose: train causal FAR AnyFlow student, optionally co-training a bidirectional
teacher-style loss.

Setup differences:

```text
if transformer lacks compressed_patch_size:
    register far_config and setup_far_model()
flowmap setup same as Wan_AnyFlow_Pretrain_Trainer
```

Sample variable-length causal training window:

```text
sample_latents(latents [B,C,T,H,W], far_config):
    if random < long_context_training_ratio:
        start_chunkid = full_chunk_limit
        end_chunkid = len(chunk_partition)
    else:
        start_chunkid = full_chunk_limit
        end_chunkid = full_chunk_limit
    broadcast random num_sampled_chunks in [start_chunkid, end_chunkid]
    num_frames = sum(chunk_partition[:num_sampled_chunks])
    return latents[:, :, :num_frames], chunk_partition[:num_sampled_chunks]
```

Pixel loss:

```text
pixel_loss:
    optional text drop
    causal_loss = train_causal(latents, prompt_embeds, iters)
    causal_loss.backward()
    broadcast random forward_bidirectional
    if < bidirectional_modeling_prob:
        bidirection_loss = train_bidirection(latents, prompt_embeds)
        bidirection_loss.backward()
        return both reduced losses
    return causal loss only
```

FAR bidirectional co-training loss:

```text
train_bidirection:
    conventional diffusion velocity loss, not flow-map central difference
    latents -> [B,T,C,H,W]
    t = logit_normal, r_timestep=t
    noisy_latents = scheduler.scale_noise(latents, t, noise)
    noise_pred = transformer(... is_causal=False)[0]
    optional guidance distillation
    loss = mean((noise_pred - (noise-latents))^2)
```

Causal flow-map loss:

```text
train_causal:
    latents, chunk_partition = sample_latents(...)
    full_chunk_frame_limit = sum(last full_chunk_limit chunks)
    split latent sequence along time into:
        context_latents = older prefix
        latents = newest full_chunk_frame_limit frames to train
    latents -> [B,T,C,H,W]
    noise = randn_like(latents)
    t,r,is_diffusion = sample_timestep(B), repeat per trained frame
    t,r = apply_shift(*) * num_train_timesteps
    noisy_latents = scheduler.scale_noise(latents, t, noise)
    context_latents -> [B,T_context,C,H,W]
    context_timestep = zeros [B,T_context]

    noise_pred = transformer(
        hidden_states = concat(context_latents, noisy_latents),
        chunk_partition = sampled chunk_partition,
        timestep = concat(context_timestep, t),
        r_timestep = concat(context_timestep, r),
        clean_hidden_states = latents,
        clean_timestep = zeros_like(t),
        encoder_hidden_states = prompt_embeds,
        return_dict=False
    )
    optional guidance distillation uses same call with negative_embedding

    dF_dt = compute_central_difference(
        noisy_latents, latents, noise,
        context_latents, context_timestep, t, r, prompt_embeds, guidance,
        chunk_partition
    )
    target = (noise - latents) - (t-r) * dF_dt
    weighted MSE and non-diffusion scaling same as Wan AnyFlow pretrain
```

FAR central difference:

```text
u_func(noisy_latents,t,r):
    transformer(
        concat(context_latents, noisy_latents),
        chunk_partition,
        timestep=concat(context_timestep,t),
        r_timestep=concat(context_timestep,r),
        clean_hidden_states=latents,
        clean_timestep=zeros_like(t),
        encoder_hidden_states=prompt_embeds,
        return_dict=False
    )
then same plus/minus epsilon formula
```

FAR sampling/eval:

```text
sample:
    if EMA exists: sample with EMA, then non-EMA
_sample:
    build FARWanAnyFlowPipeline
    PromptDataset item handling:
        image -> context_sequence={"raw": item.image}, context_length=1
        video -> context_sequence={"raw": item.video}, context_length=video frames
        else None
    draw rectangle around context frames and export

validate:
    T2V VBench samples with FAR pipeline
validate_i2v:
    load image path from VBenchI2VDataset
    resize/ToTensor to [1,1,C,H,W] under {"raw": ...}
    run FAR pipeline and export
eval_performance/eval_i2v_performance:
    VBenchEvaluator or VBenchI2VEvaluator
```

### Wan_AnyFlow_OnPolicy_Trainer

Purpose: on-policy DMD stage for bidirectional AnyFlow.

Setup:

```text
inherit Wan_AnyFlow_Pretrain_Trainer setup for student transformer/text/vae/scheduler
if real_cfg:
    load frozen/fixed real_score model, optional LoRA, pretrained weights, FSDP wrap
if discriminator_cfg:
    load discriminator model, optional LoRA, pretrained weights
    set trainable params from discriminator_cfg.param_names_to_optimize
    optional gradient checkpointing, FSDP wrap
if dmd_scheduler_cfg:
    dmd_scheduler = FlowMapDiscreteScheduler.from_pretrained(..., **dmd_scheduler_cfg)
```

DMD gradient:

```text
_compute_kl_grad(noisy_latent [B,F,C,H,W], pred_video [B,F,C,H,W],
                 timesteps [B], prompt_embeds, normalization=True):
    repeat timesteps per frame
    fake score:
        noise_pred_fake = discriminator(noisy_latent, timestep=t, r_timestep=t,
                                        is_causal=False)[0]
        pred_fake_video = dmd_scheduler.step(noise_pred_fake, t, noisy_latent, zeros_like(t))
    real score:
        noise_pred_real_cond = real_score(... prompt_embeds ...)[0]
        pred_real_video_cond = dmd_scheduler.step(...)
        if real_guidance_scale:
            noise_pred_real_uncond = real_score(... negative_embedding ...)[0]
            pred_real_video = pred_real_cond + (pred_real_cond - pred_real_uncond) * scale
        else:
            pred_real_video = pred_real_cond
    grad = pred_fake_video - pred_real_video
    if normalization:
        normalizer = mean(abs(pred_video - pred_real_video), dims=[F,C,H,W])
        grad = grad / normalizer
    return nan_to_num(grad)
```

Implementation note: as written, `dmd_scheduler.step(...)` returns a
`FlowMapEulerDiscreteSchedulerOutput` object by default. The bidirectional
on-policy trainer subtracts these returned objects directly in `_compute_kl_grad`
rather than using `.prev_sample` or `return_dict=False`.

Generator loss:

```text
generator_loss(latents [B,C,T,H,W], prompt_embeds):
    transformer.train(); real_score.eval(); discriminator.eval()
    val_pipeline = build rollout_cfg.rollout_pipeline with same modules and copied scheduler
    sample_step = rank0-broadcast random choice from num_inference_steps_list
    grad_timestep = rank0-broadcast random integer in [0, sample_step)
    latents -> [B,T,C,H,W]
    pred_video = val_pipeline.training_rollout(
        latents = randn_like(latents),
        prompt_embeds = prompt_embeds,
        num_inference_steps = sample_step,
        grad_timestep = grad_timestep
    )
    with no_grad:
        t = random [B]
        timesteps = apply_shift(t) * num_train_timesteps
        clamp to optional min_timestep/max_timestep
        noisy_latent = dmd_scheduler.scale_noise(pred_video, timesteps, randn_like)
        grad = _compute_kl_grad(noisy_latent, pred_video, timesteps, prompt_embeds)
    dmd_loss = dmd_weight * mse(pred_video.double(),
                                (pred_video.double() - grad.double()).detach())
```

Discriminator loss:

```text
discriminator_loss(latents [B,C,T,H,W], prompt_embeds):
    transformer.eval(); real_score.eval(); discriminator.train()
    val_pipeline = rollout pipeline
    sample random sample_step and grad_timestep
    latents -> [B,T,C,H,W]
    with no_grad:
        pred_video = val_pipeline.training_rollout(latents=randn_like(latents), ...)
        latents = pred_video
    noise = randn_like(latents)
    t = logit_normal [B], repeat per frame
    timesteps = apply_shift(t) * train timesteps, optional clamp
    noisy_latents = dmd_scheduler.scale_noise(latents, timesteps, noise)
    noise_pred = discriminator(noisy_latents, timestep=timesteps,
                               r_timestep=timesteps, is_causal=False)[0]
    target = noise - latents
    return mean frame-wise MSE
```

Train step:

```text
train_step(batch, train_generator=True):
    get latents and prompt_embeds
    if train_generator:
        generator_loss on first dmd_batch_size samples; backward
        if dmd_cfg.cotrain_forward_kl default True:
            also pixel_loss(latents, prompt_embeds, iters) from pretrain trainer
        return losses
    else:
        discriminator_loss on first dmd_batch_size samples; backward
        return discriminator_loss
```

### FAR_Wan_AnyFlow_OnPolicy_Trainer

Same algorithm as bidirectional on-policy, inheriting
`FAR_Wan_AnyFlow_Pretrain_Trainer`, with layout differences:

```text
generator_loss:
    receives latents [B,C,T,H,W]
    passes randn_like(latents) directly to FARWanAnyFlowPipeline.training_rollout
    pred_video returned [B,C,T,H,W]

_compute_kl_grad:
    noisy_latent/pred_video are [B,C,F,H,W]
    rearrange noisy_latent to [B,F,C,H,W] before discriminator/real_score
    scheduler step is called with default return_dict=True, then the returned
    object is passed to einops.rearrange as if it were a tensor

discriminator_loss:
    rollout returns [B,C,T,H,W]
    then latents -> [B,T,C,H,W] before adding noise and calling discriminator

train_step:
    same generator/discriminator split
    logged losses use float(loss.detach()) rather than reduce_loss
```

## Model Export And Demo

`scripts/convert_model/convert_anyflow_to_diffusers.py`:

```text
ConvertAnyflowToDiffusersConfig:
    model_type in {
        AnyFlow-FAR-Wan2.1-1.3B-Diffusers,
        AnyFlow-FAR-Wan2.1-14B-Diffusers,
        AnyFlow-Wan2.1-T2V-1.3B-Diffusers,
        AnyFlow-Wan2.1-T2V-14B-Diffusers
    }
    model_path: .pt with "ema"
    model_save_dir

build_causal_pipeline(model_type, model_path):
    far_config = full_chunk_limit=3, chunk_partition=[1,3,3,3,3,3,3,2],
                 compressed_patch_size=[1,4,4]
    map model_type to Wan-AI/Wan2.1-T2V-{1.3B|14B}-Diffusers
    load FAR_Wan_Transformer3DModel from base transformer
    register FAR config and setup_far_model()
    register deltatime_type="r", gate_value=0.25 and setup_flowmap_model()
    load torch.load(model_path)["ema"] strictly into transformer
    move transformer cuda bfloat16
    scheduler = FlowMapDiscreteScheduler(shift=5, num_train_timesteps=1000)
    pipeline = FARWanAnyFlowPipeline.from_pretrained(base, transformer, scheduler)
    move cuda
    return pipeline

build_bidirectional_pipeline:
    same base map, no FAR config
    setup_flowmap_model, load ema, FlowMapDiscreteScheduler(shift=5)
    pipeline = WanAnyFlowPipeline.from_pretrained(...)

main:
    append model_type to model_save_dir
    build causal if "FAR" in model_type else bidirectional
    pipeline.save_pretrained(model_save_dir)
```

`demo.py`:

```text
DemoConfig:
    model_path required, task_type default "t2v", save_dir required

if "AnyFlow-FAR" in model_path:
    load FAR_Wan_Transformer3DModel from model_path/transformer
    FARWanAnyFlowPipeline.from_pretrained(model_path, transformer)
    to cuda bfloat16
    if t2v:
        hardcoded elephant prompt
        generate 480x832, 81 frames, 4 steps, seed 0
        export demo_t2v.mp4
    if ti2v:
        load assets/evaluation/example/images/1.jpg
        resize/ToTensor to [1,1,C,H,W]
        context_sequence={"raw": image}
        hardcoded robot prompt
        generate, draw context rectangle length 1, export demo_ti2v.mp4
    if tv2v:
        load assets/evaluation/example/videos/2.mp4 with decord
        select 25 conditioning frames at 16 fps
        resize to [1,T,C,H,W]
        context_sequence={"raw": frames}
        generate, draw rectangle length 25, export demo_tv2v.mp4

elif "AnyFlow-Wan" in model_path:
    load FAR_Wan_Transformer3DModel
    WanAnyFlowPipeline
    only t2v supported
```

`scripts/extract_negative_embedding.py`:

```text
hardcoded:
    dtype = bfloat16
    device = cuda
    model_type = "ltx2"
    there is no CLI/config parser; the Wan branch is inactive unless edited

if model_type == "wan":
    negative_prompt_cn and negative_prompt_en strings are defined
    load WanPipeline.from_pretrained("experiments/pretrained_models/Wan2.2-TI2V-5B-Diffusers")
    encode empty prompt with negative_prompt_en, max_sequence_length=512
    save {"negative_prompt_embeds": tensor.cpu()} to wan_negative_embeddings_en.pth

if model_type == "ltx2":
    load LTX2Pipeline
    encode empty prompt with LTX2 negative prompt
    run pipe.connectors(...) using tokenizer padding side
    save {
        "connector_negative_prompt_embeds": tensor.cpu(),
        "connector_negative_attention_mask": mask.cpu()
    }
```

`far/trainers/convert_lora_into_base.py`:

```text
merge_lora_weights(lora_state_dict, rank=256, alpha=256, lora_type="LoRA"):
    for each base_layer key:
        find matching lora_A.real and lora_B.real
        if absent, keep base layer without ".base_layer"
    skip standalone LoRA keys
    for each pair:
        if bias vector: base + alpha/rank * (A @ B).squeeze()
        else: base + alpha/rank * (B @ A)
        strip ".base_layer"
    strip "base_model.model." prefix
    return merged state dict

main:
    checkpoint = torch.load(load_path)[weight_type]
    save {weight_type: merged} to save_path
```

## Evaluation Metrics

```text
VBenchEvaluator:
    sets VBENCH_CACHE_DIR=experiments/pretrained_models/vbench
    dimensions = 16 VBench T2V dimensions
    evaluate(result_dir):
        for each dimension:
            if existing vbench_info/{dimension}_eval_results.json:
                read cached score
            else:
                evaluator.evaluate(videos_path=result_dir/samples, local=True)
        quality_score =
            normalized subject/background/motion/temporal_flickering +
            0.5*dynamic_degree + aesthetic + imaging, divided by 6.5
        semantic_score =
            normalized object/multiple/human/color/spatial/scene/appearance/
            temporal/overall, divided by 9
        overall_score = 0.2*semantic + 0.8*quality

VBenchI2VEvaluator:
    dimensions = camera_motion, i2v_subject, i2v_background,
                 subject_consistency, motion_smoothness, background_consistency,
                 dynamic_degree, aesthetic_quality, imaging_quality
    quality_score = normalized subject/background/motion + 0.5*dynamic +
                    aesthetic + imaging, divided by 5.5
    i2v_score = i2v_subject + i2v_background + 0.1*camera_motion, divided by 2.1
    overall_score = 0.5*i2v + 0.5*quality
```

## Config Matrix

Common train/eval defaults:

```text
manual_seed: 0
mixed_precision: true
train data: T2VTarDataset, assets/data/meta/vidprom_dummy/raw.json,
            num_frames=81, data_dtype=.mp4
sample prompts: assets/evaluation/eval_caption_t2v.json at 480x832
negative prompt embedding: assets/negative_embedding/wan_negemb_cn.pth
scheduler shift: 5.0
flowmap gate_value: 0.25
flowmap deltatime_type: r
diffusion_ratio: 0.5
consistency_ratio: 0.25
epsilon: 5
LoRA rank/alpha: 256/256
negative prompt string is the long Chinese Wan negative prompt
```

Teacher configs:

```text
train_wan{1b,14b}_teacher_shift5_81f_480p_lr5e-5:
    train_pipeline: WanTeacherTrainer
    model: experiments/pretrained_models/Wan2.1-T2V-{1.3B,14B}-Diffusers
    LoRA targets: attn1 q/k/v/out, ffn net.0.proj, ffn net.2
    train params: lora_A/lora_B
    i2v_prob: 0
    drop_text_ratio: 0.1
    optimizer AdamW lr 5e-5 betas [0.9,0.95], wd 0
    EMA 0.999 after 1000 warmup
    warmup_iter 1000
    total_iter: 6000 for 1.3B, 4000 for 14B
    per-GPU batch: 2 for 1.3B, 1 for 14B
    val_pipeline: WanAnyFlowPipeline
    validation sample steps [24], guidance 3.0
```

Bidirectional AnyFlow pretrain configs:

```text
train_pipeline: Wan_AnyFlow_Pretrain_Trainer
model path: Wan2.1 T2V 1.3B or 14B
LoRA targets also include delta_embedder and time_embedder
train params: lora_A/lora_B
text fuse_guidance_scale: 3.0
scheduler weight_type: beta08
optimizer lr 5e-5, EMA 0.999, warmup 1000
total_iter 6000 (1.3B) or 4000 (14B)
val_pipeline: WanAnyFlowPipeline
validation sample steps [4,24], guidance 1.0
```

FAR causal pretrain configs:

```text
train_pipeline: FAR_Wan_AnyFlow_Pretrain_Trainer
far_config:
    full_chunk_limit: 3
    chunk_partition: [1,3,3,3,3,3,3,2]
    compressed_patch_size: [1,4,4]
    long_context_training_ratio: 0.5
train params: lora_A/lora_B/far_patch_embedding
bidirectional_modeling_prob: 0.1
otherwise same optimizer/scheduler/EMA as bidirectional pretrain
val_pipeline: FARWanAnyFlowPipeline
```

Bidirectional on-policy configs:

```text
train_pipeline: Wan_AnyFlow_OnPolicy_Trainer
student pretrained_path:
    experiments/train_wan{1b,14b}_student.../models/step_{6000,4000}.pt
real_score and discriminator pretrained_path:
    experiments/train_wan{1b,14b}_teacher.../models/step_{6000,4000}.pt
student LoRA targets include delta/time embedders
real/discriminator LoRA targets exclude delta/time embedders
rollout_pipeline: WanAnyFlowPipeline
num_inference_steps_list: [2,4,8,16,50]
dmd_weight: 1.0
dmd_batch_size: 2 for 1.3B, 1 for 14B
real_guidance_scale: 3.0
AdamW generator/discriminator lr 2e-6, betas [0.0,0.999]
EMA 0.99 after 200 warmup
warmup_iter 0, total_iter 1200
sample_freq 200, eval_freq 400 for 1.3B or 800 for 14B
num_vbench_inference_steps: 4
```

FAR on-policy configs:

```text
train_pipeline: FAR_Wan_AnyFlow_OnPolicy_Trainer
student pretrained from FAR pretrain
real_score and discriminator pretrained from bidirectional teacher
far_config same as FAR pretrain
bidirectional_modeling_prob: 0
rollout_pipeline: FARWanAnyFlowPipeline
sample_i2v: eval_caption_i2v.json
sample_v2v: eval_caption_v2v.json with num_cond_frames=25,target_fps=16
otherwise same DMD optimizer/EMA settings as bidirectional on-policy
```

Eval configs:

```text
mode: eval
trainer class still uses OnPolicy trainer types to instantiate model/pipeline wrappers
model_name points to exported AnyFlow-* Diffusers directories
T2V eval uses VBenchT2VDataset and PromptDataset
FAR eval additionally samples i2v and v2v; 14B FAR eval also includes val_i2v
sample_cfg num_inference_steps: [2,4,8,16,32]
num_vbench_inference_steps: 4
dmd_batch_size: 2 for 1.3B, 1 for 14B
eval_freq: 400 for 1.3B, 800 for 14B
FAR eval has far_config in transformer_cfg
```

## Wan-Specific Coupling Points

These are the main places the implementation is tied to Wan and must be
abstracted carefully for LTX2 or any other model:

```text
1. Model class contract:
   transformer must accept hidden_states in Wan latent layout:
       bidirectional: [B,F,C,H,W], is_causal=False
       FAR causal train/infer: [B,F,C,H,W] plus chunk_partition, clean_hidden_states,
                              timestep/r_timestep per frame, optional kv_cache
   transformer must return velocity/noise prediction in matching latent layout.

2. Flow-map conditioning:
   Wan-specific implementation replaces WanTimeTextImageEmbedding with
   WanTwoTimeTextImageEmbedding and copies Wan modules.
   A second model should expose a model-local way to condition on (t,r) or delta.

3. FAR compression:
   implemented inside FAR_Wan_Transformer3DModel via far_patch_embedding,
   compressed_patch_size, chunk_partition, causal masks, and Wan attention cache.
   This is not currently a generic causal-video adapter.

4. VAE/text contracts:
   code assumes AutoencoderKLWan normalization fields:
       latents_mean, latents_std, z_dim, scale_factor_temporal, scale_factor_spatial
   and UMT5 tokenizer/text_encoder returning last_hidden_state with mask.

5. Negative embeddings:
   Wan trainers expect "negative_prompt_embeds".
   LTX2 extraction script saves connector_negative_prompt_embeds and attention mask,
   so trainer/pipeline APIs need a conditioning object rather than a bare tensor.

6. Pipeline duplication:
   WanAnyFlowPipeline and FARWanAnyFlowPipeline duplicate prompt/VAE/decode logic.
   They differ mainly in rollout strategy and transformer call shape.

7. Trainer duplication:
   pretrain/on-policy duplicate setup, encode latents/text, DMD loss, sample/eval.
   Differences are architecture strategy (bidirectional vs FAR causal) and tensor layout.

8. FSDP wrapping:
   hardcoded block class names "WanTransformerBlock" and "UMT5Block", plus
   a default hybrid_full FSDP2 policy with bf16 parameters, fp32 reductions,
   cast_forward_inputs=False, reshard_after_forward=True, rank0 state
   broadcast, and a mesh derived from WORLD_SIZE/LOCAL_WORLD_SIZE.
   A generic model adapter needs to provide shardable block class names and
   either accept or override these policies.

9. LoRA target selection:
   configs name Wan module paths like attn1.to_q and ffn.net.0.proj.
   filter_learnable_module only returns matching torch.nn.Linear module names
   unless target_module_name is the exact "all-linear" sentinel. New models
   need model-specific target mapping or adapter-supplied defaults, especially
   if useful adaptation modules are not Linear layers.

10. Config keys:
   many trainer methods read transformer_cfg.i2v_prob,
   transformer_cfg.far_config, transformer_cfg.bidirectional_modeling_prob,
   text_encoder_cfg.fuse_guidance_scale, and flowmap_cfg directly.
```

## Implementation Quirks To Preserve Or Fix Deliberately

```text
- FARWanAnyFlowPipeline.__call__ accepts use_kv_cache but does not pass it to
  training_rollout; training_rollout also assumes cache exists when encoding
  after each chunk.

- On-policy _compute_kl_grad subtracts values returned by scheduler.step()
  without unwrapping .prev_sample in the bidirectional trainer. The FAR trainer
  goes further and passes the scheduler output object to einops.rearrange as if
  it were a tensor.

- In both pipeline training_rollout methods, when grad_timestep is not None and
  CFG negative embeddings are supplied, prompt embeddings are concatenated once
  at function entry and again inside the grad_timestep branch.

- Bidirectional prefix context only zeros timestep for fixed context frames.
  It does not zero r_timestep, so with deltatime_type="r" the context prefix
  still receives nonzero r/delta conditioning.

- WanTimeTextImageEmbedding has a clean_timestep call signature that appears
  incompatible with its own forward_timestep signature, but flow-map trainers
  replace it with WanTwoTimeTextImageEmbedding before clean_hidden_states usage.

- dist_util.all_ranks_path_exists and reduce_loss assume a real initialized
  process group and CUDA tensor; they are not safe single-process fallbacks.

- build_dataloader pops dataloader_cfg from the input dataset config dict.

- WIDS download_and_open currently asserts that the remote path already exists,
  so remote URL schemes are effectively not downloaded in this version.

- `compute_file_md5sum` is defined twice in wids.py.

- logger_util.WANDB_CONFIG defines `group` twice.
```
