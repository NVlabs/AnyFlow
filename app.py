"""AnyFlow 2.0 - 4-step MiniMax-H3 text-to-video-audio and reference-to-video-audio (Gradio Space).

Set ANYFLOW2_MOCK=1 to run the interface without a GPU: Generate then returns a bundled sample clip.
"""

from __future__ import annotations

import functools
import gc
import hashlib
import html
import json
import os
import pathlib
import random
import tempfile
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MOCK = os.environ.get("ANYFLOW2_MOCK", "0") == "1"

if not MOCK:
    import spaces  # noqa: F401  (must be imported before torch on ZeroGPU)

import gradio as gr  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent
os.chdir(ROOT)
gr.set_static_paths(paths=[ROOT / "examples", ROOT / "assets"])

T2VA_EXAMPLES = json.loads((ROOT / "examples_t2va.json").read_text())
REF2VA_EXAMPLES = json.loads((ROOT / "examples_ref2va.json").read_text())

HEIGHT, WIDTH, NUM_FRAMES, FPS, NUM_STEPS = 768, 1344, 124, 24, 4
DEFAULT_SEED = 1
MAX_SEED = 2**31 - 1
MAX_REF_IMAGES = 4
CANVAS_LABEL = "1344x768 · 16:9 full"

PAPER_URL = "https://arxiv.org/abs/2612.05524"
PAGE_URL = "https://nvlabs.github.io/AnyFlow/2.0/"
CODE_URL = "https://github.com/NVlabs/AnyFlow"
MODELS_URL = "https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections"
LORA_REPO = "dc-ai/AnyFlow2-LoRA-Collections"
CONDITIONER_SPACE = os.environ.get("CONDITIONER_SPACE", "multimodalart/qwen3vl-conditioner")
GPU_SIZE = os.environ.get("GPU_SIZE", "xlarge")
GPU_DURATION_T2VA = int(os.environ.get("GPU_DURATION_T2VA", "240"))
GPU_DURATION_REF2VA = int(os.environ.get("GPU_DURATION_REF2VA", "460"))

# ----------------------------------------------------------------------------------------------------------------------
# Models: split architecture (remote Qwen3-VL conditioner + local merged-LoRA H3 transformers on ZeroGPU xlarge)
# ----------------------------------------------------------------------------------------------------------------------

pipelines = {}

if not MOCK:
    import subprocess
    import sys

    import av
    import numpy as np
    import torch
    from gradio_client import Client, handle_file
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image
    from safetensors.torch import load_file

    code_dir = ROOT / "AnyFlow"
    if not code_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", CODE_URL + ".git", str(code_dir)], check=True)
        subprocess.run(["git", "-C", str(code_dir), "sparse-checkout", "set", "AnyFlow2.0/anyflow"], check=True)
    sys.path.insert(0, str(code_dir / "AnyFlow2.0"))

    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio  # noqa: E402
    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference, MiniMaxH3VideoReference  # noqa: E402
    from peft import LoraConfig, get_peft_model  # noqa: E402

    from anyflow.models import set_model_attention_backend  # noqa: E402
    from anyflow.models.transformer_minimax_h3_anyflow2_model import MiniMaxH3AnyFlow2Transformer3DModel  # noqa: E402
    from anyflow.pipelines.pipeline_minimax_h3_anyflow2 import MiniMaxH3AnyFlow2T2VAPipeline  # noqa: E402
    from anyflow.pipelines.pipeline_minimax_h3_ref2va_anyflow2 import MiniMaxH3AnyFlow2Ref2VAPipeline  # noqa: E402
    from anyflow.schedulers.scheduling_h3_flowmap_euler_discrete import H3FlowMapDiscreteScheduler  # noqa: E402
    from anyflow.utils.lora_util import filter_learnable_module  # noqa: E402
    from anyflow.utils.vis_util import encode_video  # noqa: E402

    def _set_attn_backend(transformer):
        for backend in ("_native_cudnn", "native"):
            try:
                set_model_attention_backend(transformer, backend)
                return
            except Exception:
                continue

    def load_merged_transformer(subfolder, lora_file):
        transformer = MiniMaxH3AnyFlow2Transformer3DModel.from_pretrained(
            model_path, subfolder=subfolder, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        transformer.setup_continuous_basis_model(num_horizon_basis=128, video_shift=12.0, audio_shift=3.0)
        _set_attn_backend(transformer)
        transformer = get_peft_model(
            transformer,
            LoraConfig(
                r=256,
                lora_alpha=256,
                target_modules=filter_learnable_module(transformer, ["attn", "ff", "proj_out"]),
                lora_dropout=0.0,
                bias="none",
            ),
            adapter_name="real",
            autocast_adapter_dtype=False,
        )
        state = torch.load(hf_hub_download(LORA_REPO, lora_file), map_location="cpu", weights_only=True, mmap=True)["ema"]
        missing, unexpected = transformer.load_state_dict(state, strict=False)
        if unexpected or any("lora_" in key for key in missing):
            raise ValueError(f"LoRA weights do not match the transformer: missing={missing}, unexpected={unexpected}")
        del state
        transformer = transformer.merge_and_unload()
        transformer.requires_grad_(False).eval()
        gc.collect()
        return transformer

    model_path = snapshot_download(
        "MiniMaxAI/MiniMax-H3",
        allow_patterns=["*.json", "transformer/*", "transformer_ref/*", "vae/*", "audio_vae/*", "scheduler/*", "audio_scheduler/*"],
        ignore_patterns=["FL2VA/*", "Ref2VA/*", "text_encoder/*"],
    )
    vae = AutoencoderKLMiniMaxH3.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.bfloat16)
    vae.set_attention_backend("native")
    vae.requires_grad_(False).eval()
    audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(model_path, subfolder="audio_vae", torch_dtype=torch.bfloat16)
    audio_vae.requires_grad_(False).eval()

    shared = dict(
        model_name=model_path,
        tokenizer=None,
        processor=None,
        text_encoder=None,
        vae=vae,
        audio_vae=audio_vae,
    )
    pipelines["t2va"] = MiniMaxH3AnyFlow2T2VAPipeline(
        transformer=load_merged_transformer("transformer", "H3-T2VA-33B/AnyFlow2-H3-T2VA-33B-4step.pt"),
        scheduler=H3FlowMapDiscreteScheduler(shift=12.0, final_step_size_scale=0.5),
        audio_scheduler=H3FlowMapDiscreteScheduler(shift=3.0, final_step_size_scale=0.5),
        **shared,
    )
    pipelines["ref2va"] = MiniMaxH3AnyFlow2Ref2VAPipeline(
        transformer=load_merged_transformer("transformer_ref", "H3-Ref2VA-33B/AnyFlow2-H3-Ref2VA-33B-4step.pt"),
        scheduler=H3FlowMapDiscreteScheduler(shift=12.0, final_step_size_scale=0.6),
        audio_scheduler=H3FlowMapDiscreteScheduler(shift=3.0, final_step_size_scale=0.6),
        device="cuda",
        **shared,
    )

    @functools.cache
    def _conditioner():
        return Client(CONDITIONER_SPACE)

    def _pad_extreme_image(path: str) -> str:
        """Pad images with aspect ratio > 4:1 into MiniMax-H3's supported range before remote or local encoding."""
        with Image.open(path) as image:
            image = image.convert("RGB")
        width, height = image.size
        if max(width, height) <= 4 * min(width, height):
            return path
        pixels = np.asarray(image)
        edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
        color = tuple(int(c) for c in np.median(edge, axis=0))
        size = (max(width, int(np.ceil(height / 4))), max(height, int(np.ceil(width / 4))))
        canvas = Image.new("RGB", size, color)
        canvas.paste(image, ((size[0] - width) // 2, (size[1] - height) // 2))
        padded = str(pathlib.Path(tempfile.mkdtemp(prefix="af2_pad_")) / "padded.png")
        canvas.save(padded)
        return padded

    def _encode_remote(mode: str, prompt: str, image_paths: list[str], ref_video: str | None) -> str:
        if mode == "t2va":
            wire_path, _plan = _conditioner().predict(
                prompt=prompt,
                image_path=None,
                last_image_path=None,
                canvas=CANVAS_LABEL,
                num_frames=NUM_FRAMES,
                rewrite_prompt=False,
                api_name="/encode",
            )
            return str(wire_path)
        padded_images = [_pad_extreme_image(p) for p in image_paths]
        media = [handle_file(p) for p in padded_images]
        kinds = ["image"] * len(padded_images)
        if ref_video:
            media.append(handle_file(ref_video))
            kinds.append("video")
        wire_path, _plan = _conditioner().predict(
            prompt=prompt,
            media=media,
            kinds=",".join(kinds),
            canvas=CANVAS_LABEL,
            num_frames=NUM_FRAMES,
            rewrite_prompt=False,
            api_name="/encode_ref2va",
        )
        return str(wire_path)

    def image_reference(path):
        """As far/data/ref2va_dataset.py: pad extreme aspect ratios into H3's supported range."""
        with Image.open(path) as image:
            image = image.convert("RGB")
        width, height = image.size
        if max(width, height) > 4 * min(width, height):
            pixels = np.asarray(image)
            edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
            color = tuple(int(c) for c in np.median(edge, axis=0))
            size = (max(width, int(np.ceil(height / 4))), max(height, int(np.ceil(width / 4))))
            canvas = Image.new("RGB", size, color)
            canvas.paste(image, ((size[0] - width) // 2, (size[1] - height) // 2))
            image = canvas
        return MiniMaxH3ImageReference(image=image)

    def video_reference_no_audio(path):
        frames = []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or FPS)
            for frame in container.decode(stream):
                frames.append(frame.to_image().convert("RGB"))
        return MiniMaxH3VideoReference(frames=frames, fps=fps)

    def _make_faststart(raw_path: str, out_path: str) -> str:
        """Relocate the MP4 moov atom to byte 0 so browsers read duration & frame 0 immediately (no NaN:NaN)."""
        try:
            import imageio_ffmpeg

            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    raw_path,
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    out_path,
                ],
                check=True,
            )
            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                os.remove(raw_path)
                return out_path
        except Exception as err:
            print(f"[warn] faststart remux failed ({err}); serving raw MP4", flush=True)
        os.replace(raw_path, out_path)
        return out_path

    def _run_staged_gpu(mode: str, prompt_file: str, image_paths: list[str], ref_video: str | None, seed: int):
        pipe = pipelines[mode]
        pipe.pipeline._forced_device = torch.device("cuda")
        if not hasattr(type(pipe.pipeline), "_orig_exec_device"):
            type(pipe.pipeline)._orig_exec_device = type(pipe.pipeline)._execution_device
            type(pipe.pipeline)._execution_device = property(
                lambda self: getattr(self, "_forced_device", torch.device("cuda"))
            )

        # Ensure the other mode's transformer stays on CPU
        other_mode = "ref2va" if mode == "t2va" else "t2va"
        other_attr = "transformer" if other_mode == "t2va" else "transformer_ref"
        getattr(pipelines[other_mode].pipeline, other_attr).to("cpu")
        torch.cuda.empty_cache()

        cond = load_file(prompt_file)
        references = None
        if mode == "ref2va":
            references = [image_reference(p) for p in image_paths]
            if ref_video:
                references.append(video_reference_no_audio(ref_video))

        kwargs = dict(
            prompt="",
            height=HEIGHT,
            width=WIDTH,
            num_frames=NUM_FRAMES,
            num_inference_steps=NUM_STEPS,
            generator=torch.Generator("cpu").manual_seed(seed),
            output_type="pil",
        )
        if references is not None:
            kwargs["references"] = references

        state = pipe._build_state(**kwargs)
        state.set("prompt_embeds", cond["prompt_embeds"].to("cuda", dtype=torch.bfloat16))
        state.set("text_token_tags", cond["text_token_tags"].to("cpu", dtype=torch.int64))

        tr_attr = "transformer" if mode == "t2va" else "transformer_ref"
        tr = getattr(pipe.pipeline, tr_attr)
        pipe_vae = pipe.pipeline.vae
        pipe_audio_vae = pipe.pipeline.audio_vae

        tr_on_cuda = False
        vae_enc_on_cuda = False
        vae_dec_on_cuda = False
        t_gpu_enter = time.monotonic()
        load_gpu_s = 0.0
        sampling_s = 0.0
        step_times: list[float] = []
        t_decode_start = None

        def _walk_denoise(blk):
            nonlocal state, tr_on_cuda, load_gpu_s, sampling_s
            if hasattr(blk, "_run_step"):
                if not tr_on_cuda:
                    yield {
                        "phase": "load",
                        "frac": 0.18,
                        "sub": "33B CPU → GPU…",
                        "desc": "[ZeroGPU overhead · not sampling] Loading 33B transformer CPU → GPU (66 GB)…",
                    }
                    tr.to("cuda")
                    torch.cuda.synchronize()
                    tr_on_cuda = True
                load_gpu_s = time.monotonic() - t_gpu_enter
                block_state = blk.get_block_state(state)
                video_nodes = torch.cat([block_state.timesteps, block_state.timesteps.new_tensor([1.0])])
                audio_nodes = torch.cat(
                    [block_state.audio_timesteps, block_state.audio_timesteps.new_tensor([1.0])]
                )
                total = int(block_state.timesteps.shape[0])
                t_sample_start = time.monotonic()
                for step_i in range(total):
                    prev_note = f" (step {step_i}: {step_times[-1]:.1f}s)" if step_times else ""
                    yield {
                        "phase": "sample",
                        "frac": 0.25 + 0.15 * step_i,
                        "step": step_i + 1,
                        "total_steps": total,
                        "step_times": list(step_times),
                        "desc": f"★ 4-Step Flow-Map Sampling · Step {step_i + 1} / {total}{prev_note}",
                    }
                    t_st = time.monotonic()
                    pipe.pipeline, block_state = blk._run_step(
                        pipe.pipeline,
                        block_state,
                        step_i,
                        video_nodes[step_i],
                        video_nodes[step_i + 1],
                        audio_nodes[step_i],
                        audio_nodes[step_i + 1],
                    )
                    torch.cuda.synchronize()
                    step_times.append(time.monotonic() - t_st)
                sampling_s = time.monotonic() - t_sample_start
                blk.set_block_state(state, block_state)
                return
            if hasattr(blk, "select_block") and getattr(blk, "block_trigger_inputs", None) is not None:
                triggers = {name: state.get(name) for name in blk.block_trigger_inputs if name is not None}
                selected = blk.select_block(**triggers) or getattr(blk, "default_block_name", None)
                if selected is not None:
                    yield from _walk_denoise(blk.sub_blocks[selected])
                return
            if getattr(blk, "sub_blocks", None):
                for sub_blk in blk.sub_blocks.values():
                    yield from _walk_denoise(sub_blk)
                return
            pipe.pipeline, state = blk(pipe.pipeline, state)

        try:
            with torch.no_grad():
                for block_name, block in pipe.pipeline._blocks.sub_blocks.items():
                    if block_name == "text_encoder" or block_name.startswith("text_encoder."):
                        continue
                    is_vae_enc = block_name == "vae_encoder" or block_name.startswith("vae_encoder.")
                    is_denoise = block_name == "denoise" or block_name.startswith("denoise.")
                    is_decode = block_name == "decode" or block_name.startswith("decode.")
                    if is_vae_enc:
                        if references is not None and not vae_enc_on_cuda:
                            yield {
                                "phase": "load",
                                "frac": 0.14,
                                "sub": "Ref VAE encode…",
                                "desc": "[ZeroGPU overhead · not sampling] Encoding reference media (VAE)…",
                            }
                            pipe_vae.to("cuda")
                            vae_enc_on_cuda = True
                        pipe.pipeline, state = block(pipe.pipeline, state)
                    elif is_denoise:
                        if vae_enc_on_cuda:
                            pipe_vae.to("cpu")
                            vae_enc_on_cuda = False
                            torch.cuda.empty_cache()
                        yield from _walk_denoise(block)
                    elif is_decode:
                        if vae_enc_on_cuda:
                            pipe_vae.to("cpu")
                            vae_enc_on_cuda = False
                        if not vae_dec_on_cuda:
                            t_decode_start = time.monotonic()
                            done_note = f"4-step sampling done in {sampling_s:.1f}s · " if sampling_s > 0 else ""
                            yield {
                                "phase": "decode",
                                "frac": 0.86,
                                "sampling_s": sampling_s,
                                "step_times": list(step_times),
                                "sub": "Video & audio VAE…",
                                "desc": f"[Post-process · not sampling] {done_note}Decoding video & audio (VAE)…",
                            }
                            if tr_on_cuda:
                                tr.to("cpu")
                                tr_on_cuda = False
                                torch.cuda.empty_cache()
                            pipe_vae.to("cuda")
                            pipe_audio_vae.to("cuda")
                            vae_dec_on_cuda = True
                        pipe.pipeline, state = block(pipe.pipeline, state)
                    else:
                        pipe.pipeline, state = block(pipe.pipeline, state)
        finally:
            if tr_on_cuda:
                tr.to("cpu")
            pipe_vae.to("cpu")
            pipe_audio_vae.to("cpu")
            torch.cuda.empty_cache()

        if t_decode_start is None:
            t_decode_start = time.monotonic()
        yield {
            "phase": "decode",
            "frac": 0.95,
            "sampling_s": sampling_s,
            "step_times": list(step_times),
            "sub": "Faststart MP4…",
            "desc": "[Post-process · not sampling] Packaging faststart MP4…",
        }
        out_dir = pathlib.Path(tempfile.mkdtemp(prefix="af2_"))
        raw_out = str(out_dir / f"raw_{mode}_{seed}_{int(time.time())}.mp4")
        out = str(out_dir / f"anyflow2_{mode}_{seed}_{int(time.time())}.mp4")
        encode_video(
            state.get("videos")[0],
            fps=FPS,
            output_path=raw_out,
            audio=state.get("audio")[0],
            audio_sample_rate=state.get("sampling_rate"),
        )
        if not os.path.exists(raw_out) or os.path.getsize(raw_out) == 0:
            raise RuntimeError(f"encode_video produced an empty file: {raw_out}")
        out = _make_faststart(raw_out, out)
        decode_s = time.monotonic() - t_decode_start
        yield {
            "phase": "done",
            "frac": 1.0,
            "out": out,
            "gpu_load_s": load_gpu_s,
            "sampling_s": sampling_s,
            "step_times": list(step_times),
            "decode_s": decode_s,
        }

    _gpu_t2va = spaces.GPU(duration=GPU_DURATION_T2VA, size=GPU_SIZE)(_run_staged_gpu)
    _gpu_ref2va = spaces.GPU(duration=GPU_DURATION_REF2VA, size=GPU_SIZE)(_run_staged_gpu)


def build_t2va_prompt(scene: str, soundscape: str, music: str) -> str:
    """The structured caption format the H3 T2VA model was trained on."""
    scene = scene.strip()
    if scene and not scene.startswith("[Shot"):
        scene = "[Shot 1] " + scene
    return (
        f"integrated_multimodal_description:\n{scene}\n\n"
        f"overall_soundscape:\n{soundscape.strip() or 'N/A'}\n\n"
        f"non_diegetic_music:\n{music.strip() or 'N/A'}"
    )


def pipeline_status_html(
    active: str,
    *,
    prompt_s: float | None = None,
    load_s: float | None = None,
    sampling_s: float | None = None,
    decode_s: float | None = None,
    total_s: float | None = None,
    phase_elapsed: float = 0.0,
    load_sub: str = "33B CPU → GPU",
    decode_sub: str = "VAE + faststart",
    step: int = 0,
    total_steps: int = NUM_STEPS,
    step_times: list[float] | None = None,
    seed: int | None = None,
) -> str:
    """Render the 4-stage pipeline card that separates non-sampling overhead from the 4 flow-map steps."""
    step_times = step_times or []
    order = {"prompt": 0, "load": 1, "sample": 2, "decode": 3, "done": 4}
    cur_idx = order.get(active, 0)

    def _state_cls(idx: int) -> str:
        if cur_idx > idx:
            return "is-done"
        if cur_idx == idx:
            return "is-active"
        return "is-wait"

    def _time_html(idx: int, val: float | None) -> str:
        if cur_idx > idx and val is not None:
            return f"✓ {val:.1f}s"
        if cur_idx == idx:
            return (
                f'<span class="af-pulse-dot"></span>'
                f'<span class="af-live-t" data-phase="{active}" data-elapsed="{phase_elapsed:.2f}">{phase_elapsed:.1f}s</span>'
            )
        return "Waiting"

    # Build the 4 discrete step pips for Stage 3
    pips = []
    for k in range(1, total_steps + 1):
        if cur_idx > 2 or (cur_idx == 2 and k < step):
            pips.append('<span class="af-pip is-done"></span>')
        elif cur_idx == 2 and k == step:
            pips.append('<span class="af-pip is-active"></span>')
        else:
            pips.append('<span class="af-pip"></span>')
    pips_html = f'<div class="af-pips" aria-hidden="true">{"".join(pips)}</div>'

    if cur_idx > 2 and sampling_s is not None:
        per = sampling_s / max(1, len(step_times) or total_steps)
        sample_time = f"✓ {sampling_s:.1f}s ({per:.1f}s/st)"
    elif cur_idx == 2:
        sample_time = (
            f'<span class="af-pulse-dot"></span>Step {step}/{total_steps} · '
            f'<span class="af-live-t" data-phase="{active}" data-elapsed="{phase_elapsed:.2f}">{phase_elapsed:.1f}s</span>'
        )
    else:
        sample_time = "Waiting (4 NFEs)"

    # Top banner: unmistakable badge separating infra/setup/post from actual 4-step sampling
    pipe_cls = "af-pipe"
    if active == "prompt":
        badge = '<span class="af-phase-badge is-infra">Setup · Not Sampling</span>'
        msg = "Remote Qwen3-VL prompt encoding…"
        meta = f'phase <span class="af-live-t" data-phase="{active}" data-elapsed="{phase_elapsed:.2f}">{phase_elapsed:.1f}s</span>'
    elif active == "load":
        badge = '<span class="af-phase-badge is-infra">ZeroGPU Overhead · Not Sampling</span>'
        msg = html.escape(load_sub)
        meta = f'phase <span class="af-live-t" data-phase="{active}" data-elapsed="{phase_elapsed:.2f}">{phase_elapsed:.1f}s</span>'
    elif active == "sample":
        pipe_cls = "af-pipe is-sample"
        badge = '<span class="af-phase-badge is-sample">★ 4-Step Sampling</span>'
        last_st = f" · prev {step_times[-1]:.1f}s" if step_times else ""
        msg = f"Step {step} / {total_steps}{last_st}"
        meta = f'sampling <span class="af-live-t" data-phase="{active}" data-elapsed="{phase_elapsed:.2f}">{phase_elapsed:.1f}s</span>'
    elif active == "decode":
        badge = '<span class="af-phase-badge is-infra">Post-Process · Not Sampling</span>'
        done_note = f"4-step done in {sampling_s:.1f}s · " if sampling_s is not None else ""
        msg = f"{done_note}{html.escape(decode_sub)}"
        meta = f'phase <span class="af-live-t" data-phase="{active}" data-elapsed="{phase_elapsed:.2f}">{phase_elapsed:.1f}s</span>'
    else:
        pipe_cls = "af-pipe is-done"
        badge = '<span class="af-phase-badge is-done">✓ Done</span>'
        if sampling_s is not None and sampling_s > 0:
            per = sampling_s / max(1, len(step_times) or total_steps)
            msg = f"4-step sampling: {sampling_s:.1f} s ({per:.1f} s/step)"
        else:
            msg = f"Generated in {(total_s or 0.0):.1f} s"
        tot_part = f"total {total_s:.1f}s · " if total_s is not None else ""
        seed_part = f"seed {seed}" if seed is not None else f"{NUM_STEPS} NFEs"
        meta = html.escape(f"{tot_part}{seed_part}")

    return (
        f'<div class="{pipe_cls}">'
        f'  <div class="af-pipe-head">{badge}<span class="af-pipe-msg">{msg}</span><span class="af-pipe-meta">{meta}</span></div>'
        f'  <div class="af-stages">'
        f'    <div class="af-stg {_state_cls(0)}">'
        f'      <div class="af-stg-top"><span class="af-stg-name">1 · Prompt</span></div>'
        f'      <div class="af-stg-sub">Qwen3-VL API</div>'
        f'      <div class="af-stg-time">{_time_html(0, prompt_s)}</div>'
        f'    </div>'
        f'    <div class="af-stg {_state_cls(1)}">'
        f'      <div class="af-stg-top"><span class="af-stg-name">2 · GPU Load</span></div>'
        f'      <div class="af-stg-sub">{html.escape(load_sub)}</div>'
        f'      <div class="af-stg-time">{_time_html(1, load_s)}</div>'
        f'    </div>'
        f'    <div class="af-stg is-sampling {_state_cls(2)}">'
        f'      <div class="af-stg-top"><span class="af-stg-name">★ 3 · 4-Step</span><span class="af-stg-tag">{total_steps} NFEs</span></div>'
        f'      {pips_html}'
        f'      <div class="af-stg-time">{sample_time}</div>'
        f'    </div>'
        f'    <div class="af-stg {_state_cls(3)}">'
        f'      <div class="af-stg-top"><span class="af-stg-name">4 · Decode</span></div>'
        f'      <div class="af-stg-sub">{html.escape(decode_sub)}</div>'
        f'      <div class="af-stg-time">{_time_html(3, decode_s)}</div>'
        f'    </div>'
        f'  </div>'
        f'</div>'
    )


def _mock_stream(mode: str, seed: int, progress):
    t_total = time.monotonic()
    t0 = time.monotonic()
    yield gr.skip(), gr.skip(), pipeline_status_html("prompt", phase_elapsed=0.0)
    progress(0.05, desc="[Setup · not sampling] Encoding prompt (remote Qwen3-VL)…")
    time.sleep(0.7)
    prompt_s = time.monotonic() - t0

    t1 = time.monotonic()
    yield gr.skip(), gr.skip(), pipeline_status_html(
        "load", prompt_s=prompt_s, load_sub="Acquiring H200…", phase_elapsed=0.0
    )
    progress(0.14, desc="[ZeroGPU overhead · not sampling] Acquiring H200 worker…")
    time.sleep(0.5)
    yield gr.skip(), gr.skip(), pipeline_status_html(
        "load", prompt_s=prompt_s, load_sub="33B CPU → GPU", phase_elapsed=time.monotonic() - t1
    )
    progress(0.19, desc="[ZeroGPU overhead · not sampling] Loading 33B transformer CPU → GPU (66 GB)…")
    time.sleep(0.7)
    load_s = time.monotonic() - t1

    t2 = time.monotonic()
    step_times = []
    for step_i in range(1, NUM_STEPS + 1):
        prev_note = f" (step {step_i - 1}: {step_times[-1]:.1f}s)" if step_times else ""
        yield gr.skip(), gr.skip(), pipeline_status_html(
            "sample",
            prompt_s=prompt_s,
            load_s=load_s,
            load_sub="33B CPU → GPU",
            step=step_i,
            step_times=list(step_times),
            phase_elapsed=time.monotonic() - t2,
        )
        progress(0.25 + 0.15 * (step_i - 1), desc=f"★ 4-Step Flow-Map Sampling · Step {step_i} / {NUM_STEPS}{prev_note}")
        t_st = time.monotonic()
        time.sleep(0.5)
        step_times.append(time.monotonic() - t_st)
    sampling_s = time.monotonic() - t2

    t3 = time.monotonic()
    yield gr.skip(), gr.skip(), pipeline_status_html(
        "decode",
        prompt_s=prompt_s,
        load_s=load_s,
        sampling_s=sampling_s,
        step_times=step_times,
        decode_sub="VAE + MP4",
        phase_elapsed=0.0,
    )
    progress(0.86, desc=f"[Post-process · not sampling] 4-step sampling done in {sampling_s:.1f}s · Decoding VAE…")
    time.sleep(0.6)
    decode_s = time.monotonic() - t3
    total_s = time.monotonic() - t_total
    out = str(ROOT / "examples" / "outputs" / ("t2va_00.mp4" if mode == "t2va" else "ref2va_06.mp4"))
    yield out, seed, pipeline_status_html(
        "done",
        prompt_s=prompt_s,
        load_s=load_s,
        sampling_s=sampling_s,
        decode_s=decode_s,
        total_s=total_s,
        step_times=step_times,
        seed=seed,
    )


def _render_stream(mode: str, prompt: str, image_paths: list[str], ref_video: str | None, seed: int, progress):
    if MOCK:
        yield from _mock_stream(mode, seed, progress)
        return

    t_total = time.monotonic()
    t_prompt = time.monotonic()
    yield gr.skip(), gr.skip(), pipeline_status_html("prompt", phase_elapsed=0.0)
    progress(0.05, desc="[Setup · not sampling] Encoding prompt (remote Qwen3-VL)…")
    try:
        prompt_file = _encode_remote(mode, prompt, image_paths, ref_video)
    except Exception as error:
        raise gr.Error(f"Remote conditioner ({CONDITIONER_SPACE}) failed: {type(error).__name__}: {error}")
    prompt_s = time.monotonic() - t_prompt

    t_load = time.monotonic()
    load_s: float | None = None
    t_sample: float | None = None
    sampling_s: float | None = None
    t_decode: float | None = None
    step_times: list[float] = []
    load_sub = "Acquiring H200…"

    yield gr.skip(), gr.skip(), pipeline_status_html(
        "load", prompt_s=prompt_s, load_sub=load_sub, phase_elapsed=0.0
    )
    progress(0.11, desc="[ZeroGPU overhead · not sampling] Acquiring H200 worker…")

    gpu_fn = _gpu_t2va if mode == "t2va" else _gpu_ref2va
    out = None
    final_decode_s = 0.0
    for ev in gpu_fn(mode, prompt_file, image_paths, ref_video, seed):
        phase = ev["phase"]
        if phase == "load":
            load_sub = ev.get("sub", load_sub)
            yield gr.skip(), gr.skip(), pipeline_status_html(
                "load",
                prompt_s=prompt_s,
                load_sub=load_sub,
                phase_elapsed=time.monotonic() - t_load,
            )
            progress(ev["frac"], desc=ev["desc"])
        elif phase == "sample":
            if load_s is None:
                load_s = time.monotonic() - t_load
            if t_sample is None:
                t_sample = time.monotonic()
            step_times = ev.get("step_times", step_times)
            yield gr.skip(), gr.skip(), pipeline_status_html(
                "sample",
                prompt_s=prompt_s,
                load_s=load_s,
                load_sub="33B CPU → GPU",
                step=ev.get("step", 1),
                total_steps=ev.get("total_steps", NUM_STEPS),
                step_times=step_times,
                phase_elapsed=time.monotonic() - t_sample,
            )
            progress(ev["frac"], desc=ev["desc"])
        elif phase == "decode":
            if load_s is None:
                load_s = time.monotonic() - t_load
            if sampling_s is None:
                sampling_s = ev.get("sampling_s") or (time.monotonic() - t_sample if t_sample is not None else 0.0)
            if t_decode is None:
                t_decode = time.monotonic()
            step_times = ev.get("step_times", step_times)
            yield gr.skip(), gr.skip(), pipeline_status_html(
                "decode",
                prompt_s=prompt_s,
                load_s=load_s,
                sampling_s=sampling_s,
                step_times=step_times,
                decode_sub=ev.get("sub", "VAE + MP4"),
                phase_elapsed=time.monotonic() - t_decode,
            )
            progress(ev["frac"], desc=ev["desc"])
        elif phase == "done":
            out = ev.get("out")
            if load_s is None:
                load_s = ev.get("gpu_load_s", 0.0)
            sampling_s = ev.get("sampling_s", sampling_s or 0.0)
            step_times = ev.get("step_times", step_times)
            final_decode_s = ev.get("decode_s", time.monotonic() - t_decode if t_decode is not None else 0.0)

    if not out:
        raise gr.Error("GPU worker exited without returning a video.")

    total_s = time.monotonic() - t_total
    yield out, seed, pipeline_status_html(
        "done",
        prompt_s=prompt_s,
        load_s=load_s,
        sampling_s=sampling_s,
        decode_s=final_decode_s,
        total_s=total_s,
        step_times=step_times,
        seed=seed,
    )


def _seed(seed, randomize) -> int:
    return random.randint(0, MAX_SEED) if randomize else int(seed or 0)


def generate_t2va(scene, soundscape, music, seed, randomize, progress=gr.Progress()):
    if not scene or not scene.strip():
        raise gr.Error("Describe the scene first, or pick an example below.")
    seed = _seed(seed, randomize)
    yield from _render_stream("t2va", build_t2va_prompt(scene, soundscape, music), [], None, seed, progress)


def _gallery_paths(gallery) -> list[str]:
    paths = []
    for item in gallery or []:
        item = item[0] if isinstance(item, (list, tuple)) else item
        paths.append(item if isinstance(item, str) else getattr(item, "path", None) or item.get("path"))
    return [p for p in paths if p]


def generate_ref2va(caption, gallery, ref_video, seed, randomize, progress=gr.Progress()):
    images = _gallery_paths(gallery)
    if not caption or not caption.strip():
        raise gr.Error("Write a caption first, or pick an example below.")
    if not images and not ref_video:
        raise gr.Error("Add at least one reference image or a reference video.")
    if len(images) > MAX_REF_IMAGES:
        raise gr.Error(f"Use at most {MAX_REF_IMAGES} reference images.")
    seed = _seed(seed, randomize)
    yield from _render_stream("ref2va", caption.strip(), images, ref_video, seed, progress)

# ----------------------------------------------------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------------------------------------------------

def file_url(path: str) -> str:
    # The query carries the file's own fingerprint: replacing an asset changes its URL, so a browser that
    # cached the previous one cannot keep showing it.
    target = (ROOT / path).resolve()
    try:
        digest = hashlib.md5(target.read_bytes()).hexdigest()[:10]
    except OSError:
        digest = "0"
    return "/gradio_api/file=" + html.escape(str(target)) + "?v=" + digest


ICONS = {
    "paper": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 2h9l5 5v15H6z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M14 2v6h6M9 13h8M9 17h6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
    "page": '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M3 12h18M12 3c2.8 3 2.8 15 0 18M12 3c-2.8 3-2.8 15 0 18" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>',
    "code": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2a10 10 0 0 0-3.2 19.5c.5.1.7-.2.7-.5v-1.7c-2.8.6-3.4-1.3-3.4-1.3-.5-1.2-1.1-1.5-1.1-1.5-.9-.6.1-.6.1-.6 1 .1 1.5 1 1.5 1 .9 1.5 2.4 1.1 3 .8.1-.6.3-1.1.6-1.3-2.2-.3-4.6-1.1-4.6-5a3.9 3.9 0 0 1 1-2.7 3.6 3.6 0 0 1 .1-2.7s.8-.3 2.8 1a9.6 9.6 0 0 1 5 0c2-1.3 2.8-1 2.8-1a3.6 3.6 0 0 1 .1 2.7 3.9 3.9 0 0 1 1 2.7c0 3.9-2.4 4.7-4.6 5 .4.3.7.9.7 1.8V21c0 .3.2.6.7.5A10 10 0 0 0 12 2z" fill="currentColor"/></svg>',
    "models": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5M12 12v10" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/></svg>',
    "sound": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9v6h4l5 4V5L8 9zM16 8.5a5 5 0 0 1 0 7M18.5 6a8.5 8.5 0 0 1 0 12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    "play": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z" fill="currentColor"/></svg>',
}


def link_pill(kind: str, label: str, url: str) -> str:
    icon = f'<img class="af-pill-img" src="{file_url("assets/brand/huggingface.svg")}" alt="">' if kind == "models" else ICONS[kind]
    return f'<a class="af-pill" href="{url}" target="_blank" rel="noopener">{icon}<span>{label}</span></a>'


HEADER = f"""
<header class="af-hero">
  <div class="af-eyebrow"><span class="af-nv">NVIDIA Research</span><span class="af-dot"></span><span>Interactive demo</span></div>
  <h1 class="af-title">AnyFlow <span class="af-grad">2.0</span></h1>
  <p class="af-subtitle">Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression</p>
  <p class="af-lede">Text or references to video <em>with sound</em> in <strong>4 steps</strong>, distilled from MiniMax-H3&nbsp;33B.</p>
  <nav class="af-links">
    {link_pill("paper", "Paper", PAPER_URL)}
    {link_pill("page", "Project Page", PAGE_URL)}
    {link_pill("code", "Code", CODE_URL)}
    {link_pill("models", "Models", MODELS_URL)}
  </nav>
  <div class="af-specs">
    <span><b>{WIDTH}&times;{HEIGHT}</b></span>
    <span><b>{NUM_FRAMES}</b> frames · {FPS} fps</span>
    <span><b>{NUM_FRAMES / FPS:.1f}&nbsp;s</b> video &amp; audio</span>
    <span class="af-spec-accent"><b>{NUM_STEPS}</b> NFEs</span>
  </div>
</header>
"""


def status_html(main: str, sub: str = "", done: bool = False) -> str:
    cls = "af-status is-done" if done else "af-status"
    sub_html = f'<span class="af-status-sub">{html.escape(sub)}</span>' if sub else ""
    return f'<div class="{cls}"><span class="af-status-dot"></span><span>{html.escape(main)}</span>{sub_html}</div>'


IDLE_STATUS = status_html("Ready", f"{NUM_STEPS} steps · one clip with sound per run")


def media_thumb(ref: dict) -> str:
    path = ref["path"]
    if path.endswith(".mp4"):
        poster = path[:-4] + ".webp"
        return f'<span class="af-thumb is-video"><img src="{file_url(poster)}" alt="" loading="lazy">{ICONS["play"]}<i>{html.escape(ref["label"])}</i></span>'
    return f'<span class="af-thumb"><img src="{file_url(path)}" alt="" loading="lazy"><i>{html.escape(ref["label"])}</i></span>'


def card_shell(mode: str, i: int, ex: dict, body: str) -> str:
    return (
        f'<button type="button" class="af-card" data-mode="{mode}" data-idx="{i}" aria-label="Use example: {html.escape(ex["title"])}">'
        f'<span class="af-card-top"><span class="af-tag">{html.escape(ex["tag"])}</span><span class="af-num">{i + 1:02d}</span></span>'
        f'{body}<span class="af-card-use">Load example &rarr;</span></button>'
    )


def t2va_cards() -> str:
    cards = []
    for i, ex in enumerate(T2VA_EXAMPLES):
        scene = ex["scene"].replace("[Shot 1]", "").replace("[Shot 2]", "").strip()
        sound = ex["music"] if ex["music"].strip() != "N/A" else ex["soundscape"]
        poster = ex.get("output", "")[:-4] + ".webp" if ex.get("output") else ""
        thumb = (
            f'<span class="af-refs n1"><span class="af-thumb is-video is-output"><img src="{file_url(poster)}" alt="" loading="lazy">{ICONS["play"]}<i>4 NFEs</i></span></span>'
            if poster and (ROOT / poster).exists() else ""
        )
        body = (
            f'{thumb}<span class="af-card-title">{html.escape(ex["title"])}</span>'
            f'<span class="af-card-text">{html.escape(scene)}</span>'
            f'<span class="af-card-sound">{ICONS["sound"]}{html.escape(sound)}</span>'
        )
        cards.append(card_shell("t2va", i, ex, body))
    return f'<div class="af-grid">{"".join(cards)}</div>'


def ref2va_cards() -> str:
    cards = []
    for i, ex in enumerate(REF2VA_EXAMPLES):
        thumbs = "".join(media_thumb(r) for r in ex["references"])
        blurb = ex["blurb"] or ex["caption"].split("summary:")[-1].split("\n")[1].replace("[reference generation]", "").strip()
        body = (
            f'<span class="af-refs n{len(ex["references"])}">{thumbs}</span>'
            f'<span class="af-card-title">{html.escape(ex["title"])}</span>'
            f'<span class="af-card-text">{html.escape(blurb)}</span>'
        )
        cards.append(card_shell("ref2va", i, ex, body))
    return f'<div class="af-grid">{"".join(cards)}</div>'


def section_title(text: str, sub: str = "") -> str:
    sub_html = f'<p class="af-section-sub">{sub}</p>' if sub else ""
    return f'<div class="af-section"><h2 class="af-section-title"><span>{text}</span></h2>{sub_html}</div>'


BIBTEX = """@misc{gu2026anyflow2,
  title  = {AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression},
  author = {Gu, Yuchao and Fang, Guian and Song, Yiren and Wu, Junyi and Chen, Lan and Xin, Jingyu and
            Jiang, Yuxin and Zhan, Guanqi and Lu, Liming and Chen, Junyu and Ge, Wenhang and Mao, Qi and
            Ye, Yixuan and Lu, Dongyue and Huang, Junchao and Shou, Mike Zheng and Han, Song and Cai, Han},
  year   = {2026},
  eprint = {2612.05524},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2612.05524}
}"""

FOOTER = f"""
<section class="af-cite">
  <div class="af-cite-head">
    <span class="af-cite-title">Citation</span>
    <button type="button" class="af-cite-copy" id="af-copy-bib">Copy BibTeX</button>
  </div>
  <pre id="af-bib">{html.escape(BIBTEX)}</pre>
</section>
<footer class="af-footer">AnyFlow 2.0 &middot; NVIDIA Research &middot; <a href="{PAGE_URL}" target="_blank" rel="noopener">nvlabs.github.io/AnyFlow/2.0</a></footer>
"""

HEAD = """
<link rel="icon" type="image/x-icon" href="/favicon.ico?v=300a10646e">
<link rel="shortcut icon" href="/favicon.ico?v=300a10646e">
<script>
(() => {
  // The page is designed for the light palette: keep Gradio from switching to its dark theme.
  const forceLight = () => {
    document.querySelectorAll('.dark').forEach((el) => el.classList.remove('dark'));
    document.documentElement.style.colorScheme = 'light';
  };
  forceLight();
  new MutationObserver(forceLight).observe(document.documentElement, { subtree: true, attributes: true, attributeFilter: ['class'] });
  document.addEventListener('DOMContentLoaded', forceLight);
  window.addEventListener('load', forceLight);
})();
(() => {
  const pick = (card) => {
    const box = document.querySelector(`#af-pick-${card.dataset.mode} textarea, #af-pick-${card.dataset.mode} input`);
    if (!box) return;
    const proto = box.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, 'value').set.call(box, card.dataset.idx + ':' + Date.now());
    box.dispatchEvent(new Event('input', { bubbles: true }));
    document.querySelectorAll(`.af-card[data-mode="${card.dataset.mode}"].is-active`).forEach((c) => c.classList.remove('is-active'));
    card.classList.add('is-active');
    const studio = document.getElementById(`af-studio-${card.dataset.mode}`);
    if (studio) studio.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };
  setInterval(() => {
    const now = performance.now();
    document.querySelectorAll('.af-live-t[data-elapsed]').forEach((el) => {
      const ph = el.dataset.phase || '';
      if (el._t0 === undefined || el._phase !== ph) {
        el._phase = ph;
        el._t0 = now - parseFloat(el.dataset.elapsed || '0') * 1000;
      }
      el.textContent = Math.max(0, (now - el._t0) / 1000).toFixed(1) + 's';
    });
  }, 200);
  document.addEventListener('click', (event) => {
    const card = event.target.closest('.af-card');
    if (card) pick(card);
    if (event.target.closest('.af-run')) {
      const studio = event.target.closest('.af-studio');
      const ta = studio && studio.querySelector('textarea');
      if (ta && !ta.value.trim()) return;
      document.querySelectorAll('.af-video video').forEach((v) => { try { v.pause(); } catch {} });
      const st = studio && studio.querySelector('.af-status, .af-pipe');
      if (st) {
        st.outerHTML = '<div class="af-pipe"><div class="af-pipe-head"><span class="af-phase-badge is-infra">Setup · Not Sampling</span><span class="af-pipe-msg">Submitting request…</span><span class="af-pipe-meta">phase <span class="af-live-t" data-phase="prompt" data-elapsed="0">0.0s</span></span></div></div>';
      }
    }
    const copyBtn = event.target.closest('#af-copy-bib');
    if (copyBtn) {
      const bib = document.getElementById('af-bib');
      if (bib && navigator.clipboard) {
        navigator.clipboard.writeText(bib.textContent).then(() => {
          copyBtn.textContent = 'Copied!';
          setTimeout(() => { copyBtn.textContent = 'Copy BibTeX'; }, 1600);
        }).catch(() => {});
      }
    }
  });
})();
</script>
"""

FONT_FACES = "".join(
    f"@font-face{{font-family:Outfit;font-style:normal;font-weight:{w};font-display:swap;src:url('{file_url(f'assets/fonts/outfit-{w}.ttf')}') format('truetype')}}\n"
    for w in (400, 500, 600, 700, 800)
) + f"@font-face{{font-family:'Roboto Mono';font-style:normal;font-weight:400;font-display:swap;src:url('{file_url('assets/fonts/roboto-mono-400.ttf')}') format('truetype')}}\n"
CSS = FONT_FACES + (ROOT / "style.css").read_text()

theme = gr.themes.Base(
    font=[gr.themes.Font("Outfit"), gr.themes.Font("ui-sans-serif"), gr.themes.Font("system-ui"), gr.themes.Font("sans-serif")],
    font_mono=[gr.themes.Font("Roboto Mono"), gr.themes.Font("ui-monospace"), gr.themes.Font("monospace")],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill="#ffffff",
    body_text_color="#1f2a33",
    block_background_fill="#ffffff",
    block_border_width="0px",
    block_shadow="none",
    block_label_text_color="#5d6d7e",
    input_background_fill="#f7f9fb",
    input_border_color="#dfe5eb",
    input_border_color_focus="#76b900",
    button_primary_background_fill="#76b900",
    button_primary_background_fill_hover="#6aa700",
    button_primary_text_color="#0c1400",
    checkbox_background_color_selected="#76b900",
    checkbox_border_color_selected="#76b900",
    color_accent="#76b900",
    loader_color="#76b900",
    slider_color="#76b900",
)


def example_output(ex: dict):
    """The example's pre-generated result (rendered on our cluster with the same settings), if bundled."""
    out = ex.get("output")
    return str(ROOT / out) if out and (ROOT / out).exists() else None


def load_t2va(token: str):
    if not token:
        return (gr.skip(),) * 6
    ex = T2VA_EXAMPLES[int(token.split(":")[0])]
    out = example_output(ex)
    note = status_html(f"Example: {ex['title']}", "pre-generated · seed 1 · press Generate to run it live", done=bool(out)) if out else status_html(f"Loaded example: {ex['title']}", "press Generate")
    return ex["scene"], ex["soundscape"], ex["music"], DEFAULT_SEED, out if out else gr.skip(), note


def load_ref2va(token: str):
    if not token:
        return (gr.skip(),) * 6
    ex = REF2VA_EXAMPLES[int(token.split(":")[0])]
    images = [str(ROOT / r["path"]) for r in ex["references"] if r["label"].startswith("<Picture")]
    videos = [str(ROOT / r["path"]) for r in ex["references"] if r["label"].startswith("<Video")]
    out = example_output(ex)
    note = status_html(f"Example: {ex['title']}", "pre-generated · seed 1 · press Generate to run it live", done=bool(out)) if out else status_html(f"Loaded example: {ex['title']}", "press Generate")
    return ex["caption"], images, videos[0] if videos else None, DEFAULT_SEED, note, out if out else gr.skip()


def seed_row(prefix: str):
    with gr.Row(elem_classes=["af-seed-row"]):
        seed = gr.Number(value=DEFAULT_SEED, label="Seed", precision=0, minimum=0, maximum=MAX_SEED, elem_id=f"af-seed-{prefix}")
        randomize = gr.Checkbox(value=False, label="Random seed", elem_classes=["af-random"])
    return seed, randomize


def output_panel(prefix: str):
    with gr.Column(scale=6, elem_classes=["af-panel", "af-output-panel"]):
        gr.HTML('<div class="af-panel-head"><span class="af-step">2</span>Watch &amp; listen</div>')
        video = gr.Video(show_label=False, autoplay=False, loop=False, interactive=False, elem_classes=["af-video"], height=430)
        status = gr.HTML(IDLE_STATUS)
    return video, status


with gr.Blocks(title="AnyFlow 2.0") as demo:
    gr.HTML(HEADER)
    with gr.Tabs(elem_id="af-modes"):
        with gr.Tab("Text → Video + Audio", id="t2va"):
            with gr.Row(elem_id="af-studio-t2va", elem_classes=["af-studio"], equal_height=False):
                with gr.Column(scale=5, elem_classes=["af-panel", "af-input-panel"]):
                    gr.HTML('<div class="af-panel-head"><span class="af-step">1</span>Describe the clip</div>')
                    scene = gr.Textbox(
                        label="Scene & action", lines=6, max_lines=12,
                        placeholder="What we see: subject, setting, camera and motion. E.g. A red fox trots across fresh snow at dawn; a low tracking camera follows...",
                    )
                    soundscape = gr.Textbox(label="Soundscape", lines=2, max_lines=6, placeholder="What we hear in the scene: footsteps, wind, voices, ambience...")
                    music = gr.Textbox(label="Music", lines=1, max_lines=4, placeholder="Background score, or leave empty for none")
                    seed_t, rand_t = seed_row("t2va")
                    run_t = gr.Button("Generate  ·  4 steps", variant="primary", elem_classes=["af-run"])
                video_t, status_t = output_panel("t2va")
            gr.HTML(section_title("Examples", "Pick a card to load its prompt and our pre-generated result, then press Generate to run it live or edit it first."))
            gr.HTML(t2va_cards())
            pick_t = gr.Textbox(elem_id="af-pick-t2va", elem_classes=["af-hidden"], show_label=False, container=False)

        with gr.Tab("Reference → Video + Audio", id="ref2va"):
            with gr.Row(elem_id="af-studio-ref2va", elem_classes=["af-studio"], equal_height=False):
                with gr.Column(scale=5, elem_classes=["af-panel", "af-input-panel"]):
                    gr.HTML('<div class="af-panel-head"><span class="af-step">1</span>Add references &amp; caption</div>')
                    with gr.Row(elem_classes=["af-ref-row"]):
                        ref_images = gr.Gallery(
                            label=f"Images · <Picture 1–{MAX_REF_IMAGES}>", type="filepath", interactive=True,
                            columns=4, rows=1, height=150, object_fit="cover", elem_classes=["af-ref-images"],
                        )
                        ref_video = gr.Video(label="Video · <Video 1>", sources=["upload"], height=150, elem_classes=["af-ref-video"])
                    caption = gr.Textbox(
                        label="Caption", lines=9, max_lines=18, elem_classes=["af-caption"],
                        placeholder="Name each reference by its tag, e.g. <Subject 1> is the knight in <Picture 1>; <Video 1> gives the camera motion. Then describe the target video, its soundscape and music.",
                    )
                    seed_r, rand_r = seed_row("ref2va")
                    run_r = gr.Button("Generate  ·  4 steps", variant="primary", elem_classes=["af-run"])
                video_r, status_r = output_panel("ref2va")
            gr.HTML(section_title("Examples", "Storyboard, style transfer, and subject-conditioned examples from the AnyFlow 2.0 evaluation set."))
            gr.HTML(ref2va_cards())
            pick_r = gr.Textbox(elem_id="af-pick-ref2va", elem_classes=["af-hidden"], show_label=False, container=False)

    gr.HTML(FOOTER)

    pick_t.change(load_t2va, inputs=pick_t, outputs=[scene, soundscape, music, seed_t, video_t, status_t], queue=False, show_progress="hidden")
    pick_r.change(load_ref2va, inputs=pick_r, outputs=[caption, ref_images, ref_video, seed_r, status_r, video_r], queue=False, show_progress="hidden")
    run_t.click(generate_t2va, inputs=[scene, soundscape, music, seed_t, rand_t], outputs=[video_t, seed_t, status_t], concurrency_limit=1, concurrency_id="gpu", api_name="t2va", show_progress_on=[video_t])
    run_r.click(generate_ref2va, inputs=[caption, ref_images, ref_video, seed_r, rand_r], outputs=[video_r, seed_r, status_r], concurrency_limit=1, concurrency_id="gpu", api_name="ref2va", show_progress_on=[video_r])

demo.queue(max_size=20)

if __name__ == "__main__":
    demo.launch(
        theme=theme,
        css=CSS,
        head=HEAD,
        server_name=os.environ.get("HOST", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", "7860")),
        footer_links=[],
        favicon_path=str(ROOT / "assets" / "brand" / "favicon.ico"),
        allowed_paths=[str(ROOT / "examples"), str(ROOT / "assets")],
    )
