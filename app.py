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
        media = [handle_file(p) for p in image_paths]
        kinds = ["image"] * len(image_paths)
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

    def _run_staged_gpu(mode: str, prompt_file: str, image_paths: list[str], ref_video: str | None, seed: int) -> str:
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
        try:
            with torch.no_grad():
                for block_name, block in pipe.pipeline._blocks.sub_blocks.items():
                    if block_name == "text_encoder":
                        continue
                    is_denoise = block_name == "denoise" or block_name.startswith("denoise.")
                    is_decode = block_name == "decode" or block_name.startswith("decode.")
                    if block_name == "vae_encoder" or block_name.startswith("vae_encoder."):
                        if references is not None:
                            pipe_vae.to("cuda")
                        pipe.pipeline, state = block(pipe.pipeline, state)
                        pipe_vae.to("cpu")
                        torch.cuda.empty_cache()
                    elif is_denoise:
                        if not tr_on_cuda:
                            tr.to("cuda")
                            tr_on_cuda = True
                        pipe.pipeline, state = block(pipe.pipeline, state)
                    elif is_decode:
                        if tr_on_cuda:
                            tr.to("cpu")
                            tr_on_cuda = False
                            torch.cuda.empty_cache()
                        pipe_vae.to("cuda")
                        pipe_audio_vae.to("cuda")
                        pipe.pipeline, state = block(pipe.pipeline, state)
                        pipe_vae.to("cpu")
                        pipe_audio_vae.to("cpu")
                        torch.cuda.empty_cache()
                    else:
                        pipe.pipeline, state = block(pipe.pipeline, state)
        finally:
            if tr_on_cuda:
                tr.to("cpu")
            pipe_vae.to("cpu")
            pipe_audio_vae.to("cpu")
            torch.cuda.empty_cache()

        out = str(pathlib.Path(tempfile.mkdtemp(prefix="af2_")) / f"anyflow2_{mode}_{seed}_{int(time.time())}.mp4")
        encode_video(
            state.get("videos")[0],
            fps=FPS,
            output_path=out,
            audio=state.get("audio")[0],
            audio_sample_rate=state.get("sampling_rate"),
        )
        if not os.path.exists(out) or os.path.getsize(out) == 0:
            raise RuntimeError(f"encode_video produced an empty file: {out}")
        return out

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


def _mock(progress) -> str:
    for i in range(NUM_STEPS):
        progress((i + 1, NUM_STEPS + 1), desc=f"Flow-map step {i + 1} / {NUM_STEPS}")
        time.sleep(0.6)
    progress((NUM_STEPS + 1, NUM_STEPS + 1), desc="Decoding video and audio")
    time.sleep(0.6)
    return str(ROOT / "examples" / "outputs" / "t2va_00.mp4")


def _render(mode: str, prompt: str, image_paths: list[str], ref_video: str | None, seed: int, progress) -> str:
    if MOCK:
        return _mock(progress)
    progress((0, NUM_STEPS + 1), desc="Encoding prompt via remote Qwen3-VL conditioner")
    try:
        prompt_file = _encode_remote(mode, prompt, image_paths, ref_video)
    except Exception as error:
        raise gr.Error(f"Remote conditioner ({CONDITIONER_SPACE}) failed: {type(error).__name__}: {error}")
    progress((1, NUM_STEPS + 1), desc="Running 4-step flow-map sampling & decoding")
    gpu_fn = _gpu_t2va if mode == "t2va" else _gpu_ref2va
    return gpu_fn(mode, prompt_file, image_paths, ref_video, seed)


def _seed(seed, randomize) -> int:
    return random.randint(0, MAX_SEED) if randomize else int(seed or 0)


def generate_t2va(scene, soundscape, music, seed, randomize, progress=gr.Progress()):
    if not scene or not scene.strip():
        raise gr.Error("Describe the scene first, or pick an example below.")
    seed = _seed(seed, randomize)
    start = time.time()
    path = _render("t2va", build_t2va_prompt(scene, soundscape, music), [], None, seed, progress)
    return path, seed, status_html(f"Generated in {time.time() - start:.1f} s", f"seed {seed} · {NUM_STEPS} NFEs", done=True)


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
    start = time.time()
    path = _render("ref2va", caption.strip(), images, ref_video, seed, progress)
    return path, seed, status_html(f"Generated in {time.time() - start:.1f} s", f"seed {seed} · {NUM_STEPS} NFEs", done=True)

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
  document.addEventListener('click', (event) => {
    const card = event.target.closest('.af-card');
    if (card) pick(card);
    if (event.target.closest('.af-run')) {
      document.querySelectorAll('.af-video video').forEach((v) => { try { v.pause(); } catch {} });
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
