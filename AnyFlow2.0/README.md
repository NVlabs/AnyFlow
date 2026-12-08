# 🚀 AnyFlow 2.0

[![arXiv](https://img.shields.io/badge/arXiv-2612.05524-b31b1b.svg)](https://arxiv.org/abs/2612.05524)
[![Project Page](https://img.shields.io/badge/Project-Website-orange)](https://nvlabs.github.io/AnyFlow/2.0/)
[![Gradio Demo](https://img.shields.io/badge/Gradio-Demo-blue?logo=gradio)](https://huggingface.co/spaces/Enderfga/AnyFlow2)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Node-8A2BE2)](https://github.com/NVlabs/AnyFlow/tree/anyflow2-comfyui)
[![HuggingFace](https://img.shields.io/badge/🤗%20HuggingFace-Models-yellow)](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections)

## 📖 Overview

[![Watch the AnyFlow 2.0 demo](assets/readme/demo-preview.jpg)](https://youtu.be/BZtCBaqqO4s)

We introduce **AnyFlow 2.0**, a large-scale diffusion distillation framework for data-free bidirectional diffusion distillation and autoregressive video diffusion post-training.

- 🔀 **Unified Framework for Multiple Tasks**: Supports text-to-image, text-to-video, text-to-audio-video, and reference-to-audio-video generation, video world modeling, and streaming generative rendering.
- ⚡ **Rich Details and Stable Structures in Few Steps**: Preserves fine visual details and stable structures with few-step sampling.
- 🎬 **Diversity without Compromising Quality**: Improves sample diversity while maintaining generation quality.

## 📰 News

- We release the [Gradio demo](https://huggingface.co/spaces/Enderfga/AnyFlow2) ([source code](https://github.com/NVlabs/AnyFlow/tree/anyflow2-gradio-demo)) and [ComfyUI node](https://github.com/NVlabs/AnyFlow/tree/anyflow2-comfyui) for AnyFlow 2.0.

## 🛠️ Setup Environment

### 1️⃣ Create conda environment

```bash
conda create -n anyflow2 python=3.11
conda activate anyflow2
```

### 2️⃣ Install PyTorch & dependencies

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt --no-build-isolation
```

### 3️⃣ Install pre-commit (optional)

```bash
pre-commit install
```

## 🎮 Run Demo

Try the [online demo on Hugging Face Spaces](https://huggingface.co/spaces/Enderfga/AnyFlow2), or run it locally with the instructions below.

### 📥 Download base models

Download only the base models needed for your task. Use `hf auth login` if a model requires authentication.

```bash
# FLUX.1 text-to-image
hf download black-forest-labs/FLUX.1-dev --local-dir experiments/pretrained_models/FLUX.1-dev

# FLUX.3 text-to-image and its prompt upsampler
hf download black-forest-labs/flux-3-image-klein-base --local-dir experiments/pretrained_models/flux-3-image-klein-base
hf download black-forest-labs/flux-3-image-klein-pup --local-dir experiments/pretrained_models/flux-3-image-klein-pup

# Wan2.1 text-to-video
hf download Wan-AI/Wan2.1-T2V-14B-Diffusers --local-dir experiments/pretrained_models/Wan2.1-T2V-14B-Diffusers

# MiniMax-H3 audio-video generation; use the root-level Diffusers components
hf download MiniMaxAI/MiniMax-H3 --exclude "FL2VA/*" "Ref2VA/*" --local-dir experiments/pretrained_models/MiniMax-H3
```

### 📥 Download AnyFlow 2.0 LoRAs

Download the [AnyFlow 2.0 LoRA collection](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections):

```bash
hf download dc-ai/AnyFlow2-LoRA-Collections --local-dir experiments/pretrained_models/AnyFlow2-LoRA-Collections
```

The demo and test configs use the following directory layout:

```text
experiments/pretrained_models/AnyFlow2-LoRA-Collections/
├── FLUX.1-Dev/
│   └── AnyFlow2-FLUX.1-Dev-4step.pt
├── FLUX.3-Klevin-Base/
│   └── AnyFlow2-FLUX.3-Klevin-Base-4step.pt
├── Wan2.1-T2V-14B/
│   └── AnyFlow2-Wan2.1-T2V-14B-4step.pt
├── H3-T2VA-33B/
│   └── AnyFlow2-H3-T2VA-33B-4step.pt
└── H3-Ref2VA-33B/
    └── AnyFlow2-H3-Ref2VA-33B-4step.pt
```

### ▶️ Start demo

```bash
python demo.py task=wan_t2v save_dir=results/demo
```

Select another task with `task`:

| Task | Model | Command |
|---|---|---|
| `flux1_t2i` | FLUX.1-Dev | `python demo.py task=flux1_t2i save_dir=results/demo` |
| `flux3_t2i` | FLUX.3-Base | `python demo.py task=flux3_t2i save_dir=results/demo` |
| `wan_t2v` | Wan2.1-T2V-14B | `python demo.py task=wan_t2v save_dir=results/demo` |
| `h3_t2va` | H3-T2VA-33B | `python demo.py task=h3_t2va save_dir=results/demo` |
| `h3_ref2va` | H3-Ref2VA-33B | `python demo.py task=h3_ref2va save_dir=results/demo` |

Edit the prompts in `assets/validation/` or [demo.py](demo.py) to use your own inputs.

### 💻 Native C++/CUDA Inference (tela)

A third-party C++/CUDA inference engine is available at [sfumato-ai/tela](https://github.com/sfumato-ai/tela), supporting AnyFlow 2.0's 128-basis continuous-horizon head for `H3-Ref2VA-33B` and `H3-T2VA-33B` with 4-step default or arbitrary *n*-step schedules, `:fold` / `:branch` LoRA execution, INT8 / W4A8 / NVFP4 quantization, and joint 32 kHz audio generation. Converted Apache-2.0 `.safetensors` weights are hosted at [sfumato-ai/AnyFlow2-H3-safetensors](https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors), or upstream `.pt` checkpoints can be converted directly with [`scripts/convert_anyflow2.py`](https://github.com/sfumato-ai/tela/blob/main/scripts/convert_anyflow2.py).

```bash
tela render --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 \
  --ref ref.png --size 736x1312 --frames 107 --audio generate \
  --prompt "<your prompt>" -o out.mp4
```

## 🏋️ Training

### Data preparation

Download the training data and benchmark assets from [AnyFlow2-Dataset](https://huggingface.co/datasets/dc-ai/AnyFlow2-Dataset):

```bash
hf download dc-ai/AnyFlow2-Dataset --repo-type dataset --local-dir datasets/AnyFlow2-Dataset
```

For H3 Ref2VA training, merge and extract the two Ref2VA-20K archive volumes:

```bash
(
  cd datasets/AnyFlow2-Dataset/training/ref2va/Ref2VA-20K
  cat samples.zip.001 samples.zip.002 > samples.zip
  unzip samples.zip
)
```

After extracting the training and benchmark archives (see Evaluation below), the data layout is:

```text
datasets/AnyFlow2-Dataset/
├── training/
│   ├── t2i/
│   │   └── t2i_prompts_250k.json
│   ├── t2v/
│   │   └── vidprom_prompts_248k.json
│   └── ref2va/
│       └── Ref2VA-20K/
│           ├── train.json
│           └── samples/
│               └── <sample_id>/
│                   ├── metadata.json
│                   └── references/
└── benchmark/
    └── omnivbench/
        └── samples/
            └── <sample_id>/
                ├── metadata.json
                └── references/
```

| Dataset | Source | Models |
|---|---|---|
| T2I prompts (~250K) | [t2i-prompts-3m](https://huggingface.co/datasets/Lakonik/t2i-prompts-3m) | FLUX.1, FLUX.3 |
| T2V prompts (~248K) | [VidProM](https://vidprom.github.io/), via [Self-Forcing](https://huggingface.co/gdhe17/Self-Forcing) | Wan2.1, H3 T2VA |
| Ref2VA-20K | [Omni-R2V](https://huggingface.co/datasets/wxli318/Omni-R2V), plus a small amount of self-collected data | H3 Ref2VA |

Ref2VA-20K includes captions, per-sample metadata, and reference images, videos, and audio. The configs select the prompt field for each model. See the [dataset card](https://huggingface.co/datasets/dc-ai/AnyFlow2-Dataset) for details.

### Launch

Set `CONFIG_PATH` to a training config from the table below.

**Single-machine training** ([main.sh](main.sh))

```bash
CONFIG_PATH="options/train/anyflow2_wan/wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml"

torchrun --nnodes 1 --nproc_per_node=4 --master_port 12345 \
    -m anyflow.main \
    config_path="$CONFIG_PATH"
```

**Slurm training** ([slurm.sh](slurm.sh))

```bash
CONFIG_PATH="options/train/anyflow2_wan/wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml"
NUM_NODES=4
PARTITION="batch,backfill"
NUM_ARRAY_TASKS=10

python -m slurm.base \
    num_nodes="$NUM_NODES" \
    config_path="$CONFIG_PATH" \
    partition="$PARTITION" \
    num_array_tasks="$NUM_ARRAY_TASKS"
```

Adjust `--nproc_per_node`, `NUM_NODES`, and `PARTITION` for your setup. Logs, samples, and checkpoints go under **`experiments/<run_name>/`**, where `run_name` is the config's `name` field.

Use the corresponding config for each model:

| Model | Training config | Training resources | Training time |
|:---:|:---:|:---:|:---:|
| FLUX.1-Dev | [Train](options/train/anyflow2_flux1/train_flux1_anyflow2_datafree_lr5e-5_1k_b32.yml) | 16 × GB200 | ~3.4 hr (3,000 iter) |
| FLUX.3-Base | [Train](options/train/anyflow2_flux3/train_flux3_anyflow2_datafree_lr5e-5_5k_b32.yml) | 16 × GB200 | ~4.3 hr (3,000 iter) |
| Wan2.1-T2V-14B | [Train](options/train/anyflow2_wan/wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml) | 16 × GB200 | ~8.0 hr (1,000 iter) |
| H3 T2VA | [Train](options/train/anyflow2_h3_t2va/train_h3_anyflow2_datafree_124f_768x1344_lr5e-5_1k_b16.yml) | 16 × GB200 | ~14.0 hr (1,000 iter) |
| H3 Ref2VA | [Train](options/train/anyflow2_h3_ref2va/train_h3_ref2va_anyflow2_datafree_124f_768x1344_lr5e-5_1k_b16.yml) | 16 × GB200 | ~53.6 hr (1,000 iter) |

## 📊 Evaluation

### Evaluation protocol

| Model | Metric | Test config | Official model | Official samples | Integrated scoring suite |
|:---:|:---:|:---:|:---:|:---:|:---:|
| FLUX.1-Dev | [GenEval](https://arxiv.org/abs/2310.11513), [DPG-Bench](https://arxiv.org/abs/2403.05135), [OneIG](https://arxiv.org/abs/2506.07977) | [Test](options/test/anyflow2_flux1/test_flux1_anyflow2_datafree_lr5e-5_1k_b32.yml) | [LoRA](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections/blob/main/FLUX.1-Dev/AnyFlow2-FLUX.1-Dev-4step.pt) | [samples](https://huggingface.co/datasets/dc-ai/AnyFlow2-Dataset/tree/main/precompute_samples/flux1) | [guyuchao/anyflow2-image-bench](https://github.com/guyuchao/anyflow2-image-bench) |
| FLUX.3-Base | [GenEval](https://arxiv.org/abs/2310.11513), [DPG-Bench](https://arxiv.org/abs/2403.05135), [OneIG](https://arxiv.org/abs/2506.07977) | [Test](options/test/anyflow2_flux3/test_flux3_anyflow2_datafree_lr5e-5_5k_b32.yml) | [LoRA](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections/blob/main/FLUX.3-Klevin-Base/AnyFlow2-FLUX.3-Klevin-Base-4step.pt) | [samples](https://huggingface.co/datasets/dc-ai/AnyFlow2-Dataset/tree/main/precompute_samples/flux3) | [guyuchao/anyflow2-image-bench](https://github.com/guyuchao/anyflow2-image-bench) |
| Wan2.1-T2V-14B | [VBench](https://arxiv.org/abs/2311.17982) | [Test](options/test/anyflow2_wan/test_wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml) | [LoRA](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections/blob/main/Wan2.1-T2V-14B/AnyFlow2-Wan2.1-T2V-14B-4step.pt) | [samples](https://huggingface.co/datasets/dc-ai/AnyFlow2-Dataset/tree/main/precompute_samples/wan) | [guyuchao/anyflow2-vbench](https://github.com/guyuchao/anyflow2-vbench) |
| H3 T2VA | [VBench](https://arxiv.org/abs/2311.17982), [Audiobox Aesthetics](https://arxiv.org/abs/2502.05139), [ImageBind](https://arxiv.org/abs/2305.05665), [DeSync](https://arxiv.org/abs/2401.16423), [JavisScore](https://arxiv.org/abs/2503.23377) | [Test](options/test/anyflow2_h3_t2va/test_h3_anyflow2_datafree_124f_768x1344_lr5e-5_1k_b16.yml) | [LoRA](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections/blob/main/H3-T2VA-33B/AnyFlow2-H3-T2VA-33B-4step.pt) | [samples](https://huggingface.co/datasets/dc-ai/AnyFlow2-Dataset/tree/main/precompute_samples/h3_t2va) | [guyuchao/anyflow2-t2va-bench](https://github.com/guyuchao/anyflow2-t2va-bench) |
| H3 Ref2VA | [OmniVBench](https://arxiv.org/abs/2609.22069) | [Test](options/test/anyflow2_h3_ref2va/test_h3_ref2va_anyflow2_datafree_124f_768x1344_lr5e-5_1k_b16.yml) | [LoRA](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections/blob/main/H3-Ref2VA-33B/AnyFlow2-H3-Ref2VA-33B-4step.pt) | [samples](https://huggingface.co/datasets/dc-ai/AnyFlow2-Dataset/tree/main/precompute_samples/h3_ref2va) | [guyuchao/anyflow2-ref2va-bench](https://github.com/guyuchao/anyflow2-ref2va-bench) |

### Benchmark data preparation

For H3 Ref2VA evaluation, extract the OmniVBench archive included in the full dataset download above:

```bash
unzip datasets/AnyFlow2-Dataset/benchmark/omnivbench/samples.zip -d datasets/AnyFlow2-Dataset/benchmark/omnivbench
```

The archive contains metadata and reference media for 813 benchmark cases. The prompts are included in [assets/benchmark/ref2va_bench/ref2va_bench_full_info.json](assets/benchmark/ref2va_bench/ref2va_bench_full_info.json). The extracted `samples/` directory sits under `datasets/AnyFlow2-Dataset/benchmark/omnivbench/`, matching `datasets.val_ref2va_bench.asset_root` in the test config.

### 1. Install the benchmark

Follow the corresponding benchmark repository to install its evaluation environment and dependencies. Set `val.eval_cfg.<benchmark_name>.env` in the test config to the installed environment directory. For example, in the Wan test config:

```yaml
val:
  eval_cfg:
    val_vbench:
      env: /path/to/envs/anyflow2_vbench
```

### 2. Generate benchmark samples

Set `CONFIG_PATH` to the model's test config under `options/test/`.

**Single-machine evaluation**

```bash
CONFIG_PATH="options/test/anyflow2_wan/test_wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml"

torchrun --nnodes 1 --nproc_per_node=4 --master_port 12345 \
    -m anyflow.main \
    config_path="$CONFIG_PATH"
```

**Slurm evaluation**

```bash
CONFIG_PATH="options/test/anyflow2_wan/test_wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml"
NUM_NODES=4
PARTITION="batch,backfill"
NUM_ARRAY_TASKS=10

python -m slurm.base \
    num_nodes="$NUM_NODES" \
    config_path="$CONFIG_PATH" \
    partition="$PARTITION" \
    num_array_tasks="$NUM_ARRAY_TASKS"
```

Benchmark samples are saved under `results/<run_name>/visualization/<benchmark_name>/iter_final/sample_step_4/samples/`.

### 3. Compute evaluation scores

If the evaluation environment is configured in Step 1, a scoring job is automatically submitted to Slurm after benchmark sample generation finishes.

#### 3.1. Evaluate precomputed samples

The [precomputed samples](https://huggingface.co/datasets/dc-ai/AnyFlow2-Dataset/tree/main/precompute_samples) include AnyFlow 2.0, teacher, and comparison outputs. Use them to compute scores without running generation. Install the corresponding scoring suite and resources from Step 1 first.

## 📜 License

This project is released under the **Apache License 2.0**. See [LICENSE](LICENSE) for full text. Base models retain their own licenses.

## 📬 Contact & Discussion

Feel free to open an issue or email [Yuchao Gu](mailto:yuchaogu9710@gmail.com) for questions about the codebase.

## ⭐ Acknowledgement

This codebase is built on [Diffusers](https://github.com/huggingface/diffusers). We thank the authors of [FLUX.1-Dev](https://huggingface.co/black-forest-labs/FLUX.1-dev), [FLUX.3-Base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base), [Wan2.1](https://github.com/Wan-Video/Wan2.1), and [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) for sharing their base models.

We also thank [SolarWM-H3](https://github.com/Junchao-cs/SolarWM), [SolarRenderer-H3](https://github.com/Enderfga/SolarRenderer), [PDD](https://github.com/NVlabs/FastGen), [SMD](https://github.com/zjwfufu/smd), and [PTD](https://alan-lanfeng.github.io/PTD/) for sharing their work.

## 📚 Citation

If you find AnyFlow 2.0 useful in your research, please cite our work:

```bibtex
@article{gu2026anyflow2,
  title={AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression},
  author={Gu, Yuchao and Fang, Guian and Song, Yiren and Wu, Junyi and Chen, Lan and Xin, Jingyu and Jiang, Yuxin and Zhan, Guanqi and Lu, Liming and Chen, Junyu and Ge, Wenhang and Mao, Qi and Ye, Yixuan and Lu, Dongyue and Huang, Junchao and Shou, Mike Zheng and Han, Song and Cai, Han},
  journal={arXiv preprint arXiv:2612.05524},
  year={2026}
}
```
