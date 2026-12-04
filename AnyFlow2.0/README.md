<p align="center">
  <img src="../assets/branding/anyflow.png" width="500" alt="AnyFlow">
</p>

# 🚀 AnyFlow 2.0

[![arXiv](https://img.shields.io/badge/arXiv-2612.05524-b31b1b.svg)](https://arxiv.org/abs/2612.05524)
[![Project Page](https://img.shields.io/badge/Project-Website-orange)](https://nvlabs.github.io/AnyFlow/2.0/)
[![HuggingFace](https://img.shields.io/badge/🤗%20HuggingFace-Models-yellow)](https://huggingface.co/guyuchao/AnyFlow2-LoRA-Collections)

## 📖 Overview

[![Watch the AnyFlow 2.0 demo](assets/readme/demo-preview.jpg)](https://youtu.be/BZtCBaqqO4s)

We introduce **AnyFlow 2.0**, a large-scale diffusion distillation framework for data-free bidirectional diffusion distillation and autoregressive video diffusion post-training.

- 🔀 **Unified Framework for Multiple Tasks**: Supports text-to-image, text-to-video, text-to-audio-video, and reference-to-audio-video generation, video world modeling, and streaming generative rendering.
- ⚡ **Rich Details and Stable Structures in Few Steps**: Preserves fine visual details and stable structures with few-step sampling.
- 🎬 **Diversity without Compromising Quality**: Improves sample diversity while maintaining generation quality.

## 🛠️ Setup Environment

#### 1️⃣ Create conda environment

```bash
conda create -n anyflow2 python=3.11
conda activate anyflow2
```

#### 2️⃣ Install PyTorch & dependencies

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt --no-build-isolation
```

#### 3️⃣ Install pre-commit (optional)

```bash
pre-commit install
```

## 🎮 Run Demo

#### 📥 Download base models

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

#### 📥 Download AnyFlow 2.0 LoRAs

Download the [AnyFlow 2.0 LoRA collection](https://huggingface.co/guyuchao/AnyFlow2-LoRA-Collections):

```bash
hf download guyuchao/AnyFlow2-LoRA-Collections --local-dir experiments/pretrained_models/AnyFlow2-LoRA-Collections
```

The demo and test configs use the following layout, including the `FLUX.3-Klevin-Base` directory name:

```text
experiments/pretrained_models/AnyFlow2-LoRA-Collections/
    FLUX.1-Dev/
        AnyFlow2-FLUX.1-Dev-4step.pt
    FLUX.3-Klevin-Base/
        AnyFlow2-FLUX.3-Klevin-Base-4step.pt
    Wan2.1-T2V-14B/
        AnyFlow2-Wan2.1-T2V-14B-4step.pt
    H3-T2VA-33B/
        AnyFlow2-H3-T2VA-33B-4step.pt
    H3-Ref2VA-33B/
        AnyFlow2-H3-Ref2VA-33B-4step.pt
```

#### ▶️ Start demo

```bash
python demo.py task=wan_t2v save_dir=results/demo
```

Select another task with `task`:

| Task | Model | Output |
|---|---|---|
| `flux1_t2i` | FLUX.1-Dev | `flux1_t2i.png` |
| `flux3_t2i` | FLUX.3-Base | `flux3_t2i.png` |
| `wan_t2v` | Wan2.1-T2V-14B | `wan_t2v.mp4` |
| `h3_t2va` | H3-T2VA-33B | `h3_t2va.mp4` with audio |
| `h3_ref2va` | H3-Ref2VA-33B | `h3_ref2va.mp4` with audio |

For example:

```bash
python demo.py task=flux1_t2i save_dir=results/demo
python demo.py task=flux3_t2i save_dir=results/demo
python demo.py task=h3_t2va save_dir=results/demo
python demo.py task=h3_ref2va save_dir=results/demo
```

Each example runs on one CUDA device and uses a fixed prompt from `assets/validation/`, 4 inference steps, and seed 1. Edit the prompt assets or the selected example in [demo.py](demo.py) to use your own inputs. H3 Ref2VA includes bundled reference examples. Use a GPU with enough memory for the selected model and its components.

## 🏋️ Training

Training uses **`mode: train`** configs under `options/train/`.

#### Data preparation

Place the training data at the paths used by the configs:

```text
datasets/AnyFlow2-Dataset/
    training/t2i/t2i_prompts_250k.json
    training/t2v/vidprom_prompts_248k.json
    training/ref2va/Ref2VA-20K/train.json
```

| Model | Prompt field |
|---|---|
| FLUX.1-Dev | `origin` |
| FLUX.3-Base | `flux3_upsampler` |
| Wan2.1-T2V-14B | `origin` |
| H3 T2VA | `h3_recaption` |
| H3 Ref2VA | `caption`, with reference assets |

Text prompt JSON files map sample IDs to records containing the selected prompt field. The FLUX configs use resolution buckets; each image prompt record also needs `height` and `width`.

Ref2VA records follow the [bundled reference examples](assets/validation/h3/minimax_h3_ref2va_prompts.json). Keep each record's `asset` directory relative to `train.json`, with its `metadata.json` and reference media. Data-free distillation uses prompts and reference conditions without ground-truth generation targets.

#### Launch

```bash
torchrun --nnodes 1 --nproc_per_node=8 --master_port 17154 \
    -m far.main \
    config_path=options/train/anyflow2_wan/wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml
```

Set `--nproc_per_node` to the number of GPUs you use. Logs, samples, and checkpoints go under **`experiments/<run_name>/`**, where `run_name` is the config's `name` field.

Use the corresponding config for each model:

| Model | Training config | Test config |
|---|---|---|
| FLUX.1-Dev | [Train](options/train/anyflow2_flux1/train_flux1_anyflow2_datafree_lr5e-5_1k_b32.yml) | [Test](options/test/anyflow2_flux1/test_flux1_anyflow2_datafree_lr5e-5_1k_b32.yml) |
| FLUX.3-Base | [Train](options/train/anyflow2_flux3/train_flux3_anyflow2_datafree_lr5e-5_5k_b32.yml) | [Test](options/test/anyflow2_flux3/test_flux3_anyflow2_datafree_lr5e-5_5k_b32.yml) |
| Wan2.1-T2V-14B | [Train](options/train/anyflow2_wan/wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml) | [Test](options/test/anyflow2_wan/test_wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml) |
| H3 T2VA | [Train](options/train/anyflow2_h3_t2va/train_h3_anyflow2_datafree_124f_768x1344_lr5e-5_1k_b16.yml) | [Test](options/test/anyflow2_h3_t2va/test_h3_anyflow2_datafree_124f_768x1344_lr5e-5_1k_b16.yml) |
| H3 Ref2VA | [Train](options/train/anyflow2_h3_ref2va/train_h3_ref2va_anyflow2_datafree_124f_768x1344_lr5e-5_1k_b16.yml) | [Test](options/test/anyflow2_h3_ref2va/test_h3_ref2va_anyflow2_datafree_124f_768x1344_lr5e-5_1k_b16.yml) |

## 📊 Evaluation

Use **`mode: eval`** configs under `options/test/` for batch inference on the bundled validation prompts:

```bash
torchrun --nnodes 1 --nproc_per_node=4 --master_port 17154 \
    -m far.main \
    config_path=options/test/anyflow2_wan/test_wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml
```

Outputs and logs are written under **`results/<run_name>/`**. The test configs load the matching LoRA checkpoint with `pretrained_weight: ema`. To use your own checkpoint, update `models.transformer_cfg.pretrained_path` in the selected config.

## 📜 License

This project is released under the **Apache License 2.0**. See [LICENSE](LICENSE) for full text. Base models retain their own licenses.

## 📬 Contact & Discussion

Feel free to open an issue or email [Yuchao Gu](mailto:yuchaogu9710@gmail.com) for questions about the codebase.

## ⭐ Acknowledgement

This codebase is built on [Diffusers](https://github.com/huggingface/diffusers). We thank the authors of [FLUX.1-Dev](https://huggingface.co/black-forest-labs/FLUX.1-dev), [FLUX.3-Base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base), [Wan2.1](https://github.com/Wan-Video/Wan2.1), and [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) for sharing their base models.

We also thank [SolarWM-H3](https://github.com/Junchao-cs/SolarWM), [SolarRenderer-H3](https://github.com/Enderfga/SolarRenderer), [PDD](https://github.com/NVlabs/FastGen), [FAR](https://github.com/showlab/FAR), [Self-Forcing](https://github.com/guandeh17/Self-Forcing), and [TiM](https://github.com/WZDTHU/TiM) for sharing their work.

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
