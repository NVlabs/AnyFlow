---
title: AnyFlow 2.0 - 4-Step Video with Audio
emoji: 🎬
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: true
license: other
startup_duration_timeout: 1h
short_description: 4-step MiniMax-H3 video & audio generation (T2VA & Ref2VA)
---

# AnyFlow 2.0 — four-step video with audio

AnyFlow 2.0 distils the 33B [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) audio-video
diffusion model into a four-step generator. This Space runs the two released H3 modes:

- **Text → Video + Audio** — write a scene and a soundscape, get a 5.2 s 1344×768 clip with its soundtrack.
- **Reference → Video + Audio** — hand it reference images and a motion clip, get a video that follows them.

Both run at **4 NFEs**, 124 frames, 24 fps, seed 1 by default, following the official
`AnyFlow2.0/demo.py` recipe. The curated examples per mode were rendered with the released LoRAs and are
shown as-is; editing a prompt and pressing Generate runs inference live.

**Architecture.** The 62 GiB Qwen3-VL text conditioner runs in a separate Space
([`multimodalart/qwen3vl-conditioner`](https://huggingface.co/spaces/multimodalart/qwen3vl-conditioner))
so this Space never loads it; `prompt_embeds` + `text_token_tags` cross as a safetensors file.
The released LoRAs are merged into the 33B MiniMax-H3 transformers on CPU, and each ZeroGPU `xlarge`
call places only the active mode's transformer and VAEs on the GPU stage by stage.

[Paper](https://arxiv.org/abs/2612.05524) ·
[Project page](https://nvlabs.github.io/AnyFlow/2.0/) ·
[Code](https://github.com/NVlabs/AnyFlow) ·
[Models](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections)

```bibtex
@article{gu2026anyflow2,
  title={AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression},
  author={Gu, Yuchao and Fang, Guian and Song, Yiren and Wu, Junyi and Chen, Lan and Xin, Jingyu and Jiang, Yuxin and Zhan, Guanqi and Lu, Liming and Chen, Junyu and Ge, Wenhang and Mao, Qi and Ye, Yixuan and Lu, Dongyue and Huang, Junchao and Shou, Mike Zheng and Han, Song and Cai, Han},
  journal={arXiv preprint arXiv:2612.05524},
  year={2026}
}
```
