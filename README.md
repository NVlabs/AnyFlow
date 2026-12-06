<p align="center">
  <img src="assets/branding/anyflow.png" width="500" alt="AnyFlow">
</p>

<h1 align="center">AnyFlow Family</h1>

<p align="center">
  <b>Large-Scale Diffusion Post-Training and Distillation</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.05524"><img src="https://img.shields.io/badge/Paper-AnyFlow_2.0-76B900?style=flat-square&amp;labelColor=374151" alt="Paper: AnyFlow 2.0"></a>
  <a href="https://arxiv.org/abs/2605.13724"><img src="https://img.shields.io/badge/Paper-AnyFlow_1.0-A31F34?style=flat-square&amp;labelColor=374151" alt="Paper: AnyFlow 1.0"></a>
  <br>
  <a href="https://nvlabs.github.io/AnyFlow/2.0/"><img src="https://img.shields.io/badge/Project-AnyFlow_2.0-76B900?style=flat-square&amp;labelColor=374151" alt="Project: AnyFlow 2.0"></a>
  <a href="https://nvlabs.github.io/AnyFlow/"><img src="https://img.shields.io/badge/Project-AnyFlow_1.0-A31F34?style=flat-square&amp;labelColor=374151" alt="Project: AnyFlow 1.0"></a>
</p>

## Projects

<table>
<tr>
<td width="40%" align="center">
  <a href="https://youtu.be/BZtCBaqqO4s"><img src="assets/readme/anyflow2-video.jpg" width="100%" alt="Watch the AnyFlow 2.0 overview video on YouTube"></a>
</td>
<td width="60%">
  <a href="AnyFlow2.0/"><b>AnyFlow 2.0</b></a><br>
  Unified diffusion distillation framework.<br>
  <sub>Supports data-free bidirectional diffusion distillation and autoregressive video diffusion post-training.</sub><br>
  <sub><a href="https://arxiv.org/abs/2612.05524">Paper</a> · <a href="https://nvlabs.github.io/AnyFlow/2.0/">Project page</a> · <a href="AnyFlow2.0/">Code</a> · <a href="https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections">Models</a> · <a href="https://huggingface.co/spaces/Enderfga/AnyFlow2">Demo</a> · <a href="https://github.com/NVlabs/AnyFlow/tree/anyflow2-gradio-demo">Gradio source</a> · <a href="https://github.com/NVlabs/AnyFlow/tree/anyflow2-comfyui">ComfyUI</a> · <a href="https://youtu.be/BZtCBaqqO4s">Video</a></sub>
</td>
</tr>
<tr>
<td width="40%" align="center">
  <a href="https://www.youtube.com/watch?v=BvMZ_oJm-5o"><img src="AnyFlow1.0/assets/demo_video_first_frame.png" width="100%" alt="AnyFlow 1.0 overview video — watch on YouTube"></a>
</td>
<td width="60%">
  <a href="AnyFlow1.0/"><b>AnyFlow 1.0</b></a><br>
  Any-step video diffusion with on-policy flow map distillation.<br>
  <sub>Generate videos at different step budgets with a single model. Supports causal and bidirectional models.</sub><br>
  <sub><a href="https://arxiv.org/abs/2605.13724">Paper</a> · <a href="AnyFlow1.0/">Code</a> · <a href="https://nvlabs.github.io/AnyFlow/">Project page</a> · <a href="https://huggingface.co/collections/nvidia/anyflow">Models</a> · <a href="https://nvlabs.github.io/AnyFlow/demo/">Demo</a> · <a href="https://www.youtube.com/watch?v=BvMZ_oJm-5o">Video</a></sub>
</td>
</tr>
</table>

<p align="center"><sub>Click a thumbnail to watch the overview video on YouTube.</sub></p>

## Download one project

Each project is self-contained. Download only the project you need using partial
clone and sparse checkout; the example below selects **AnyFlow 2.0**.

```bash
git clone --filter=blob:none --sparse --single-branch --branch main --depth 1 https://github.com/NVlabs/AnyFlow.git
cd AnyFlow
git sparse-checkout set AnyFlow2.0
cd AnyFlow2.0
```

For another project, replace `AnyFlow2.0` in the last two commands with
`AnyFlow1.0`. Only the selected project and shared root files are downloaded.

## News

- 🔥 **[2026.12.03]** We release [AnyFlow 2.0](https://arxiv.org/abs/2612.05524): a large-scale diffusion distillation framework for text-to-image, text-to-video, text-to-audio-video, and reference-to-audio-video generation, video world modeling, and streaming generative rendering. → [`AnyFlow2.0/`](AnyFlow2.0/)
- 🔥 **[2026.05.13]** We release [AnyFlow](https://arxiv.org/abs/2605.13724): any-step video diffusion with on-policy flow map distillation for causal and bidirectional models. → [`AnyFlow1.0/`](AnyFlow1.0/)

## AnyFlow 2.0 — Unified Diffusion Distillation Framework

AnyFlow 2.0 is a unified diffusion distillation framework for text-to-image, text-to-video, text-to-audio-video, and reference-to-audio-video generation, video world modeling, and streaming generative rendering.

<p align="center">
  <a href="https://youtu.be/BZtCBaqqO4s"><img src="assets/readme/anyflow2-performance.jpg" width="100%" alt="AnyFlow 2.0 performance across text-to-image, text-to-video, text-to-audio-video, reference-to-audio-video, video world modeling, and streaming generative rendering"></a>
</p>

### Models and applications

| Models | Application | Link |
|---|---|---|
| FLUX.1-Dev / FLUX.3-Base | Text-to-image generation | [Models](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) |
| Wan2.1-T2V-14B | Text-to-video generation | [Models](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) |
| H3-T2VA-33B | Text-to-audio-video generation | [Models](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) |
| H3-Ref2VA-33B | Reference-to-audio-video generation | [Models](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) |
| SolarWM-H3 | Video world modeling | [Models](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) |
| SolarRenderer-H3 | Streaming generative rendering | [Models](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) |

[Paper](https://arxiv.org/abs/2612.05524) · [Code and instructions](AnyFlow2.0/) · [Models](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) · [Project page](https://nvlabs.github.io/AnyFlow/2.0/) · [Demo](https://huggingface.co/spaces/Enderfga/AnyFlow2) · [Gradio source](https://github.com/NVlabs/AnyFlow/tree/anyflow2-gradio-demo) · [ComfyUI](https://github.com/NVlabs/AnyFlow/tree/anyflow2-comfyui) · [Video](https://youtu.be/BZtCBaqqO4s)

## AnyFlow 1.0 — On-Policy Flow Map Distillation

AnyFlow is the first flow-map-based distillation framework for any-step video diffusion.

<p align="center">
  <a href="https://nvlabs.github.io/AnyFlow/"><img src="assets/readme/anyflow1-performance.png" width="100%" alt="AnyFlow 1.0 test-time scaling compared with Self-Forcing, rCM, and the teacher model"></a>
</p>

### Models and applications

| Models | Application | Link |
|---|---|---|
| AnyFlow-FAR-Wan2.1-1.3B | Causal Video Generation | [Models](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-1.3B-Diffusers) |
| AnyFlow-FAR-Wan2.1-14B | Causal Video Generation | [Models](https://huggingface.co/nvidia/AnyFlow-FAR-Wan2.1-14B-Diffusers) |
| AnyFlow-Wan2.1-T2V-1.3B | Text-to-video generation | [Models](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers) |
| AnyFlow-Wan2.1-T2V-14B | Text-to-video generation | [Models](https://huggingface.co/nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers) |

[Paper](https://arxiv.org/abs/2605.13724) · [Code and instructions](AnyFlow1.0/) · [Project page](https://nvlabs.github.io/AnyFlow/) · [Video](https://www.youtube.com/watch?v=BvMZ_oJm-5o)

## License

This repository is released under the [Apache License 2.0](LICENSE). See each checkpoint's model card for its license.

## Citation

Please consider citing our work if you find it useful. Click a paper to show its BibTeX entry.

<details>
<summary><b>AnyFlow 2.0</b>: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression</summary>

```bibtex
@article{gu2026anyflow2,
  title={AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression},
  author={Gu, Yuchao and Fang, Guian and Song, Yiren and Wu, Junyi and Chen, Lan and Xin, Jingyu and Jiang, Yuxin and Zhan, Guanqi and Lu, Liming and Chen, Junyu and Ge, Wenhang and Mao, Qi and Ye, Yixuan and Lu, Dongyue and Huang, Junchao and Shou, Mike Zheng and Han, Song and Cai, Han},
  journal={arXiv preprint arXiv:2612.05524},
  year={2026}
}
```

</details>

<details>
<summary><b>AnyFlow 1.0</b>: Any-Step Video Diffusion Model with On-Policy Flow Map Distillation</summary>

```bibtex
@article{gu2026anyflow,
  title={AnyFlow: Any-Step Video Diffusion Model with On-Policy Flow Map Distillation},
  author={Gu, Yuchao and Fang, Guian and Jiang, Yuxin and Mao, Weijia and Han, Song and Cai, Han and Shou, Mike Zheng},
  journal={arXiv preprint arXiv:2605.13724},
  year={2026}
}
```

</details>

## Acknowledgement

We thank the authors of the following models and projects for sharing their work:

- [Diffusers](https://github.com/huggingface/diffusers): diffusion model implementations and model loading.
- [FLUX.1-Dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and [FLUX.3-Base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base): image generation backbones.
- [Wan2.1](https://github.com/Wan-Video/Wan2.1): 1.3B and 14B video generation backbones.
- [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3): text-to-audio-video and reference-to-audio-video backbones.
- [SolarWM-H3](https://github.com/Junchao-cs/SolarWM) and [SolarRenderer-H3](https://github.com/Enderfga/SolarRenderer): video world modeling and streaming generative rendering models used in AnyFlow 2.0.
- [PDD](https://github.com/NVlabs/FastGen): parallel decoding distillation for fast image and video generation.
- [FAR](https://github.com/showlab/FAR), [Self-Forcing](https://github.com/guandeh17/Self-Forcing), and [TiM](https://github.com/WZDTHU/TiM): implementations referenced by AnyFlow 1.0.
