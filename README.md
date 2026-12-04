# AnyFlow Family

Any-step diffusion distillation for image, video, and audio-video generation.

## Projects

| Project | Overview | Links | Code |
|---|---|---|---|
| **[AnyFlow 2.0](AnyFlow2.0/)** | Large-scale diffusion distillation with Distributional Trajectory Regression (DTR). | [Paper](https://arxiv.org/abs/2612.05524) · [Project page](https://nvlabs.github.io/AnyFlow/2.0/) | Coming soon |
| **[AnyFlow 1.0](AnyFlow1.0/)** | Any-step video diffusion with on-policy flow map distillation, supporting causal and bidirectional models. | [Paper](https://arxiv.org/abs/2605.13724) · [Project page](https://nvlabs.github.io/AnyFlow/) · [Demo](https://nvlabs.github.io/AnyFlow/demo/) · [Models](https://huggingface.co/collections/nvidia/anyflow) | Available |

## Get started

Clone the repository and enter the project you want to use:

```bash
git clone https://github.com/NVlabs/AnyFlow.git
cd AnyFlow/AnyFlow1.0
```

See the [AnyFlow 1.0 README](AnyFlow1.0/README.md) for environment setup, pretrained models, inference, training, and evaluation. Each project keeps its code, configs, and runtime files in its own directory. Run its commands from that directory.

AnyFlow 2.0 code is being prepared for release. Its [paper](https://arxiv.org/abs/2612.05524) and [project page](https://nvlabs.github.io/AnyFlow/2.0/) are available.

### Download one project

Use partial clone and sparse checkout to download only one project and the shared root files:

```bash
git clone --filter=blob:none --sparse --single-branch --branch main --depth 1 https://github.com/NVlabs/AnyFlow.git
cd AnyFlow
git sparse-checkout set AnyFlow1.0
cd AnyFlow1.0
```

## Citation

If you use a project, please cite its corresponding paper.

```bibtex
@article{gu2026anyflow2,
  title={AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression},
  author={Gu, Yuchao and Fang, Guian and Song, Yiren and Wu, Junyi and Chen, Lan and Xin, Jingyu and Jiang, Yuxin and Zhan, Guanqi and Lu, Liming and Chen, Junyu and Ge, Wenhang and Mao, Qi and Ye, Yixuan and Lu, Dongyue and Huang, Junchao and Shou, Mike Zheng and Han, Song and Cai, Han},
  journal={arXiv preprint arXiv:2612.05524},
  year={2026}
}

@article{gu2026anyflow,
  title={AnyFlow: Any-Step Video Diffusion Model with On-Policy Flow Map Distillation},
  author={Gu, Yuchao and Fang, Guian and Jiang, Yuxin and Mao, Weijia and Han, Song and Cai, Han and Shou, Mike Zheng},
  journal={arXiv preprint arXiv:2605.13724},
  year={2026}
}
```

## License

This repository is released under the [Apache License 2.0](LICENSE).
