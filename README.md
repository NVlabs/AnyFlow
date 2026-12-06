# AnyFlow 2.0 in ComfyUI

Run the released 4-step **AnyFlow 2.0** MiniMax-H3 LoRAs (**T2VA** and **Ref2VA**, synchronized video + audio) directly on ComfyUI's native MiniMax-H3 nodes.

AnyFlow 2.0 replaces H3's video and audio output heads with a continuous-horizon basis head (`num_horizon_basis = 128`) that predicts interval-averaged velocities across each sampling step. This package patches ComfyUI's `MiniMax-H3` output layer without expanding the head weights 128× in memory — contracting the basis coefficients into the LoRA B-matrix on the fly — so it runs with the same memory footprint as stock MiniMax-H3.

## Install

1. Update ComfyUI to a version with native MiniMax-H3 support (v0.47.0 or later).
2. Clone this branch into `ComfyUI/custom_nodes`:

   ```bash
   cd ComfyUI/custom_nodes
   git clone -b anyflow2-comfyui --single-branch https://github.com/NVlabs/AnyFlow AnyFlow2
   ```

3. Download the models into `ComfyUI/models`:

   | Folder | Files | Source |
   |---|---|---|
   | `diffusion_models` | `minimax_h3_fl2va_bf16.safetensors` (T2VA) and/or `minimax_h3_ref2va_bf16.safetensors` (Ref2VA) | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
   | `text_encoders` | `qwen3vl_32b_minimax_h3_bf16.safetensors` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
   | `vae` | `minimax_h3_video_vae_fp16.safetensors`, `minimax_h3_audio_vae_fp32.safetensors` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) |
   | `loras` | `AnyFlow2-H3-T2VA-33B-4step.pt` and/or `AnyFlow2-H3-Ref2VA-33B-4step.pt` | [dc-ai/AnyFlow2-LoRA-Collections](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections) |

   The released `.pt` LoRAs are loaded directly without conversion; **AnyFlow 2.0 LoRA** maps their block weights onto ComfyUI's fused `qkv_proj` / `mlp.fc1` layers and installs the basis output heads automatically.

## Workflows

Drag a workflow from [`workflows/`](workflows) into ComfyUI:

| Workflow | Mode | Base Model | LoRA |
|---|---|---|---|
| `workflows/anyflow2_t2va.json` | Text → Video + Audio (4 steps, 1344×768, 124 frames @ 24 fps) | `minimax_h3_fl2va_bf16.safetensors` | `AnyFlow2-H3-T2VA-33B-4step.pt` |
| `workflows/anyflow2_ref2va.json` | Reference → Video + Audio (4 steps, images + video refs) | `minimax_h3_ref2va_bf16.safetensors` | `AnyFlow2-H3-Ref2VA-33B-4step.pt` |

Both workflows use `SamplerCustom` with the `euler` sampler, `cfg = 1.0`, and `MiniMaxH3SigmaShift` (`shift_video = 12.0`, `shift_audio = 3.0`). For `anyflow2_ref2va.json`, copy the three sample references from [`examples/ref2va_swordsman/`](examples/ref2va_swordsman) (`image_01.png`, `image_02.png`, `video_01.mp4`) into `ComfyUI/input/`.

## Nodes

| Node | Description |
|---|---|
| **AnyFlow 2.0 LoRA** (`AnyFlow2LoraLoader`) | Loads a released AnyFlow 2.0 H3 LoRA (`.pt`), patches the transformer and token refiner blocks onto ComfyUI's MiniMax-H3 weights, and attaches the 128-basis video/audio output head. |
| **AnyFlow 2.0 Sigmas (4 steps)** (`AnyFlow2Sigmas`) | Produces the 4-step flow-map sigma schedule (`mode = t2va` uses `final_step_size_scale = 0.5`; `mode = ref2va` uses `0.6`). |

## Links

- Paper: [arXiv:2612.05524](https://arxiv.org/abs/2612.05524)
- Project Page: [nvlabs.github.io/AnyFlow/2.0/](https://nvlabs.github.io/AnyFlow/2.0/)
- Code: [NVlabs/AnyFlow](https://github.com/NVlabs/AnyFlow)
- Weights: [dc-ai/AnyFlow2-LoRA-Collections](https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections)
