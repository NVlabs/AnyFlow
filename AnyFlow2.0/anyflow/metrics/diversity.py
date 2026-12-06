# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""PDD-style diversity on existing VBench videos (five samples per prompt).

    python -m anyflow.metrics.diversity save_root_dir=results/.../sample_step_4

PDD specifies pairwise feature distances, but not the exact checkpoints or
preprocessing. This module fixes those choices below; its numbers need not match
Table 5. VideoMAE averages all final encoder tokens after the checkpoint's
trained LayerNorm, with the mean accumulated in float32.
"""

import gc
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from tqdm import tqdm


DEFAULT_METADATA = 'assets/benchmark/vbench/vbench_full_info.json'
MODEL_SPECS = {
    'vjepa2': {
        'repo': 'facebook/vjepa2-vitl-fpc64-256',
        'revision': 'b3c1679b7c34d3255ef3547f27c7b226aefab26f',
        'num_frames': 64,
        'pooling': 'mean of final encoder tokens',
    },
    'videomaev2': {
        'repo': 'OpenGVLab/VideoMAEv2-giant',
        'revision': 'd27568eb41ccb2d41bb191fc2e3fe5aad74942d4',
        'num_frames': 16,
        'pooling': 'float32 mean of all final encoder tokens after trained LayerNorm',
    },
}


def build_video_groups(save_root_dir, metadata_path=DEFAULT_METADATA):
    with open(metadata_path) as handle:
        prompts = dict.fromkeys(item['prompt_en'] for item in json.load(handle))
    if not prompts:
        raise ValueError(f'No prompts in {metadata_path}')
    groups = {
        prompt: [Path(save_root_dir) / 'samples' / f'{prompt}-{seed}.mp4' for seed in range(5)]
        for prompt in prompts
    }
    missing = [str(path) for paths in groups.values() for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing VBench videos:\n' + '\n'.join(missing))
    return groups


def pairwise_distances(features):
    """Average the ten unordered pairs; keep the original scale for L2."""
    features = torch.stack(features).float()
    if features.ndim != 2 or features.shape[0] != 5:
        raise ValueError('Expected five video feature vectors')
    if not torch.isfinite(features).all() or (features.norm(dim=1) == 0).any():
        raise ValueError('Video features must be finite and nonzero')
    i, j = torch.triu_indices(5, 5, offset=1, device=features.device)
    cosine = (1 - F.cosine_similarity(features[i], features[j], dim=-1)).clamp_min(0)
    l2 = (features[i] - features[j]).norm(dim=-1)
    return {'cosine': cosine.mean().item(), 'l2': l2.mean().item()}


def load_encoder(name, device):
    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    spec = MODEL_SPECS[name]
    model_path = snapshot_download(
        spec['repo'], revision=spec['revision'],
        local_dir=Path('experiments/pretrained_models/diversity') / spec['repo'].split('/')[-1],
        allow_patterns=['*.json', '*.py', 'model.safetensors'],
    )
    if name == 'vjepa2':
        from transformers import AutoVideoProcessor
        processor = AutoVideoProcessor.from_pretrained(model_path)
        model = AutoModel.from_pretrained(model_path)
    else:
        from safetensors.torch import load_file
        from transformers import AutoConfig, VideoMAEImageProcessor

        processor = VideoMAEImageProcessor.from_pretrained(model_path)
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        # The official 4.x custom model omits post_init, so load its encoder
        # directly instead of using the incompatible Transformers 5.x loader.
        model = AutoModel.from_config(config, trust_remote_code=True)
        state = load_file(str(Path(model_path) / 'model.safetensors'))
        model.load_state_dict({key: state[key] for key in model.state_dict()}, strict=True)
    dtype = torch.bfloat16 if torch.device(device).type == 'cuda' else torch.float32
    return model.eval().to(device=device, dtype=dtype), processor


@torch.inference_mode()
def encode_video(path, name, model, processor):
    from decord import VideoReader, cpu

    try:
        reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        indices = np.linspace(0, len(reader) - 1, MODEL_SPECS[name]['num_frames']).astype(int)
        frames = reader.get_batch(indices).asnumpy()
        if name == 'vjepa2':
            inputs = processor(frames, return_tensors='pt', do_sample_frames=False)
            pixels = inputs['pixel_values_videos'].to(device=model.device, dtype=model.dtype)
            features = model.get_vision_features(pixels).float().mean(dim=1)
        else:
            inputs = processor(list(frames), return_tensors='pt')
            pixels = inputs['pixel_values'].permute(0, 2, 1, 3, 4).to(device=model.device, dtype=model.dtype)
            # The official extract_features selects only the first patch token.
            encoder = model.model
            tokens = encoder.patch_embed(pixels)
            tokens = encoder.pos_drop(tokens + encoder.pos_embed.to(tokens))
            for block in encoder.blocks:
                tokens = block(tokens)
            features = encoder.norm(tokens).float().mean(dim=1)
        return features.squeeze(0).cpu()
    except Exception as error:
        raise RuntimeError(f'Failed to encode video {path}: {error}') from error


def evaluate(save_root_dir, metadata_path=DEFAULT_METADATA, device='cuda'):
    groups = build_video_groups(save_root_dir, metadata_path)
    per_prompt = {prompt: {} for prompt in groups}
    protocol = {}
    for name, spec in MODEL_SPECS.items():
        model, processor = load_encoder(name, device)
        protocol[name] = {
            **spec, 'dtype': str(model.dtype),
            'processor': processor.to_dict(),
        }
        for prompt, paths in tqdm(groups.items(), desc=name):
            features = [encode_video(path, name, model, processor) for path in paths]
            scores = pairwise_distances(features)
            per_prompt[prompt].update({f'{name}_{metric}': value for metric, value in scores.items()})
        del model, processor
        gc.collect()
        if torch.device(device).type == 'cuda':
            torch.cuda.empty_cache()
    metrics = {
        key: sum(scores[key] for scores in per_prompt.values()) / len(per_prompt)
        for key in next(iter(per_prompt.values()))
    }
    results = {
        **metrics, 'num_prompts': len(groups), 'num_videos': 5 * len(groups),
        'metadata_path': str(metadata_path),
        'protocol': {
            'frame_sampling': 'uniform over the entire decoded video, including endpoints',
            'aggregation': 'mean over 10 unordered pairs, then equal mean over prompts',
            'cosine': '1 - cosine_similarity', 'l2': 'Euclidean distance of unnormalized features',
            'models': protocol,
        },
        'per_prompt': per_prompt,
    }
    output = Path(save_root_dir) / 'diversity_results.json'
    with output.open('w') as handle:
        json.dump(results, handle, indent=4, allow_nan=False)
    print(json.dumps(metrics, indent=4), flush=True)
    print(f'Diversity results saved to {output}', flush=True)
    return results


def main():
    args = OmegaConf.to_container(OmegaConf.from_cli(), resolve=True)
    evaluate(**args)


if __name__ == '__main__':
    main()
