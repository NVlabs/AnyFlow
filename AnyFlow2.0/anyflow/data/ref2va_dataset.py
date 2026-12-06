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

import json
import os.path as osp

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from anyflow.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class Ref2VADataset(Dataset):

    def __init__(self, prompt_path, asset_root=None):
        with open(prompt_path, 'r', encoding='utf-8') as f:
            captions = json.load(f)
        self.samples = [dict(sample, id=sample_id) for sample_id, sample in captions.items()]
        self.root = osp.abspath(asset_root) if asset_root is not None else osp.dirname(osp.abspath(prompt_path))
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from diffusers.modular_pipelines.minimax_h3.references import _decode_audio_file, _decode_video_file

        sample = self.samples[index]
        folder = osp.join(self.root, sample['asset'])
        with open(osp.join(folder, 'metadata.json'), 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        references = metadata['references']
        item = {'id': sample['id'], 'name': sample.get('name', sample['id']), 'prompts': sample['caption'], 'references': [], 'ground_truth': None}
        if 'seed' in sample:
            item['seed'] = sample['seed']
        video_paths = {reference['path'] for reference in references if reference['label'].startswith('<Video ')}
        videos = {}
        for reference in references:
            label = reference['label']
            path = osp.join(folder, reference['path'])
            data = dict(reference, path=path)
            if label.startswith('<Picture '):
                with Image.open(path) as image:
                    image = image.convert('RGB')
                    width, height = image.size
                    if max(width, height) > 4 * min(width, height):
                        # Preserve the whole image within H3's supported aspect ratios.
                        pixels = np.asarray(image)
                        edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
                        color = tuple(int(c) for c in np.median(edge, axis=0))
                        size = (max(width, int(np.ceil(height / 4))), max(height, int(np.ceil(width / 4))))
                        canvas = Image.new('RGB', size, color)
                        canvas.paste(image, ((size[0] - width) // 2, (size[1] - height) // 2))
                        image = canvas
                    data['pixel_values'] = self.transform(image)
            elif label.startswith(('<Video ', '<Audio ')):
                if reference['path'] in video_paths:
                    if path not in videos:
                        videos[path] = _decode_video_file(path)
                    frames, fps, audio, sample_rate = videos[path]
                else:
                    audio, sample_rate = _decode_audio_file(path)
                start_sec, end_sec = reference.get('start_sec', 0.), reference.get('end_sec')
                if label.startswith('<Video '):
                    start = round(start_sec * fps)
                    end = round(end_sec * fps) if end_sec is not None else None
                    frames = frames[start:end]
                    if frames.shape[0] == 0:
                        raise ValueError(f'Empty video window in {path}: {start_sec}, {end_sec}')
                    data['pixel_values'] = torch.from_numpy(frames).float().permute(0, 3, 1, 2).contiguous() / 255.
                    data['fps'] = fps
                if label.startswith('<Audio ') or 'audio_label' in reference:
                    if audio is None:
                        raise ValueError(f'No audio stream in {path}')
                    start = round(start_sec * sample_rate)
                    end = round(end_sec * sample_rate) if end_sec is not None else None
                    data['audio_values'] = audio[:, start:end].contiguous()
                    data['audio_sampling_rate'] = sample_rate
            else:
                raise ValueError(f'Unsupported reference label: {label}')
            item['references'].append(data)

        if metadata['ground_truth'] is not None:
            frames, fps, audio, sample_rate = _decode_video_file(osp.join(folder, metadata['ground_truth']))
            item['ground_truth'] = {'pixel_values': torch.from_numpy(frames).float().permute(0, 3, 1, 2).contiguous() / 255., 'fps': fps, 'audio_values': audio, 'audio_sampling_rate': sample_rate}
        return item

    @staticmethod
    def collate_fn(batch):
        return {'records': batch}
