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
from typing import Any

from diffusers.configuration_utils import ConfigMixin, register_to_config
from torch.utils.data import Dataset

from far.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class VBench2T2VDataset(Dataset, ConfigMixin):

    config_name = 'vbench2_t2v_dataset_config.json'

    @register_to_config
    def __init__(
        self,
        json_path: str = 'assets/benchmark/vbench2/vbench2_full_info.json',
        base_seed: int = 0,
    ):
        super().__init__()

        with open(json_path, 'r', encoding='utf-8') as json_file:
            meta_data = json.load(json_file)

        self.samples = []
        for row_index, prompt_item in enumerate(meta_data):
            num_samples = 20 if 'Diversity' in prompt_item['dimension'] else 3
            for sample_index in range(num_samples):
                prompt, aug_prompt_en = prompt_item['prompt_en'], prompt_item['aug_prompt_en']
                self.samples.append({
                    'prompt_en': prompt,
                    'aug_prompt_en': aug_prompt_en,
                    'dimension': prompt_item['dimension'],
                    'video_path': f'{prompt[:180]}-{sample_index}.mp4',
                    'seed': base_seed + row_index * 20 + sample_index,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index]
