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

from torch.utils.data import Dataset

from anyflow.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class TextPromptDataset(Dataset):

    def __init__(self, prompt_path, caption_key='wan21_captions'):
        self.sizes = None
        with open(prompt_path, encoding='utf-8') as f:
            if str(prompt_path).endswith('.json'):
                records = list(json.load(f).values())
                self.prompts = [record[caption_key] for record in records]
                if records and 'height' in records[0] and 'width' in records[0]:
                    self.sizes = [(record['height'], record['width']) for record in records]
            else:
                self.prompts = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, index):
        item = {'prompts': self.prompts[index]}
        if self.sizes is not None:
            item['height'], item['width'] = self.sizes[index]
        return item

    def get_resolution_buckets(self):
        buckets = {}
        for index, size in enumerate(self.sizes):
            buckets.setdefault(size, []).append(index)
        return buckets
