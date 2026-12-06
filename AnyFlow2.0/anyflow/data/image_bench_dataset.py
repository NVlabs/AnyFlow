"""Fixed official image benchmark prompts, seeds, and output paths."""

import json
import os

from torch.utils.data import Dataset

from anyflow.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class ImageBenchDataset(Dataset):
    def __init__(self, prompt_path, caption_key='prompt', height=1024, width=1024):
        with open(prompt_path, encoding='utf-8') as handle:
            self.records = json.load(handle)
        self.samples = []
        for item in self.records:
            for sample_index, seed in enumerate(item['seeds']):
                self.samples.append(dict(
                    prompt=item[caption_key], seed=seed, height=height, width=width,
                    image_path=os.path.join('samples', item['benchmark'], 'raw_images', f"{item['id']:06d}_{sample_index:02d}.png"),
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return dict(index=index, **self.samples[index])
