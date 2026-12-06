import json
from typing import Any

from diffusers.configuration_utils import ConfigMixin, register_to_config
from torch.utils.data import Dataset

from anyflow.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class VABenchT2VADataset(Dataset, ConfigMixin):

    config_name = 'vabench_t2va_dataset_config.json'

    @register_to_config
    def __init__(
        self,
        prompt_path: str = 'assets/benchmark/vabench/vabench_full_info.json',
    ):
        super().__init__()
        with open(prompt_path, 'r', encoding='utf-8') as json_file:
            prompts = json.load(json_file)

        self.samples = []
        for item in prompts:
            sample = dict(item)
            seeds = sample.pop('seeds')
            for seed in seeds:
                self.samples.append(dict(sample, seed=seed, name=f"{item['benchmark']}/{seed}"))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index]
