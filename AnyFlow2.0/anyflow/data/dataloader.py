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

from dataclasses import dataclass, replace
from typing import Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, default_collate

from anyflow.data.sampler import DistributedRangedSampler, DistributedResolutionBatchSampler


@dataclass
class BaseDataLoaderConfig:
    global_batch_size: int = 32
    local_batch_size: Optional[int] = None
    num_workers: int = 0
    drop_last: bool = False
    seed: int = 0
    shuffle: bool = False
    prefetch_factor: Optional[int] = None
    persistent_workers: bool = False
    shuffle_chunk_size: Optional[int] = None
    resolution_buckets: bool = False


class BaseDataLoader:
    def __init__(self, dataset, dataloader_cfg):
        self.cfg = replace(BaseDataLoaderConfig(), **dataloader_cfg)

        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0

        if self.cfg.global_batch_size % self.world_size != 0:
            raise ValueError(
                f'global_batch_size ({self.cfg.global_batch_size}) must be divisible by data_parallel_world_size ({self.world_size})'
            )
        self.cfg.local_batch_size = self.cfg.global_batch_size // self.world_size

        self.dataset = dataset
        self.sampler = self.build_sampler()
        self.data_loader = self.build_data_loader()

        self.data_loader_iter = iter(self.data_loader)

    def build_sampler(self):
        if self.cfg.resolution_buckets:
            if not self.cfg.drop_last or self.cfg.shuffle_chunk_size is not None:
                raise ValueError('Resolution buckets require drop_last=True and no shuffle_chunk_size.')
            return DistributedResolutionBatchSampler(
                self.dataset, self.cfg.global_batch_size, self.world_size, self.rank,
                shuffle=self.cfg.shuffle, seed=self.cfg.seed)
        sampler = DistributedRangedSampler(
            self.dataset,
            self.world_size,
            self.rank,
            shuffle=self.cfg.shuffle,
            seed=self.cfg.seed,
            drop_last=self.cfg.drop_last,
            shuffle_chunk_size=self.cfg.shuffle_chunk_size,
        )
        return sampler

    def collate_fn(self, batch):
        if hasattr(self.dataset, 'collate_fn'):
            return self.dataset.collate_fn(batch)
        else:
            return default_collate(batch)

    def build_data_loader(self):
        generator = torch.Generator()
        generator.manual_seed(self.cfg.seed)
        if self.cfg.resolution_buckets:
            batch_kwargs = dict(batch_sampler=self.sampler)
        else:
            batch_kwargs = dict(batch_size=self.cfg.local_batch_size, sampler=self.sampler, drop_last=self.cfg.drop_last)
        return DataLoader(
            dataset=self.dataset,
            **batch_kwargs,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            collate_fn=self.collate_fn,
            generator=generator,
            prefetch_factor=self.cfg.prefetch_factor,
            persistent_workers=self.cfg.persistent_workers,
        )

    def set_state(self, epoch: int, batch_index: int) -> None:
        self.sampler.set_epoch(epoch)
        self.sampler.set_iter_index(batch_index * self.cfg.local_batch_size)
        self.data_loader_iter = iter(self.data_loader)

    def get_next_batch(self):
        try:
            batch = next(self.data_loader_iter)
        except StopIteration:
            self.sampler.set_epoch(self.sampler.epoch + 1)
            self.data_loader_iter = iter(self.data_loader)
            batch = next(self.data_loader_iter)
        return batch
