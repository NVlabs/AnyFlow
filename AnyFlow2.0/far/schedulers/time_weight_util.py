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

import math

import torch

def logit_normal_time_weight(t, std=1.0, mean=0.0):
    return torch.exp(-0.5 * ((torch.logit(t) - mean) / std) ** 2) / (std * math.sqrt(2 * math.pi) * t * (1 - t))


def gaussian_time_weight(t):
    y = torch.exp(-2 * (t - 0.5) ** 2) - math.exp(-0.5)
    normalizer = math.sqrt(math.pi / 2) * math.erf(1 / math.sqrt(2)) - math.exp(-0.5)
    return y / normalizer


def waver_time_weight(t, a=1.29):
    low = torch.zeros_like(t)
    high = torch.ones_like(t)
    for _ in range(32):
        mid = (low + high) / 2
        mid_t = 1 - mid - a * (torch.cos(math.pi * mid / 2) ** 2 - 1 + mid)
        low = torch.where(mid_t > t, mid, low)
        high = torch.where(mid_t > t, high, mid)
    x = (low + high) / 2
    return 1.0 / (1 + a - a * math.pi / 2 * torch.sin(math.pi * x)).clamp_min(1e-6)
