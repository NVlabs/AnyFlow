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

CONFIG_PATH="options/test/anyflow2_wan/test_wan14b_480p_anyflow2_datafree_lr5e-5_1k_b16.yml"


torchrun --nnodes 1 --nproc_per_node=4 --master_port 12345 \
    -m anyflow.main \
    config_path="$CONFIG_PATH"
