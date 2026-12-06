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

from anyflow.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register()
class MiniMaxH3Transformer3DModel:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        try:
            from diffusers import MiniMaxH3Transformer3DModel as DiffusersMiniMaxH3Transformer3DModel
        except ImportError as exc:
            raise ImportError(
                'MiniMax H3 training requires the diffusers MiniMax-H3 integration. '
                'Use the farworld_h3 environment or install the H3 diffusers build.'
            ) from exc

        return DiffusersMiniMaxH3Transformer3DModel.from_pretrained(*args, **kwargs)
