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

import os

os.environ['VBENCH2_CACHE_DIR'] = 'experiments/pretrained_models/vbench2'


class VBench2Evaluator:
    DIMENSIONS = [
        'Human_Anatomy', 'Human_Identity', 'Human_Clothes', 'Diversity',
        'Composition', 'Dynamic_Spatial_Relationship', 'Dynamic_Attribute',
        'Motion_Order_Understanding', 'Human_Interaction', 'Complex_Landscape',
        'Complex_Plot', 'Camera_Motion', 'Motion_Rationality',
        'Instance_Preservation', 'Mechanics', 'Thermotics', 'Material',
        'Multi-View_Consistency',
    ]

    CATEGORY_DIMENSIONS = {
        'Creativity': ('Composition', 'Diversity'),
        'Commonsense': ('Motion_Rationality', 'Instance_Preservation'),
        'Controllability': (
            'Camera_Motion', 'Complex_Landscape', 'Complex_Plot',
            'Dynamic_Attribute', 'Dynamic_Spatial_Relationship',
            'Human_Interaction', 'Motion_Order_Understanding',
        ),
        'Human Fidelity': ('Human_Anatomy', 'Human_Clothes', 'Human_Identity'),
        'Physics': ('Material', 'Mechanics', 'Multi-View_Consistency', 'Thermotics'),
    }

    def __init__(self, save_root_dir, device):
        import vbench2  # noqa: E402

        self.vbench_info_dir = f'{save_root_dir}/vbench2_info'
        full_info_path = os.path.join(
            os.path.dirname(vbench2.__file__), 'VBench2_full_info.json'
        )
        self.evaluator = vbench2.VBench2(
            device,
            full_info_path,
            self.vbench_info_dir,
        )

    def evaluate(self, result_dir):
        # Every rank must enter VBench2 so its barriers stay in the same order.
        # VBench2 handles completed per-dimension results internally.
        results = self.evaluator.evaluate(
            videos_path=f'{result_dir}/samples',
            name='all_dimensions',
            dimension_list=self.DIMENSIONS,
            local=True,
        )

        eval_info_dict = {
            dimension: self._score(results[dimension])
            for dimension in self.DIMENSIONS
        }
        for category, dimensions in self.CATEGORY_DIMENSIONS.items():
            eval_info_dict[category] = (
                sum(eval_info_dict[dimension] for dimension in dimensions) / len(dimensions)
            )
        eval_info_dict['total_score'] = (
            sum(eval_info_dict[category] for category in self.CATEGORY_DIMENSIONS)
            / len(self.CATEGORY_DIMENSIONS)
        )
        return eval_info_dict

    def _score(self, result):
        if isinstance(result, (list, tuple)):
            return result[0]
        return result
