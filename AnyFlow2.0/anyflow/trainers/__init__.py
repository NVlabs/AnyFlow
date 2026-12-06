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

import importlib
from os import path as osp

from anyflow.utils.logger_util import scandir
from anyflow.utils.registry import TRAINER_REGISTRY

__all__ = ['build_trainer']

# Import trainer modules to register their classes.
trainer_folder = osp.dirname(osp.abspath(__file__))
trainer_filenames = [osp.splitext(v)[0].replace(osp.sep, '.') for v in scandir(trainer_folder, suffix='.py', recursive=True)
                     if osp.basename(v).startswith('trainer_')]
_trainer_modules = [importlib.import_module(f'anyflow.trainers.{file_name}') for file_name in trainer_filenames]


def build_trainer(trainer_type):
    """Return the registered trainer class for trainer_type."""
    trainer = TRAINER_REGISTRY.get(trainer_type)
    return trainer
