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
from anyflow.utils.registry import PIPELINE_REGISTRY

__all__ = ['build_pipeline']

# Import pipeline modules to register their classes.
pipeline_folder = osp.dirname(osp.abspath(__file__))
pipeline_filenames = [osp.splitext(v)[0].replace(osp.sep, '.') for v in scandir(pipeline_folder, suffix='.py', recursive=True) if osp.basename(v).startswith('pipeline_')]
_pipeline_modules = [importlib.import_module(f'anyflow.pipelines.{file_name}') for file_name in pipeline_filenames]


def build_pipeline(pipeline_type):
    """Return the registered pipeline class for pipeline_type."""

    pipeline = PIPELINE_REGISTRY.get(pipeline_type)
    return pipeline
