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
from anyflow.utils.registry import MODEL_REGISTRY

__all__ = ['build_model', 'set_model_attention_backend']

# Import model modules to register their classes.
model_folder = osp.dirname(osp.abspath(__file__))
model_filenames = [osp.splitext(v)[0].replace(osp.sep, '.') for v in scandir(model_folder, suffix='_model.py', recursive=True)]
_model_modules = [importlib.import_module(f'anyflow.models.{file_name}') for file_name in model_filenames]


def build_model(model_type):
    """Return the registered model class for model_type."""
    model = MODEL_REGISTRY.get(model_type)
    return model


def set_model_attention_backend(model, backend):
    if backend is None:
        return

    attn_backend_aliases = {
        'flash': '_native_flash',
        'cudnn': '_native_cudnn',
    }
    backend = attn_backend_aliases.get(str(backend).lower(), backend)
    model.set_attention_backend(backend)
