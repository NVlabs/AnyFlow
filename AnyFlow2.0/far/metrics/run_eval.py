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

import json
import os

import torch
from omegaconf import OmegaConf

from far.metrics.image_bench import ImageBenchEvaluator
from far.metrics.ref2va_bench import Ref2VABenchEvaluator
from far.metrics.vabench import VABenchEvaluator
from far.metrics.vbench import VBenchEvaluator
from far.metrics.vbench2 import VBench2Evaluator
from far.metrics.vbench_i2v import VBenchI2VEvaluator
from far.utils.dist_util import dist_barrier, dist_init, is_main_process


def main():
    args = OmegaConf.to_container(OmegaConf.from_cli(), resolve=True)
    cfg = OmegaConf.to_container(OmegaConf.load(args['config_path']), resolve=True)
    print(f'[run_eval] before dist_init rank={os.environ.get("RANK", "?")} local_rank={os.environ.get("LOCAL_RANK", "?")}', flush=True)
    dist_init()
    print(f'[run_eval] after dist_init rank={os.environ.get("RANK", "?")} local_rank={os.environ.get("LOCAL_RANK", "?")}', flush=True)

    save_root_dir = args['save_root_dir']
    benchmark_name = args['benchmark_name']
    samples_dir = os.path.join(save_root_dir, 'samples')
    if not os.path.isdir(samples_dir):
        raise FileNotFoundError(f'Missing samples directory: {samples_dir}')

    evaluator = build_evaluator(cfg=cfg, benchmark_name=benchmark_name, save_root_dir=save_root_dir, device=torch.device(args.get('device', 'cuda')))
    eval_info_dict = evaluator.evaluate(save_root_dir)
    if is_main_process():
        output_path = os.path.join(save_root_dir, 'eval_results.json')
        with open(output_path, 'w') as fw:
            json.dump(eval_info_dict, fw, indent=4)
        print(f'Evaluation results saved to {output_path}', flush=True)
    dist_barrier()


def build_evaluator(cfg, benchmark_name, save_root_dir, device):
    if benchmark_name == 'val_ref2va_bench':
        dataset = cfg['datasets'][benchmark_name]
        return Ref2VABenchEvaluator(device=device, metadata_path=dataset['prompt_path'], asset_root=dataset['asset_root'])
    if benchmark_name == 'val_image_bench':
        return ImageBenchEvaluator(cfg, device=device)
    if benchmark_name == 'val_vabench':
        return VABenchEvaluator(
            save_root_dir, device=device,
            samples_per_prompt=cfg['datasets'][benchmark_name].get('samples_per_prompt', 5),
        )
    if benchmark_name == 'val_vbench':
        return VBenchEvaluator(save_root_dir, device=device)
    if benchmark_name == 'val_vbench2':
        return VBench2Evaluator(save_root_dir, device=device)
    if benchmark_name == 'val_vbench_i2v':
        resolution = cfg['val']['eval_cfg']['vbench_i2v']['resolution']
        return VBenchI2VEvaluator(save_root_dir, resolution=resolution, device=device)
    raise NotImplementedError(f'Unsupported validation benchmark: {benchmark_name}')


if __name__ == '__main__':
    main()
