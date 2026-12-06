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
from dataclasses import dataclass

from omegaconf import MISSING, OmegaConf

from slurm.base import SlurmBase, SlurmBaseConfig


@dataclass
class SlurmEvalMetricsConfig(SlurmBaseConfig):
    benchmark_name: str = MISSING
    save_root_dir: str = MISSING
    eval_env: str = MISSING

    job_name: str = 'far-eval'
    entrance: str = 'anyflow.metrics.run_eval'
    first_task_id: int = 1
    num_array_tasks: int = 1
    max_running_tasks: int = 1
    only_generate_script: bool = False


class SlurmEvalMetrics(SlurmBase):
    def __init__(self, cfg: SlurmEvalMetricsConfig):
        cfg.run_dir = cfg.save_root_dir
        cfg.environment_dir = os.path.join(cfg.eval_env, 'bin')
        super().__init__(cfg)
        self.cfg: SlurmEvalMetricsConfig

    def generate_run_dir(self) -> str:
        return self.cfg.save_root_dir

    def generate_bash_script_path(self) -> str:
        return os.path.join(self.run_dir, 'run_eval.sh')

    def generate_bash_script(self):
        script = self.generate_header()
        script += (
            f'-m {self.cfg.entrance} '
            f'config_path={self.config_path} '
            f'benchmark_name={self.cfg.benchmark_name} '
            f'save_root_dir={self.cfg.save_root_dir}\n'
        )
        script += self.generate_footer()
        return script

    def launch(self):
        print(f'run_dir: {self.run_dir}')
        os.makedirs(self.run_dir, exist_ok=True)

        with open(self.generate_bash_script_path(), 'w') as f:
            f.write(self.generate_bash_script())
        os.chmod(self.generate_bash_script_path(), 0o775)

        cmd = f'sbatch {self.generate_bash_script_path()}'
        if self.cfg.only_generate_script:
            print(cmd)
        else:
            if os.system(cmd) == 0:
                with open(os.path.join(self.run_dir, 'eval_job.json'), 'w') as f:
                    f.write('{"submitted": true}')


def write_eval_script(cfg, benchmark_name, save_root_dir, eval_env):
    launcher_cfg = SlurmEvalMetricsConfig(
        account=os.environ.get('SLURM_JOB_ACCOUNT'),
        partition=os.environ.get('SLURM_JOB_PARTITION') or 'batch',
        num_nodes=int(os.environ.get('SLURM_JOB_NUM_NODES') or os.environ.get('SLURM_NNODES') or 1),
        gpus_per_node=int(os.environ.get('LOCAL_WORLD_SIZE') or os.environ.get('SLURM_GPUS_ON_NODE') or 1),
        exclusive=True,
        config_path=cfg['config_path'],
        benchmark_name=benchmark_name,
        save_root_dir=os.path.abspath(save_root_dir),
        eval_env=eval_env,
        job_name=f'far-eval-{benchmark_name}',
        only_generate_script=False,
    )
    launcher = SlurmEvalMetrics(launcher_cfg)
    launcher.launch()
    return launcher.generate_bash_script_path()


def main():
    cfg: SlurmEvalMetricsConfig = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(SlurmEvalMetricsConfig), OmegaConf.from_cli())
    )
    launcher = SlurmEvalMetrics(cfg)
    launcher.launch()


if __name__ == '__main__':
    main()
