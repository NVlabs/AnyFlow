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
import sys
from dataclasses import dataclass
from typing import Optional

import yaml
from omegaconf import MISSING, OmegaConf


@dataclass
class SlurmBaseConfig:
    # Leave unset to use the Slurm site defaults.
    account: Optional[str] = None
    partition: Optional[str] = None
    qos: Optional[str] = None
    num_nodes: int = 1
    job_name: str = 'far-trainer'
    gpus_per_node: int = 8
    exclusive: bool = True
    cpus_per_task: Optional[int] = None
    mem_per_cpu: Optional[str] = None
    container_image: Optional[str] = None
    container_mounts: Optional[str] = None
    container_mount_home: bool = False

    pre_cmd: Optional[str] = None
    environment_dir: Optional[str] = None

    first_task_id: int = 1
    num_array_tasks: int = 20
    max_running_tasks: int = 1

    run_dir: Optional[str] = None

    interactive: bool = False
    only_generate_script: bool = True

    entrance: str = 'anyflow.main'
    config_path: str = MISSING


class SlurmBase:
    def __init__(self, cfg: SlurmBaseConfig):
        self.cfg = cfg

        self.project_dir = os.path.dirname(os.path.dirname(__file__))

        if cfg.environment_dir is not None:
            self.environment_dir = cfg.environment_dir
        else:
            self.environment_dir = os.path.dirname(sys.executable)

        self.run_dir = self.generate_run_dir()
        self.config_path = cfg.config_path
        self.bash_script_path = self.generate_bash_script_path()

    def generate_run_dir(self) -> str:
        config_basename = os.path.splitext(os.path.basename(self.cfg.config_path))[0]
        mode = yaml.safe_load(open(self.cfg.config_path))['mode']

        if mode == 'train':
            return f'experiments/{config_basename}'
        else:
            return f'results/{config_basename}'

    def generate_bash_script_path(self) -> str:
        return f'{self.run_dir}/run_slurm.sh'

    def generate_wall_time(self) -> str:
        return '04:00:00'

    def generate_header(self):
        wall_time = self.generate_wall_time()
        header_length = max(len(self.cfg.account or ''), len(self.cfg.partition or ''), len(wall_time), len(self.cfg.job_name))

        header = (
            f'#!/bin/bash\n'
            f'#SBATCH -t {wall_time: <{header_length}} #wall time limit, hr:min:sec\n'
            f'#SBATCH -N {str(self.cfg.num_nodes): <{header_length}} #number of nodes\n'
            f'#SBATCH -J {self.cfg.job_name: <{header_length}} #job name\n'
            f'#SBATCH --array={self.cfg.first_task_id}-{self.cfg.first_task_id + self.cfg.num_array_tasks - 1}%{self.cfg.max_running_tasks}\n'
            f'#SBATCH --output={self.run_dir}/slurm_out/%A_%a.out\n'
        )

        if self.cfg.account is not None:
            header += f'#SBATCH -A {self.cfg.account}\n'
        if self.cfg.qos is not None:
            header += f'#SBATCH --qos={self.cfg.qos}\n'
        if self.cfg.partition is not None:
            header += f'#SBATCH -p {self.cfg.partition: <{header_length}} #partition\n'

        header += f'#SBATCH --gpus-per-node {self.cfg.gpus_per_node}\n'
        if self.cfg.exclusive:
            header += '#SBATCH --exclusive\n'

        if self.cfg.cpus_per_task is not None:
            header += f'#SBATCH --cpus-per-task {self.cfg.cpus_per_task}\n'
        if self.cfg.mem_per_cpu is not None:
            header += f'#SBATCH --mem-per-cpu {self.cfg.mem_per_cpu}\n'

        header += '\n'
        # Keep multiprocessing temporary files off inherited NFS-backed directories.
        header += 'export TMPDIR=/tmp\nexport TMP=/tmp\nexport TEMP=/tmp\n'

        if self.cfg.num_nodes > 1:
            header += (
                'nodes=( $( scontrol show hostnames $SLURM_JOB_NODELIST ) )\n'
                'nodes_array=($nodes)\n'
                'head_node=${nodes_array[0]}\n'
                'head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address | awk \'{print $1}\')\n'
                '\n'
            )

        header += f'export LOGLEVEL=INFO\n' f'export PATH="{self.environment_dir}:$PATH"\n'
        header += '\n'
        header += 'export TORCHRUN_PORT=$((SLURM_ARRAY_TASK_ID + 38344))\n'

        header += f'cd {self.project_dir}\n' f'\n' f"read -r -d '' cmd <<EOF\n"

        if self.cfg.pre_cmd is not None:
            header += f'{self.cfg.pre_cmd}; \\\n'
        if self.cfg.num_nodes == 1:
            if self.cfg.gpus_per_node == 1:
                header += 'python '
            else:
                header += f'torchrun --nnodes=1 --nproc_per_node={self.cfg.gpus_per_node} --rdzv_endpoint localhost:$TORCHRUN_PORT \\\n'
        elif self.cfg.num_nodes > 1:
            header += f'torchrun --nnodes={self.cfg.num_nodes} --nproc_per_node={self.cfg.gpus_per_node} --rdzv_id $RANDOM --rdzv_backend c10d --rdzv_endpoint $head_node_ip:$TORCHRUN_PORT \\\n'  # noqa: E501
        else:
            raise ValueError(f'num nodes {self.cfg.num_nodes} is not supported')

        return header

    def generate_footer(self):
        srun_args = ''
        if self.cfg.container_image is not None:
            srun_args += f'--container-image {self.cfg.container_image} '
        if self.cfg.container_mount_home:
            srun_args += '--container-mount-home '
        if self.cfg.container_mounts:
            srun_args += f'--container-mounts {self.cfg.container_mounts} '
        footer = f'EOF\n' f'\n' f'srun {srun_args}bash -c "${{cmd}}"\n'
        return footer

    def generate_bash_script(self):
        header, footer = self.generate_header(), self.generate_footer()
        script = header
        script += f'-m {self.cfg.entrance} config_path={self.config_path}\n'
        script += footer
        return script

    def launch(self):
        print(f'run_dir: {self.run_dir}')
        os.makedirs(self.run_dir, exist_ok=True)

        if self.cfg.interactive:
            print(f'python -m {self.cfg.entrance} yaml={self.yaml_path}')
            print(
                f'torchrun --nnodes=1 --nproc_per_node={self.cfg.gpus_per_node} -m {self.cfg.entrance} yaml={self.yaml_path}'
            )
        else:
            with open(self.bash_script_path, 'w') as f:
                f.write(self.generate_bash_script())
            if self.cfg.only_generate_script:
                print(f'sbatch {self.bash_script_path}')
            else:
                os.system(f'sbatch {self.bash_script_path}')


def main():
    cfg: SlurmBaseConfig = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(SlurmBaseConfig), OmegaConf.from_cli())
    )
    generator = SlurmBase(cfg)
    generator.launch()



if __name__ == '__main__':
    main()


"""
python -m slurm.base
"""
