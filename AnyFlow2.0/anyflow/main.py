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

import gc
import os
import random
import shutil
import time
from copy import deepcopy

import numpy as np
import torch
import torch.distributed as dist
import torch.utils.checkpoint
from omegaconf import OmegaConf
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, get_state_dict, set_state_dict
from transformers import get_constant_schedule_with_warmup

from anyflow.data import build_dataloader
from anyflow.trainers import build_trainer
from anyflow.utils.dist_util import destroy_process_group, dist_barrier, dist_init, is_main_process
from anyflow.utils.logger_util import MessageLogger, dict2str, get_logger, set_path_logger, setup_wandb
from anyflow.utils.lora_util import get_lora_state_dict, is_peft_model
from anyflow.utils.random_util import AnyFlow2SeedMixin
from slurm.eval_metrics import write_eval_script

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True, garbage_collection_threshold:0.8'


class BaseTrainer:

    def __init__(self, cfg):
        self.cfg = cfg

        self.setup_dist_env()
        self.checkpoint_group = dist.new_group(backend='gloo') if cfg.get('train', {}).get('checkpoint_backend') == 'gloo' else None
        self.setup_seed()

        set_path_logger(self.cfg)
        get_logger().info(dict2str(self.cfg))

        if self.cfg['mode'] in ['train', 'eval']:
            self.setup_model()
            self.build_eval_dataloader()

            self.wandb_logger = None
            self.global_step = 'final'

        if self.cfg['mode'] == 'train':
            self.setup_wandb()

            self.setup_ema_model()
            self.build_train_dataloader()

            self.setup_optimizer()
            self.setup_lr_scheduler()

            self.global_step = 0
            self.resume_checkpoint()

            self.msg_logger = MessageLogger(self.cfg, self.global_step)

    def evaluate(self, compute_metric=True):
        """Evaluate the model on validation and sample datasets."""
        if self.sample_dataloader is not None:
            self.train_pipeline.sample(self.sample_dataloader, self.cfg, global_step=self.global_step)

        if self.i2v_sample_dataloader is not None:
            self.train_pipeline.sample(self.i2v_sample_dataloader, self.cfg, global_step=self.global_step)

        if self.v2v_sample_dataloader is not None:
            self.train_pipeline.sample(self.v2v_sample_dataloader, self.cfg, global_step=self.global_step)

        dist_barrier()
        torch.cuda.empty_cache()
        gc.collect()
        dist_barrier()

        if compute_metric and len(self.val_dataloaders) != 0:
            for benchmark_name, val_dataloader in self.val_dataloaders.items():
                for num_inference_steps in self.cfg['val']['eval_cfg']['num_inference_steps']:
                    save_root_dir = os.path.join(
                        self.cfg['path']['visualization'], benchmark_name, f'iter_{self.global_step}', f'sample_step_{num_inference_steps}'
                    )
                    get_logger().info(f'Begin generating {len(val_dataloader.dataset)} evaluation samples for {benchmark_name} with {num_inference_steps} steps')
                    self.train_pipeline.validate(val_dataloader, self.cfg, num_inference_steps, save_root_dir)
                    dist_barrier()

                    if is_main_process():
                        if os.path.exists(os.path.join(save_root_dir, 'eval_results.json')) or os.path.exists(os.path.join(save_root_dir, 'eval_job.json')):
                            get_logger().info(f'Skip external evaluation for {benchmark_name}; eval_results.json or eval_job.json already exists in {save_root_dir}.')
                        elif self.cfg['val']['eval_cfg'][benchmark_name].get('env'):
                            script_path = write_eval_script(
                                self.cfg, benchmark_name, save_root_dir, eval_env=self.cfg['val']['eval_cfg'][benchmark_name]['env']
                            )
                            get_logger().info(f"Wrote and submitted external evaluation script for {benchmark_name}: {script_path}.")
                        else:
                            get_logger().info(f'Benchmark samples saved to {save_root_dir}. Run scoring separately with torchrun -m anyflow.metrics.run_eval config_path={self.cfg["config_path"]} benchmark_name={benchmark_name} save_root_dir={save_root_dir}')

                    dist_barrier()
                    torch.cuda.empty_cache()
                    gc.collect()
                    dist_barrier()

    def train(self):
        """Train the model."""
        get_logger().info('***** Running training *****')
        get_logger().info(f'  Num examples = {len(self.train_dataloader.dataset)}')
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        get_logger().info(f'  World size = {world_size}')
        get_logger().info(f'  Total train batch size (with parallel, distributed) = {self.train_dataloader.cfg.global_batch_size}')
        get_logger().info(f"  Total optimization steps = {self.cfg['train']['total_iter']}")

        self.init_train_dataloader()
        train_fake = getattr(self.train_pipeline, 'train_fake', True)

        while self.global_step <= self.cfg['train']['total_iter']:

            if self.global_step != 0 and self.global_step % self.cfg['logger']['save_eval_checkpoint_freq'] == 0:
                self.save_checkpoint(f'step_{self.global_step}', only_model_state_dict=True)

            if self.global_step % self.cfg['val']['sample_freq'] == 0 and not (self.global_step == 0 and self.cfg['val'].get('skip_first_eval', False)):
                if self.global_step % self.cfg['val']['eval_freq'] == 0 and self.global_step != 0:
                    compute_metric = True
                else:
                    compute_metric = False
                self.evaluate(compute_metric)

            if self.global_step == self.cfg['train']['total_iter']:
                break

            log_dict = {}

            step_begin_time = time.time()

            """Start of an iteration"""
            discriminator_update_ratio = self.cfg['train'].get('discriminator_update_ratio', 1)
            train_generator = self.global_step % discriminator_update_ratio == 0

            if train_generator:
                batch = self.train_dataloader.get_next_batch()
                self.optimizer_g.zero_grad(set_to_none=True)

                g_loss_dict = self.train_pipeline.train_step(batch, iters=self.global_step, train_generator=True)
                if 'max_grad_norm' in self.cfg['train']:
                    generator_grad_norm = torch.nn.utils.clip_grad_norm_(self.train_pipeline.transformer.parameters(), max_norm=self.cfg['train']['max_grad_norm']).item()  # noqa: E501
                    g_loss_dict['generator_grad_norm'] = generator_grad_norm

                self.optimizer_g.step()
                self.lr_scheduler_g.step()

                if self.cfg['train'].get('ema_decay'):
                    self.train_pipeline.ema.step(self.train_pipeline.transformer, step=self.global_step // discriminator_update_ratio)
            else:
                g_loss_dict = {}

            if hasattr(self, 'optimizer_d'):
                batch = self.train_dataloader.get_next_batch()
                if train_fake:
                    self.optimizer_d.zero_grad(set_to_none=True)
                    d_loss_dict = self.train_pipeline.train_step(batch, iters=self.global_step, train_generator=False)
                    if 'max_grad_norm' in self.cfg['train']:
                        discriminator_grad_norm = torch.nn.utils.clip_grad_norm_(self.train_pipeline.discriminator.parameters(), max_norm=self.cfg['train']['max_grad_norm']).item()  # noqa: E501
                        d_loss_dict['discriminator_grad_norm'] = discriminator_grad_norm
                    self.optimizer_d.step()
                    self.lr_scheduler_d.step()
                else:
                    d_loss_dict = {}

            """End of an iteration"""

            step_end_time = time.time()
            log_dict['step_time'] = step_end_time - step_begin_time

            if self.global_step % self.cfg['logger']['print_freq'] == 0:
                log_dict.update({'iter': self.global_step})
                log_dict.update({'lrs_g': self.lr_scheduler_g.get_last_lr()[0]})
                log_dict.update(g_loss_dict)

                if hasattr(self, 'optimizer_d'):
                    log_dict.update({'lrs_d': self.lr_scheduler_d.get_last_lr()[0]})
                    log_dict.update(d_loss_dict)

                self.msg_logger(log_dict)

                if is_main_process() and self.wandb_logger:
                    wandb_log_dict = {f'train/{k}': v for k, v in log_dict.items()}
                    self.wandb_logger.log(wandb_log_dict, step=self.global_step, commit=True)

            self.global_step += 1

            if self.global_step % self.cfg['logger']['save_checkpoint_freq'] == 0:
                self.save_checkpoint('checkpoint')

            if self.global_step % self.cfg['logger'].get('clean_cache_freq', 100) == 0:
                self.free_memory()

    def setup_optimizer(self):
        """Setup the optimizer."""
        optim_g_type = self.cfg['train']['optim_g'].pop('type')

        if optim_g_type == 'AdamW':
            self.optimizer_g = torch.optim.AdamW(
                [param for param in self.train_pipeline.transformer.parameters() if param.requires_grad],
                **self.cfg['train']['optim_g']
            )
        else:
            raise ValueError(f'Unsupported optimizer type: {optim_g_type}')

        if 'optim_d' in self.cfg['train']:
            optim_d_type = self.cfg['train']['optim_d'].pop('type')

            if optim_d_type == 'AdamW':
                self.optimizer_d = torch.optim.AdamW(
                    [param for param in self.train_pipeline.discriminator.parameters() if param.requires_grad],
                    **self.cfg['train']['optim_d']
                )
            else:
                raise ValueError(f'Unsupported optimizer type: {optim_d_type}')

    def setup_lr_scheduler(self):
        """Setup the learning rate scheduler."""
        num_warmup_steps = self.cfg['train']['warmup_iter']

        if self.cfg['train']['lr_scheduler'] == 'constant_with_warmup':
            self.lr_scheduler_g = get_constant_schedule_with_warmup(
                optimizer=self.optimizer_g,
                num_warmup_steps=num_warmup_steps,
            )
            if hasattr(self, 'optimizer_d'):
                self.lr_scheduler_d = get_constant_schedule_with_warmup(
                    optimizer=self.optimizer_d,
                    num_warmup_steps=num_warmup_steps,
                )
        else:
            raise NotImplementedError

    def build_train_dataloader(self):
        """Build the training dataloader."""
        trainset_cfg = self.cfg['datasets']['train']
        trainset_cfg['dataloader_cfg']['seed'] = self.cfg['manual_seed']
        self.train_dataloader = build_dataloader(trainset_cfg)

    def build_eval_dataloader(self):
        """Build the evaluation and sample dataloaders."""
        eval_dataloader_cfg = {'global_batch_size': dist.get_world_size() if dist.is_initialized() else 1}

        self.val_dataloaders = {}
        for valset_name, valset_cfg in self.cfg['datasets'].items():
            if not valset_name.startswith('val'):
                continue
            valset_cfg = deepcopy(valset_cfg)
            valset_cfg['dataloader_cfg'] = eval_dataloader_cfg.copy()
            self.val_dataloaders[valset_name] = build_dataloader(valset_cfg).data_loader

        if self.cfg['datasets'].get('sample'):
            sampleset_cfg = deepcopy(self.cfg['datasets']['sample'])
            sampleset_cfg['dataloader_cfg'] = eval_dataloader_cfg.copy()
            self.sample_dataloader = build_dataloader(sampleset_cfg).data_loader
        else:
            self.sample_dataloader = None

        if self.cfg['datasets'].get('sample_i2v'):
            i2v_sampleset_cfg = deepcopy(self.cfg['datasets']['sample_i2v'])
            i2v_sampleset_cfg['dataloader_cfg'] = eval_dataloader_cfg.copy()
            self.i2v_sample_dataloader = build_dataloader(i2v_sampleset_cfg).data_loader
        else:
            self.i2v_sample_dataloader = None

        if self.cfg['datasets'].get('sample_v2v'):
            v2v_sampleset_cfg = deepcopy(self.cfg['datasets']['sample_v2v'])
            v2v_sampleset_cfg['dataloader_cfg'] = eval_dataloader_cfg.copy()
            self.v2v_sample_dataloader = build_dataloader(v2v_sampleset_cfg).data_loader
        else:
            self.v2v_sample_dataloader = None

    def init_train_dataloader(self):
        data_loader_length = len(self.train_dataloader.data_loader)
        get_logger().info(f'Data_loader_length: {data_loader_length}')
        ratio = self.cfg['train'].get('discriminator_update_ratio', 1)
        # G and fake each consume a batch when their optimizer runs.
        g_batches = (self.global_step + ratio - 1) // ratio
        d_batches = self.global_step if hasattr(self, 'optimizer_d') else 0
        epoch, batch_iter = divmod(g_batches + d_batches, data_loader_length)

        self.train_dataloader.set_state(epoch, batch_iter)
        get_logger().info(f'Init dataloader at epoch: {epoch}, batch_iter {batch_iter}')

    def setup_wandb(self):
        """Setup Weights & Biases logging."""
        if is_main_process() and self.cfg['logger'].get('use_wandb', False):
            self.wandb_logger = setup_wandb(name=self.cfg['name'], save_dir=self.cfg['path']['log'])
        else:
            self.wandb_logger = None

    def setup_model(self):
        """Setup the model."""
        trainer_class = build_trainer(self.cfg['train']['train_pipeline'])
        if issubclass(trainer_class, AnyFlow2SeedMixin):
            self.cfg['models']['distill_cfg']['seed'] = self.cfg['manual_seed']
        self.train_pipeline = trainer_class(
            **self.cfg['models'], device=self.device, dtype=self.dtype, cpu_offload=self.cfg['train'].get('cpu_offload', False))

    def setup_ema_model(self):
        """Setup the EMA model (if applicable)."""
        if self.cfg['train'].get('ema_decay'):
            self.train_pipeline.set_ema_model(
                decay=self.cfg['train']['ema_decay'],
                warmup_step=self.cfg['train'].get('ema_warmup_step', 0),
                decay_type=self.cfg['train'].get('ema_type', 'fixed'),
                cpu_offload=self.cfg['train'].get('cpu_offload', False),
            )

    def setup_dist_env(self):
        """Initialize the distributed environment."""
        dist_init()

        # Set deterministic and benchmark flags for CUDA
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        self.dtype = torch.bfloat16 if self.cfg['mixed_precision'] else torch.float32
        self.device = torch.device('cuda', torch.cuda.current_device())

        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

    def setup_seed(self) -> None:
        """Set the random seeds for reproducibility."""
        seed = (dist.get_rank() if dist.is_initialized() else 0) + self.cfg['manual_seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    def get_random_states(self):
        """Return the random states for reproducibility."""
        random_state = random.getstate()
        numpy_random_state = np.random.get_state()
        numpy_random_state = (
            numpy_random_state[0],
            numpy_random_state[1].tolist(),
            numpy_random_state[2],
            numpy_random_state[3],
            numpy_random_state[4],
        )
        torch_rng_state = torch.get_rng_state()
        torch_cuda_rng_state = torch.cuda.get_rng_state()

        random_states_single_rank = {
            'random_state': random_state,
            'numpy_random_state': numpy_random_state,
            'torch_rng_state': torch_rng_state,
            'torch_cuda_rng_state': torch_cuda_rng_state
        }

        random_states = {f'rank_{self.rank}': random_states_single_rank}
        return random_states

    def set_random_states(self, random_states):
        """Restore the random states from a previous checkpoint."""
        random_states_single_rank = random_states[f'rank_{self.rank}']
        random.setstate(random_states_single_rank['random_state'])
        np.random.set_state(random_states_single_rank['numpy_random_state'])
        torch.set_rng_state(random_states_single_rank['torch_rng_state'])
        torch.cuda.set_rng_state(random_states_single_rank['torch_cuda_rng_state'])

    def get_train_state(self, only_model_state_dict: bool = False):
        """Return the current training state, optionally including only the model state."""
        train_states = {}

        train_states['global_step'] = self.global_step
        train_states['world_size'] = self.world_size
        state_dict_kwargs = {'options': StateDictOptions(cpu_offload=True)} if self.cfg['train'].get('cpu_offload', False) else {}

        if self.cfg['train'].get('ema_decay'):
            if only_model_state_dict:
                if is_peft_model(self.train_pipeline.transformer):
                    train_states['ema'] = get_lora_state_dict(self.train_pipeline.transformer, 'ema', self.train_pipeline.ema)
                else:
                    train_states['ema'] = self.train_pipeline.ema.single_state_dict(self.train_pipeline.transformer)
            else:
                train_states['ema'] = self.train_pipeline.ema.state_dict()

        if only_model_state_dict:
            if is_peft_model(self.train_pipeline.transformer):
                train_states['model_state_dict_g'] = get_lora_state_dict(self.train_pipeline.transformer, 'model')
            else:
                train_states['model_state_dict_g'] = get_model_state_dict(self.train_pipeline.transformer, **state_dict_kwargs)
            return train_states

        train_states['model_state_dict_g'], train_states['optimizer_state_dict_g'] = get_state_dict(
            self.train_pipeline.transformer, self.optimizer_g, **state_dict_kwargs)
        train_states['lr_scheduler_g'] = self.lr_scheduler_g.state_dict()

        if hasattr(self, 'optimizer_d'):
            train_states['model_state_dict_d'], train_states['optimizer_state_dict_d'] = get_state_dict(
                self.train_pipeline.discriminator, self.optimizer_d, **state_dict_kwargs)
            train_states['lr_scheduler_d'] = self.lr_scheduler_d.state_dict()

        train_states['random_states'] = self.get_random_states()

        return train_states

    def resume_checkpoint(self):
        """Resume training from the last checkpoint, if available."""
        if self.cfg['path'].get('pretrain_network', None):
            load_path = self.cfg['path'].get('pretrain_network')
        else:
            load_path = self.cfg['path']['models']

        checkpoint_path = os.path.join(load_path, 'checkpoint')
        pending_checkpoint_path = checkpoint_path + '_'
        if is_main_process() and os.path.isfile(os.path.join(pending_checkpoint_path, '.complete')):
            shutil.rmtree(checkpoint_path, ignore_errors=True)
            os.replace(pending_checkpoint_path, checkpoint_path)
        dist_barrier()
        if os.path.exists(checkpoint_path):
            get_logger().info(f'Resuming from checkpoint {checkpoint_path}')

            train_states = self.get_train_state()
            torch.distributed.checkpoint.load(train_states, checkpoint_id=checkpoint_path, process_group=self.checkpoint_group)

            self.global_step = train_states['global_step']

            set_state_dict(
                self.train_pipeline.transformer,
                self.optimizer_g,
                model_state_dict=train_states['model_state_dict_g'],
                optim_state_dict=train_states['optimizer_state_dict_g'],
                options=StateDictOptions(strict=True),
            )

            if hasattr(self, 'optimizer_d'):
                set_state_dict(
                    self.train_pipeline.discriminator,
                    self.optimizer_d,
                    model_state_dict=train_states['model_state_dict_d'],
                    optim_state_dict=train_states['optimizer_state_dict_d'],
                    options=StateDictOptions(strict=True),
                )

            get_logger().info('Loaded model and optimizer.')

            if self.cfg['train'].get('ema_decay'):
                self.train_pipeline.ema.load_state_dict(train_states['ema'])
                get_logger().info('Loaded EMA states.')

            self.lr_scheduler_g.load_state_dict(train_states['lr_scheduler_g'])
            if hasattr(self, 'optimizer_d'):
                self.lr_scheduler_d.load_state_dict(train_states['lr_scheduler_d'])
            get_logger().info('Loaded LR scheduler states.')

            if hasattr(self.train_pipeline, 'load_rollout_state'):
                self.train_pipeline.load_rollout_state(checkpoint_path)

            if self.world_size == train_states['world_size']:
                self.set_random_states(train_states['random_states'])
                get_logger().info('Loaded random states.')
            else:
                get_logger().info(
                    f"Warning: failed to load random states. Current dist_size: {self.world_size}. Loaded dist_size: {train_states['world_size']}"
                )
            dist_barrier()
        else:
            get_logger().info('Checkpoint does not exist. Starting a new training run.')

    def save_checkpoint(self, model_name, only_model_state_dict=False):
        """Save the current training checkpoint."""
        train_states = self.get_train_state(only_model_state_dict=only_model_state_dict)
        output_dir = self.cfg['path']['models']

        dist_barrier()
        torch.cuda.empty_cache()
        gc.collect()
        dist_barrier()

        if model_name == 'checkpoint':
            assert not only_model_state_dict, 'training ckpt should save with only_model_state_dict=False'
            save_path_ = os.path.join(output_dir, 'checkpoint_')
            save_path = os.path.join(output_dir, 'checkpoint')

            if is_main_process():
                shutil.rmtree(save_path_, ignore_errors=True)
            dist_barrier()

            torch.distributed.checkpoint.save(train_states, checkpoint_id=save_path_, process_group=self.checkpoint_group)
            if hasattr(self.train_pipeline, 'save_rank_rollout_state'):
                self.train_pipeline.save_rank_rollout_state(save_path_)
            dist_barrier()

            if is_main_process():
                # Allow resume to finish the replacement if this process is interrupted.
                with open(os.path.join(save_path_, '.complete'), 'w'):
                    pass
                shutil.rmtree(save_path, ignore_errors=True)
                shutil.move(save_path_, save_path)

            dist_barrier()
            get_logger().info(f'Saved state to {save_path}')
        else:
            assert only_model_state_dict, 'evaluation ckpt should save with only_model_state_dict=True'
            dist_barrier()
            if is_peft_model(self.train_pipeline.transformer):
                legacy_save_path = os.path.join(output_dir, f'{model_name}')
                save_path = os.path.join(output_dir, f'{model_name}_lora_dcp')
                lora_save_path = os.path.join(output_dir, f'{model_name}_lora.pt')
                tmp_lora_save_path = lora_save_path + '.tmp'
                if is_main_process():
                    shutil.rmtree(legacy_save_path, ignore_errors=True)
                    shutil.rmtree(save_path, ignore_errors=True)
                    for path in (legacy_save_path + '.pt', lora_save_path, tmp_lora_save_path):
                        if os.path.exists(path):
                            os.remove(path)
                dist_barrier()
                torch.distributed.checkpoint.save(train_states, checkpoint_id=save_path, process_group=self.checkpoint_group)
                dist_barrier()
                del train_states
                self.free_memory()
                if is_main_process():
                    dcp_to_torch_save(save_path, tmp_lora_save_path)
                    os.replace(tmp_lora_save_path, lora_save_path)
                    shutil.rmtree(save_path, ignore_errors=True)
                dist_barrier()
                get_logger().info(f'Saved LoRA state to {lora_save_path}')
                return
            else:
                save_path = os.path.join(output_dir, f'{model_name}')
                torch.distributed.checkpoint.save(train_states, checkpoint_id=save_path, process_group=self.checkpoint_group)
                dist_barrier()
                if is_main_process():
                    dcp_to_torch_save(save_path, save_path + '.pt')
                    shutil.rmtree(save_path, ignore_errors=True)
                dist_barrier()

        del train_states
        self.free_memory()

    def free_memory(self):
        dist_barrier()
        torch.cuda.empty_cache()
        gc.collect()
        dist_barrier()

    def __del__(self):
        destroy_process_group()


if __name__ == '__main__':
    """Load the config and run the trainer."""
    cfg = OmegaConf.merge(
        OmegaConf.load(OmegaConf.from_cli().config_path),
        OmegaConf.from_cli()
    )
    cfg = OmegaConf.to_container(cfg, resolve=True)

    if cfg['mode'] == 'train':
        BaseTrainer(cfg).train()
    else:
        BaseTrainer(cfg).evaluate()
