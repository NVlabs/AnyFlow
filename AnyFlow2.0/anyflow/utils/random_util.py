"""Independent, reproducible initialization and training random streams."""

from contextlib import contextmanager, nullcontext
import hashlib
import math
import random
from pathlib import Path

import numpy as np
import torch


def derive_seed(seed, *parts):
    value = ':'.join(map(str, (seed, *parts))).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], 'little') % (2 ** 63)


@contextmanager
def seeded_rng(seed, device):
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def initialize_lora(model, seed):
    """Match common adapters independently of module creation order and head size."""
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'lora_A' in name:
                generator = torch.Generator(device=parameter.device).manual_seed(derive_seed(seed, name))
                torch.nn.init.kaiming_uniform_(parameter, a=math.sqrt(5), generator=generator)
            elif 'lora_B' in name:
                parameter.zero_()


class AnyFlow2SeedMixin:
    _rollout_state_attr = '_data_free_rollout_states'

    def _initialize_lora(self, model):
        role = 'fake' if hasattr(self, 'transformer') else 'generator'
        initialize_lora(model, derive_seed(self.config.distill_cfg['seed'], 'initialization', role))

    def _random_stream(self, *parts):
        seed = getattr(self, '_update_seed', None)
        return nullcontext() if seed is None else seeded_rng(derive_seed(seed, *parts), self.config.device)

    def train_step(self, batch, iters=-1, train_generator=True):
        if iters < 0:
            raise ValueError('Reproducible training requires the global iteration number.')
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        role = 'generator' if train_generator else 'fake'
        self._update_seed = derive_seed(self.config.distill_cfg['seed'], 'update', rank, role, iters)
        try:
            with self._random_stream('step'):
                return self._train_step(batch, iters, train_generator)
        finally:
            self._update_seed = None

    def save_rank_rollout_state(self, checkpoint_path):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        torch.save({'states': getattr(self, self._rollout_state_attr), 'indices': self._rollout_step_indices}, Path(checkpoint_path) / f'rollout_rank_{rank}.pt')

    def load_rollout_state(self, checkpoint_path):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        state = torch.load(Path(checkpoint_path) / f'rollout_rank_{rank}.pt', map_location=self.config.device, weights_only=True)
        setattr(self, self._rollout_state_attr, state['states'])
        self._rollout_step_indices = state['indices']
