from dataclasses import dataclass
from typing import Callable

import torch
import torch.distributed.nn as dist_nn
import torch.nn.functional as F

from far.utils.dist_util import get_dist_rank, get_world_size


@dataclass
class EndpointBatch:
    t: torch.Tensor
    r: torch.Tensor
    is_diffusion: torch.Tensor


def sample_endpoint_pair(batch_size, *, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    t_1 = torch.rand(batch_size, dtype=dtype, device=device)
    t_2 = torch.rand(batch_size, dtype=dtype, device=device)
    return torch.maximum(t_1, t_2), torch.minimum(t_1, t_2)


def apply_diffusion_consistency_rows(
    t: torch.Tensor,
    r: torch.Tensor,
    diffusion_ratio: float,
    consistency_ratio: float,
) -> EndpointBatch:
    batch_size = t.shape[0]
    global_start_idx = get_dist_rank() * batch_size
    total_global_bsz = get_world_size() * batch_size

    n_diffusion = round(diffusion_ratio * total_global_bsz)
    n_consistency = round(consistency_ratio * total_global_bsz)
    is_diffusion = torch.zeros(batch_size, dtype=torch.bool, device=t.device)

    for batch_idx in range(batch_size):
        global_idx = global_start_idx + batch_idx
        if global_idx < n_diffusion:
            r[batch_idx] = t[batch_idx]
            is_diffusion[batch_idx] = True
        elif global_idx < n_diffusion + n_consistency:
            r[batch_idx] = 0

    return EndpointBatch(t=t, r=r, is_diffusion=is_diffusion)


@torch.no_grad()
def central_difference(
    forward_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    sample: torch.Tensor,
    base_velocity: torch.Tensor,
    t: torch.Tensor,
    r: torch.Tensor,
    *,
    eps: float,
    sample_eps_scale: float,
    guidance: float,
) -> torch.Tensor:
    pred_plus = forward_fn(sample + base_velocity * sample_eps_scale, t + eps, r)
    pred_minus = forward_fn(sample - base_velocity * sample_eps_scale, t - eps, r)
    return (pred_plus - pred_minus) / (2 * eps * guidance)


def target_with_derivative(
    base_velocity: torch.Tensor,
    delta_t: torch.Tensor,
    dF_dt: torch.Tensor,
) -> torch.Tensor:
    delta_t = delta_t.view(*delta_t.shape, *([1] * (base_velocity.ndim - delta_t.ndim)))
    return base_velocity - delta_t * dF_dt


def rescale_diffusion_consistency_loss(loss: torch.Tensor, is_diffusion: torch.Tensor) -> torch.Tensor:
    consistency_mask = ~is_diffusion
    if not consistency_mask.any() or not is_diffusion.any():
        return loss

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        global_loss = torch.cat(dist_nn.all_gather(loss), dim=0)
        global_diffusion_mask = torch.cat(dist_nn.all_gather(is_diffusion), dim=0)
        diffusion_mean = global_loss[global_diffusion_mask].mean()
    else:
        diffusion_mean = loss[is_diffusion].mean()

    loss = loss.clone()
    loss[consistency_mask] = loss[consistency_mask] * (diffusion_mean / (loss[consistency_mask] + 1e-5))
    return loss


def tensor_step(sample: torch.Tensor, velocity: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
    delta_t = delta_t.view(*delta_t.shape, *([1] * (sample.ndim - delta_t.ndim)))
    return sample - delta_t * velocity


def dmd_kl_grad(
    pred_fake_video: torch.Tensor,
    pred_real_video: torch.Tensor,
    pred_video: torch.Tensor,
    normalization: bool = True,
) -> torch.Tensor:
    grad = pred_fake_video - pred_real_video
    if normalization:
        normalizer = torch.abs(pred_video - pred_real_video).mean(dim=list(range(1, pred_video.ndim)), keepdim=True)
        grad = grad / normalizer
    return torch.nan_to_num(grad)


def dmd_loss(pred_video: torch.Tensor, grad: torch.Tensor, weight: float) -> torch.Tensor:
    return weight * F.mse_loss(
        pred_video.double(),
        (pred_video.double() - grad.double()).detach(),
        reduction='mean',
    )
