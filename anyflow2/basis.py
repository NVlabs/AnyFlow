"""The AnyFlow 2.0 basis head, as maths alone: no ComfyUI, so it can be checked against the reference.

AnyFlow 2.0 replaces H3's output heads with a bank of triangular bases in the shift's own coordinate. One model
evaluation then returns the velocity averaged over the step's interval instead of at its left end, which is what
lets four steps stand in for the teacher's trajectory.
"""

import torch

NUM_HORIZON_BASIS = 128
SHIFT_VIDEO, SHIFT_AUDIO = 12.0, 3.0
FINAL_STEP_SIZE_SCALE = {"t2va": 0.5, "ref2va": 0.6}


# ------------------------------------------------------------------------------------------------ the bases

def raw_time(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    """The shift's own coordinate, in which the bases are evenly spaced."""
    return sigma / (shift - (shift - 1.0) * sigma)


def coefficients(sigma, sigma_next, shift: float, count: int = NUM_HORIZON_BASIS) -> torch.Tensor:
    """How much each basis head contributes to the velocity over [sigma, sigma_next].

    A point query (an interval of no length) reads the triangular bases where it stands. An interval returns
    their average over it, taken in the shift's coordinate, so the step's own curvature is integrated rather
    than sampled at its left end.
    """
    start = 1.0 - raw_time(sigma.double(), shift)
    end = 1.0 - raw_time(sigma_next.double(), shift)
    start, end = torch.broadcast_tensors(start, end)
    start, end = start.clamp(0, 1), end.clamp(0, 1)
    if count == 1:
        return torch.ones(*start.shape, 1, dtype=torch.float32, device=start.device)

    centers = torch.linspace(0, 1, count, dtype=start.dtype, device=start.device)
    spacing = 1.0 / (count - 1)
    point = (1 - (start[..., None] - centers).abs() / spacing).clamp_min(0)
    k = shift - 1.0

    def integrate(left, right, slope, value):
        length = (right - left).clamp_min(0)
        zl = 1 + k * (1 - left)
        zr = zl - k * length
        mass = shift * length / (zl * zr)
        beta = k * length / zl
        small = beta.abs() < 1e-3
        safe = torch.where(small, torch.full_like(beta, 0.5), beta)
        fraction = (safe + (1 - safe) * torch.log1p(-safe)) / safe.square()
        fraction = torch.where(small, 0.5 + beta / 6 + beta.square() / 12 + beta.pow(3) / 20, fraction)
        return mass * (value + slope * length * fraction)

    left, right = torch.maximum(start[..., None], centers - spacing), torch.minimum(end[..., None], centers)
    rising = integrate(left, right, 1 / spacing, 1 + (left - centers) / spacing)
    left, right = torch.maximum(start[..., None], centers), torch.minimum(end[..., None], centers + spacing)
    falling = integrate(left, right, -1 / spacing, 1 - (left - centers) / spacing)
    delta = shift * (end - start) / ((1 + k * (1 - start)) * (1 + k * (1 - end)))
    average = (rising + falling) / torch.where(delta == 0, torch.ones_like(delta), delta)[..., None]
    return torch.where(((end - start).abs() < 1e-6)[..., None], point, average).float()


def head_delta(lora_a: torch.Tensor, lora_b: torch.Tensor, coeff: torch.Tensor, out_features: int):
    """`sum_i c_i * B_i` for one head: the bank contracted to a single head's worth of LoRA."""
    b = lora_b.reshape(-1, out_features, lora_b.shape[-1])  # [basis, out, rank]
    c = coeff.reshape(-1).to(b.dtype)
    if c.shape[0] != b.shape[0]:
        raise ValueError(f"the head holds {b.shape[0]} bases but {c.shape[0]} coefficients arrived")
    return torch.einsum("n,nor->or", c, b), lora_a


class BasisHead:
    """Reads the step's interval off the sampler's schedule and applies the head that interval asks for."""

    def __init__(self, heads: dict, strength: float):
        self.heads = heads
        self.strength = strength

    def interval(self, sigma, sample_sigmas):
        """[sigma, sigma_next] for the step under way; a point query when the schedule is unknown."""
        if sample_sigmas is None or sample_sigmas.numel() < 2:
            return sigma, sigma
        i = int((sample_sigmas.to(sigma.device) - sigma).abs().argmin())
        return sigma, sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)].to(sigma.device)

    def apply(self, stream: str, h: torch.Tensor, base_out: torch.Tensor, sigma, sample_sigmas,
              shift_video: float = SHIFT_VIDEO, shift_audio: float = SHIFT_AUDIO):
        a, b = self.heads[stream]
        lo_v, hi_v = self.interval(torch.as_tensor(sigma).float().reshape(()), sample_sigmas)
        if stream == "video":
            coeff = coefficients(lo_v, hi_v, shift_video)
        else:
            # FinalLayer receives the video sigma schedule (shift_video); invert to the shared
            # raw-time coordinate first, then map onto the audio stream's shifted schedule.
            raw_lo = raw_time(lo_v.double(), shift_video)
            raw_hi = raw_time(hi_v.double(), shift_video)
            lo_a = shift_audio * raw_lo / (1.0 + (shift_audio - 1.0) * raw_lo)
            hi_a = shift_audio * raw_hi / (1.0 + (shift_audio - 1.0) * raw_hi)
            coeff = coefficients(lo_a, hi_a, shift_audio)
        scale = float(coeff.sum())
        b_eff, a_eff = head_delta(a.to(h.device, h.dtype), b.to(h.device, h.dtype),
                                  coeff.to(h.device), base_out.shape[-1])
        return base_out * scale + self.strength * torch.nn.functional.linear(
            torch.nn.functional.linear(h, a_eff), b_eff)


# ------------------------------------------------------------------------------------------------- sigmas

def anyflow2_sigmas(steps: int, shift: float = SHIFT_VIDEO, final_step_size_scale: float = 0.5) -> torch.Tensor:
    """The grid AnyFlow 2.0 trains and samples on: even in raw time, with a shortened final step, then shifted."""
    t = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    if final_step_size_scale != 1.0 and steps > 1:
        t[:-1] = 1.0 - torch.arange(steps, dtype=torch.float64) / (steps - 1 + final_step_size_scale)
    return (shift * t / (1.0 + (shift - 1.0) * t)).float()
