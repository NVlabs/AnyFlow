from dataclasses import dataclass
from enum import IntEnum

import torch
from torch.nn.attention.flex_attention import create_block_mask


class TokenRegion(IntEnum):
    CONTEXT = 0
    NOISE = 1
    CLEAN = 2
    PAD = 3


@dataclass
class CausalTokenLayout:
    real_seq_len: int
    padded_seq_len: int
    chunk_id: torch.Tensor
    region: torch.Tensor
    output_token_mask: torch.Tensor
    has_clean_teacher_tokens: bool


def _repeat_chunk_ids(chunk_partition, tokens_per_frame, chunk_offset, device):
    if len(chunk_partition) == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.cat([
        torch.full(
            (chunk_len * tokens_per_frame,),
            chunk_idx + chunk_offset,
            dtype=torch.long,
            device=device,
        )
        for chunk_idx, chunk_len in enumerate(chunk_partition)
    ])


def wan_layout_from_far_cfg(far_cfg, clean_hidden_states, device) -> CausalTokenLayout:
    chunk_partition = far_cfg['chunk_partition']
    context_chunk_partition = chunk_partition[:far_cfg['num_compressed_chunk']]
    noise_chunk_partition = chunk_partition[far_cfg['num_compressed_chunk']:]

    context_seq_len = far_cfg['num_compressed_frames'] * far_cfg['compressed_token_per_frame']
    noise_seq_len = far_cfg['num_full_frames'] * far_cfg['full_token_per_frame']
    clean_seq_len = noise_seq_len if clean_hidden_states is not None else 0

    real_seq_len = context_seq_len + noise_seq_len + clean_seq_len
    padded_seq_len = int(((real_seq_len + 127) // 128) * 128)
    pad_seq_len = padded_seq_len - real_seq_len

    context_chunk_id = _repeat_chunk_ids(context_chunk_partition, far_cfg['compressed_token_per_frame'], 0, device)
    noise_chunk_id = _repeat_chunk_ids(
        noise_chunk_partition,
        far_cfg['full_token_per_frame'],
        len(context_chunk_partition),
        device,
    )

    chunk_parts = [context_chunk_id, noise_chunk_id]
    region_parts = [
        torch.full((context_seq_len,), TokenRegion.CONTEXT, dtype=torch.long, device=device),
        torch.full((noise_seq_len,), TokenRegion.NOISE, dtype=torch.long, device=device),
    ]
    output_parts = [
        torch.zeros(context_seq_len, dtype=torch.bool, device=device),
        torch.ones(noise_seq_len, dtype=torch.bool, device=device),
    ]

    if clean_hidden_states is not None:
        chunk_parts.append(noise_chunk_id.clone())
        region_parts.append(torch.full((clean_seq_len,), TokenRegion.CLEAN, dtype=torch.long, device=device))
        output_parts.append(torch.zeros(clean_seq_len, dtype=torch.bool, device=device))

    if pad_seq_len:
        chunk_parts.append(torch.zeros(pad_seq_len, dtype=torch.long, device=device))
        region_parts.append(torch.full((pad_seq_len,), TokenRegion.PAD, dtype=torch.long, device=device))
        output_parts.append(torch.zeros(pad_seq_len, dtype=torch.bool, device=device))

    return CausalTokenLayout(
        real_seq_len=real_seq_len,
        padded_seq_len=padded_seq_len,
        chunk_id=torch.cat(chunk_parts),
        region=torch.cat(region_parts),
        output_token_mask=torch.cat(output_parts),
        has_clean_teacher_tokens=clean_hidden_states is not None,
    )


def ltx_layout_from_token_counts(
    context_counts,
    target_counts,
    clean_teacher,
    *,
    device,
    pad_to: int = 1,
) -> CausalTokenLayout:
    context_seq_len = sum(context_counts)
    noise_seq_len = sum(target_counts)
    clean_seq_len = noise_seq_len if clean_teacher else 0
    real_seq_len = context_seq_len + noise_seq_len + clean_seq_len
    padded_seq_len = int(((real_seq_len + pad_to - 1) // pad_to) * pad_to)
    pad_seq_len = padded_seq_len - real_seq_len

    context_chunk_id = _repeat_chunk_ids(context_counts, 1, 0, device)
    noise_chunk_id = _repeat_chunk_ids(target_counts, 1, len(context_counts), device)

    chunk_parts = [context_chunk_id, noise_chunk_id]
    region_parts = [
        torch.full((context_seq_len,), TokenRegion.CONTEXT, dtype=torch.long, device=device),
        torch.full((noise_seq_len,), TokenRegion.NOISE, dtype=torch.long, device=device),
    ]
    output_parts = [
        torch.zeros(context_seq_len, dtype=torch.bool, device=device),
        torch.ones(noise_seq_len, dtype=torch.bool, device=device),
    ]

    if clean_teacher:
        chunk_parts.append(noise_chunk_id.clone())
        region_parts.append(torch.full((clean_seq_len,), TokenRegion.CLEAN, dtype=torch.long, device=device))
        output_parts.append(torch.zeros(clean_seq_len, dtype=torch.bool, device=device))

    if pad_seq_len:
        chunk_parts.append(torch.zeros(pad_seq_len, dtype=torch.long, device=device))
        region_parts.append(torch.full((pad_seq_len,), TokenRegion.PAD, dtype=torch.long, device=device))
        output_parts.append(torch.zeros(pad_seq_len, dtype=torch.bool, device=device))

    return CausalTokenLayout(
        real_seq_len=real_seq_len,
        padded_seq_len=padded_seq_len,
        chunk_id=torch.cat(chunk_parts),
        region=torch.cat(region_parts),
        output_token_mask=torch.cat(output_parts),
        has_clean_teacher_tokens=clean_teacher,
    )


def causal_allowed(layout: CausalTokenLayout, q_idx, kv_idx):
    q_region = layout.region[q_idx]
    k_region = layout.region[kv_idx]
    q_chunk = layout.chunk_id[q_idx]
    k_chunk = layout.chunk_id[kv_idx]

    is_padding = (q_region == TokenRegion.PAD) | (k_region == TokenRegion.PAD)
    allowed = (q_chunk >= k_chunk) & ~is_padding

    if layout.has_clean_teacher_tokens:
        q_is_noise = q_region == TokenRegion.NOISE
        k_is_noise = k_region == TokenRegion.NOISE
        q_is_clean = q_region == TokenRegion.CLEAN
        k_is_clean = k_region == TokenRegion.CLEAN
        same_chunk = q_chunk == k_chunk

        allowed = allowed & ~(q_is_clean & k_is_noise)
        allowed = allowed & (~(q_is_noise & k_is_noise) | same_chunk)
        allowed = allowed & ~(q_is_noise & k_is_clean & same_chunk)

    return allowed


def to_flex_block_mask(layout: CausalTokenLayout, device):
    def mask_mod(b, h, q_idx, kv_idx):
        return causal_allowed(layout, q_idx, kv_idx)

    return create_block_mask(
        mask_mod,
        B=None,
        H=None,
        Q_LEN=layout.padded_seq_len,
        KV_LEN=layout.padded_seq_len,
        device=device,
        _compile=False,
    )


def to_dense_binary_mask(layout: CausalTokenLayout, batch_size, device):
    q_idx = torch.arange(layout.padded_seq_len, device=device)[:, None]
    kv_idx = torch.arange(layout.padded_seq_len, device=device)[None, :]
    mask = causal_allowed(layout, q_idx, kv_idx).to(torch.float32)
    return mask[:layout.real_seq_len, :layout.real_seq_len].unsqueeze(0).expand(batch_size, -1, -1)
