#!/usr/bin/env python3
"""MPS-native replacement for RT-DETR's deformable-attention bilinear sampling.

torch 2.9.1 on MPS has no `aten::grid_sampler_2d_backward`, so the stock
`multi_scale_deformable_attn_pytorch` (which calls F.grid_sample) requires
PYTORCH_ENABLE_MPS_FALLBACK=1, moving every decoder layer's sampling to the CPU
and stalling the MPS pipeline per iteration.

This module provides a numerically equivalent sampler built from gather and
pointwise ops only, so forward AND backward stay on MPS. Verified against
F.grid_sample on CPU (values and grid gradients, see bench_rtdetr_sampling.py).

apply_patch() monkey-patches the name that
ultralytics.nn.modules.transformer binds at import time, which is the function
the RTDETRDecoder layers actually call.
"""

from __future__ import annotations

import torch


def bilinear_sample_mps(value: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Bilinear sampling equivalent to F.grid_sample(..., align_corners=False, padding_mode='zeros')."""
    n, c, height, width = value.shape
    num_queries, num_points = grid.shape[1], grid.shape[2]
    ix = ((grid[..., 0] + 1.0) * 0.5) * width - 0.5
    iy = ((grid[..., 1] + 1.0) * 0.5) * height - 0.5
    x0 = torch.floor(ix).long()
    y0 = torch.floor(iy).long()
    x1 = x0 + 1
    y1 = y0 + 1
    fx = (ix - x0.float()).unsqueeze(1)
    fy = (iy - y0.float()).unsqueeze(1)
    flat = value.flatten(2)  # (n, c, h*w)

    def gather(idx: torch.Tensor) -> torch.Tensor:
        safe = torch.clamp(idx, 0, height * width - 1)
        expanded = safe.reshape(n, 1, num_queries * num_points).expand(n, c, -1)
        return torch.gather(flat, 2, expanded).view(n, c, num_queries, num_points)

    in_x0 = ((x0 >= 0) & (x0 < width)).float().unsqueeze(1)
    in_x1 = ((x1 >= 0) & (x1 < width)).float().unsqueeze(1)
    in_y0 = ((y0 >= 0) & (y0 < height)).float().unsqueeze(1)
    in_y1 = ((y1 >= 0) & (y1 < height)).float().unsqueeze(1)
    v00 = gather(y0 * width + x0) * in_y0 * in_x0
    v10 = gather(y0 * width + x1) * in_y0 * in_x1
    v01 = gather(y1 * width + x0) * in_y1 * in_x0
    v11 = gather(y1 * width + x1) * in_y1 * in_x1
    return (
        v00 * ((1 - fx) * (1 - fy))
        + v10 * (fx * (1 - fy))
        + v01 * ((1 - fx) * fy)
        + v11 * (fx * fy)
    )


def mps_native_attn(value, value_spatial_shapes, sampling_locations, attention_weights):
    """MPS-native replacement for ultralytics.nn.modules.utils.multi_scale_deformable_attn_pytorch."""
    bs, _, num_heads, embed_dims = value.shape
    _, num_queries, _, num_levels, num_points, _ = sampling_locations.shape
    value_list = value.split([h * w for h, w in value_spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    sampling_value_list = []
    for level, (h, w) in enumerate(value_spatial_shapes):
        value_l = value_list[level].flatten(2).transpose(1, 2).reshape(bs * num_heads, embed_dims, h, w)
        sampling_grid_l = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        sampling_value_list.append(bilinear_sample_mps(value_l, sampling_grid_l))
    attention_weights = attention_weights.transpose(1, 2).reshape(
        bs * num_heads, 1, num_queries, num_levels * num_points
    )
    output = (
        (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights)
        .sum(-1)
        .view(bs, num_heads * embed_dims, num_queries)
    )
    return output.transpose(1, 2).contiguous()


def apply_patch() -> None:
    """Point the transformer module's attention function at the MPS-native impl."""
    import ultralytics.nn.modules.transformer as transformer_mod

    transformer_mod.multi_scale_deformable_attn_pytorch = mps_native_attn
