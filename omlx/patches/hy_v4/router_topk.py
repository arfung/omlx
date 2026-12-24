# SPDX-License-Identifier: Apache-2.0
"""Prototype: the router's post-matmul chain in one kernel.

sigmoid -> + correction bias -> top-k (bitonic sort in threadgroup memory)
-> gather the unbiased scores -> normalize -> scale. One threadgroup of
``experts`` threads per row. Selected experts come out in descending order
of the biased score, which differs from argpartition's order.
"""

import os
from functools import cache

import mlx.core as mx

ENABLED = os.environ.get("HY4_FUSED_ROUTER", "0") == "1"

_SOURCE = r"""
    threadgroup float key[E];
    threadgroup int idx[E];
    threadgroup float picked[K];
    const uint t = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const float logit = float(logits[row * E + t]);
    const float score = 1.0f / (1.0f + metal::precise::exp(-logit));
    key[t] = score + float(bias[t]);
    idx[t] = int(t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Bitonic sort, descending by key; ties keep the lower expert first.
    for (uint size = 2; size <= E; size <<= 1) {
        for (uint stride = size >> 1; stride > 0; stride >>= 1) {
            const uint other = t ^ stride;
            if (other > t) {
                const bool desc = (t & size) == 0;
                const float a = key[t], b = key[other];
                const int ia = idx[t], ib = idx[other];
                const bool a_first = (a > b) || (a == b && ia < ib);
                if (a_first != desc) {
                    key[t] = b; key[other] = a;
                    idx[t] = ib; idx[other] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (t < K) {
        const int e = idx[t];
        const float l = float(logits[row * E + e]);
        picked[t] = 1.0f / (1.0f + metal::precise::exp(-l));
        inds[row * K + t] = uint(e);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < K) {
        float total = 0.0f;
        for (int j = 0; j < K; ++j) total += picked[j];
        weights[row * K + t] = NORM ? picked[t] / (total + 1e-20f) * SCALE : picked[t] * SCALE;
    }
"""


@cache
def _kernel(experts: int, k: int, norm: bool, scale: float):
    header = (
        f"constant constexpr int E = {experts};\n"
        f"constant constexpr int K = {k};\n"
        f"constant constexpr bool NORM = {str(norm).lower()};\n"
        f"constant constexpr float SCALE = {float(scale)!r}f;\n"
    )
    return mx.fast.metal_kernel(
        name=f"hy4_router_topk_e{experts}_k{k}",
        input_names=["logits", "bias"],
        output_names=["inds", "weights"],
        header=header,
        source=_SOURCE,
    )


def route(logits: mx.array, bias: mx.array, k: int, norm: bool, scale: float):
    """logits [..., E] fp32 -> (inds [..., k] uint32, weights [..., k] fp32)."""
    experts = logits.shape[-1]
    rows = logits.size // experts
    inds, weights = _kernel(experts, k, norm, scale)(
        inputs=[logits, bias.astype(mx.float32)],
        grid=(experts, rows, 1),
        threadgroup=(experts, 1, 1),
        output_shapes=[logits.shape[:-1] + (k,)] * 2,
        output_dtypes=[mx.uint32, mx.float32],
    )
    return inds, weights
