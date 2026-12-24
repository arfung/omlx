# SPDX-License-Identifier: Apache-2.0
"""Prototype: fused kernels for the tail of a one-token decode sublayer.

``weighted_sum`` reduces the routed experts' outputs with the router
weights in fp32. ``tail`` adds an optional second branch, applies the
sublayer's closing RMSNorm and writes the hyper-connection update of every
stream, replacing the add, the norm and ``hc_expand``. Rounding points
follow the MLX path (bf16 add, bf16 normalized value, bf16 gain product,
fp32 stream update) except for reduction order.
"""

import os
from functools import cache

import mlx.core as mx
import mlx.nn as nn

ENABLED = os.environ.get("HY4_FUSED_MOE", "0") == "1"

_WSUM = r"""
    const uint d = thread_position_in_grid.x;
    if (d >= uint(N)) return;
    float acc = 0.0f;
    for (int k = 0; k < TOPK; ++k) acc += float(w[k]) * float(values[k * N + int(d)]);
    y[d] = T(acc);
"""

_TAIL = r"""
    // grid (1024, 1, 1), threadgroup (1024, 1, 1)
    constexpr int EPT = D / 1024;
    threadgroup float red[32];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    float v[EPT];
    float sq = 0.0f;
    for (int j = 0; j < EPT; ++j) {
        const int d = int(tid) + 1024 * j;
        float s = float(a[d]);
        if (HAS_B) s = float(T(s + float(b[d])));
        v[j] = s;
        sq += s * s;
    }
    sq = simd_sum(sq);
    if (lane == 0) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int s = 0; s < 32; ++s) total += red[s];
    const float inv = metal::precise::rsqrt(total / float(D) + EPS);
    for (int j = 0; j < EPT; ++j) {
        const int d = int(tid) + 1024 * j;
        const float yn = float(T(float(gain[d]) * float(T(v[j] * inv))));
        for (int h = 0; h < HC; ++h) {
            out[h * D + d] = T(float(streams[h * D + d]) + float(post[h]) * yn);
        }
    }
"""


@cache
def _wsum_kernel(n: int, topk: int):
    return mx.fast.metal_kernel(
        name=f"hy4_moe_decode_wsum_{n}_{topk}",
        input_names=["values", "w"],
        output_names=["y"],
        header=f"constant constexpr int N = {n};\nconstant constexpr int TOPK = {topk};\n",
        source=_WSUM,
    )


@cache
def _tail_kernel(d: int, hc: int, has_b: bool, eps: float):
    header = (
        f"constant constexpr int D = {d};\n"
        f"constant constexpr int HC = {hc};\n"
        f"constant constexpr bool HAS_B = {str(has_b).lower()};\n"
        f"constant constexpr float EPS = {float(eps)!r}f;\n"
    )
    return mx.fast.metal_kernel(
        name=f"hy4_decode_tail_{d}_{hc}_{int(has_b)}",
        input_names=["a", "b", "gain", "streams", "post"],
        output_names=["out"],
        header=header,
        source=_TAIL,
    )


@mx.compile
def silu_mul(gate: mx.array, up: mx.array) -> mx.array:
    return nn.silu(gate) * up


@mx.compile
def gate_mul(values: mx.array, gate_logits: mx.array) -> mx.array:
    return values * mx.sigmoid(gate_logits)


def weighted_sum(values: mx.array, weights: mx.array) -> mx.array:
    """[1, K, N] expert outputs and [1, K] fp32 weights -> [1, N]."""
    _, topk, n = values.shape
    (y,) = _wsum_kernel(n, topk)(
        inputs=[values, weights.astype(mx.float32)],
        template=[("T", values.dtype)],
        grid=(-(-n // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, n)],
        output_dtypes=[values.dtype],
    )
    return y


def tail_eligible(streams: mx.array) -> bool:
    return (
        streams.ndim == 4
        and streams.shape[:2] == (1, 1)
        and streams.shape[-1] % 1024 == 0
        and streams.dtype == mx.bfloat16
    )


def tail(a, b, norm, streams, post):
    """New streams after ``norm(a + b)`` joins each stream by its post gate."""
    hc, d = streams.shape[-2:]
    (out,) = _tail_kernel(d, hc, b is not None, norm.eps)(
        inputs=[a, a if b is None else b, norm.weight, streams, post],
        template=[("T", streams.dtype)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[streams.shape],
        output_dtypes=[streams.dtype],
    )
    return out
