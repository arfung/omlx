# SPDX-License-Identifier: Apache-2.0
"""Prototype: fused one-token MLA decode attention for Hy4 Flash.

One kernel pass reads the latent and rope-key rows a token attends to
(the indexer's selected slots on sparse layers, every row on sliding
layers), scores all heads against each row, and keeps a running softmax and
weighted sum per head. A second small pass merges the position splits and
folds in the per-head sinks. It replaces the gathers, the rope-score matmul,
the masking, the latent-score matmul, the softmax and the value matmul of the
unfused path.

All heads share one latent row (MQA in latent space), so a threadgroup loads
each row once into threadgroup memory and every simdgroup (one per head)
reads it from there. Each lane owns latent dims ``lane + 32 * j``.

Arithmetic is fp32 throughout, so results differ from the unfused path's
bf16 intermediates by rounding.
"""

import os
from functools import cache

import mlx.core as mx

ENABLED = os.environ.get("HY4_FUSED_MLA", "0") == "1"

LATENT = 512
ROPE = 64
ROWS_PER_TILE = int(os.environ.get("HY4_MLA_TILE", "16"))
TARGET_GROUPS = int(os.environ.get("HY4_MLA_GROUPS", "32"))

_PARTIAL = r"""
    // grid: (32 * 32, SPLITS, HEAD_BLOCKS); one simdgroup per head of the block
    constexpr int LD = LATENT / 32;
    constexpr int RD = ROPE / 32;
    constexpr int W = LATENT + ROPE;
    threadgroup TILE_T tile[ROWS_PER_TILE][LATENT + ROPE];

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const int head = int(threadgroup_position_in_grid.z) * 32 + int(simdgroup_index_in_threadgroup);
    const int heads = int(n_heads[0]);
    const int split = int(threadgroup_position_in_grid.y);
    const int count = int(n_rows[0]);
    const int total = int(n_total[0]);
    const int per_group = int(n_per_group[0]);
    const float scale = float(scale_in[0]);

    float q[LD], qp[RD], acc[LD];
    for (int j = 0; j < LD; ++j) {
        q[j] = float(q_lat[head * LATENT + lane + 32 * j]) * scale;
        acc[j] = 0.0f;
    }
    for (int j = 0; j < RD; ++j) qp[j] = float(q_pe[head * ROPE + lane + 32 * j]) * scale;
    float m = -INFINITY, l = 0.0f;

    const int start = split * per_group;
    const int stop = min(start + per_group, count);
    for (int base = start; base < stop; base += ROWS_PER_TILE) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = int(tid); e < ROWS_PER_TILE * W; e += 32 * 32) {
            const int r = e / W, c = e - r * W;
            const int pos = base + r;
            float v = 0.0f;
            if (pos < stop) {
                const int row = USE_INDEX ? int(index[pos]) : pos;
                if (row >= 0 && row < total) {
                    v = (c < LATENT) ? float(latent[size_t(row) * LATENT + c])
                                     : float(k_pe[size_t(row) * ROPE + (c - LATENT)]);
                }
            }
            tile[r][c] = TILE_T(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s[ROWS_PER_TILE];
        for (int r = 0; r < ROWS_PER_TILE; ++r) {
            float part = 0.0f;
            for (int j = 0; j < LD; ++j) part += q[j] * float(tile[r][lane + 32 * j]);
            for (int j = 0; j < RD; ++j) part += qp[j] * float(tile[r][LATENT + lane + 32 * j]);
            s[r] = part;
        }
        float m_new = m;
        for (int r = 0; r < ROWS_PER_TILE; ++r) {
            s[r] = simd_sum(s[r]);
            const int pos = base + r;
            bool ok = pos < stop;
            if (USE_INDEX && ok) {
                const int row = int(index[pos]);
                ok = row >= 0 && row < total;
            }
            if (!ok) s[r] = -INFINITY;
            m_new = max(m_new, s[r]);
        }
        if (m_new == -INFINITY) continue;
        const float corr = metal::precise::exp(m - m_new);
        l *= corr;
        for (int j = 0; j < LD; ++j) acc[j] *= corr;
        for (int r = 0; r < ROWS_PER_TILE; ++r) {
            const float p = metal::precise::exp(s[r] - m_new);
            l += p;
            for (int j = 0; j < LD; ++j) acc[j] += p * float(tile[r][lane + 32 * j]);
        }
        m = m_new;
    }
    if (head < heads) {
        const size_t o = size_t(split) * heads + head;
        for (int j = 0; j < LD; ++j) part_acc[o * LATENT + lane + 32 * j] = acc[j];
        if (lane == 0) {
            part_m[o] = m;
            part_l[o] = l;
        }
    }
"""

_MERGE = r"""
    // grid: (LATENT, HEADS, 1)
    const int d = int(thread_position_in_grid.x);
    const int head = int(thread_position_in_grid.y);
    const int splits = int(n_splits[0]);
    const int HEADS = int(n_heads[0]);
    const float sink = float(T(sinks[head]));  // rounded as the MLX path casts it
    float mx_ = sink;
    for (int s = 0; s < splits; ++s) mx_ = max(mx_, part_m[s * HEADS + head]);
    float denom = metal::precise::exp(sink - mx_);
    float num = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float m = part_m[s * HEADS + head];
        if (m == -INFINITY) continue;
        const float w = metal::precise::exp(m - mx_);
        denom += part_l[s * HEADS + head] * w;
        num += part_acc[(size_t(s) * HEADS + head) * LATENT + d] * w;
    }
    out[head * LATENT + d] = T(num / denom);
"""

_HEADER = f"""
constant constexpr int LATENT = {LATENT};
constant constexpr int ROPE = {ROPE};
constant constexpr int ROWS_PER_TILE = {ROWS_PER_TILE};
"""


@cache
def _partial_kernel(use_index: bool):
    return mx.fast.metal_kernel(
        name=f"hy4_mla_decode_partial_{int(use_index)}",
        input_names=["q_lat", "q_pe", "latent", "k_pe", "index", "n_rows", "n_total", "n_per_group", "n_heads", "scale_in"],
        output_names=["part_acc", "part_m", "part_l"],
        header=_HEADER + f"constant constexpr bool USE_INDEX = {str(use_index).lower()};\n",
        source=_PARTIAL,
    )


@cache
def _merge_kernel():
    return mx.fast.metal_kernel(
        name="hy4_mla_decode_merge",
        input_names=["part_acc", "part_m", "part_l", "sinks", "n_splits", "n_heads"],
        output_names=["out"],
        header=_HEADER,
        source=_MERGE,
    )


@cache
def _no_index() -> mx.array:
    index = mx.zeros((1,), dtype=mx.int32)
    mx.eval(index)
    return index


def eligible(q_latent, q_pe, latent, k_pe, mask) -> bool:
    return (
        mask is None
        and q_latent.shape[0] == 1
        and q_latent.shape[1] % 32 == 0
        and q_latent.shape[2:] == (1, LATENT)
        and q_pe.shape == q_latent.shape[:3] + (ROPE,)
        and latent.ndim == 4
        and latent.shape[:2] == (1, 1)
        and latent.shape[-1] == LATENT
        and k_pe.shape[:3] == latent.shape[:3]
        and k_pe.shape[-1] == ROPE
        and q_latent.dtype == latent.dtype == mx.bfloat16
    )


def attend(q_latent, q_pe, latent, k_pe, topk, sinks, scale):
    """[1, H, 1, 512] attention output over the latent rows (before unembed)."""
    total = latent.shape[2]
    if topk is not None:
        index = topk.reshape(-1)
        if index.dtype != mx.int32:
            index = index.astype(mx.int32)
        rows = index.shape[0]
    else:
        index = _no_index()
        rows = total
    heads = q_latent.shape[1]
    blocks = heads // 32
    # Aim for about 32 threadgroups; each covers a run of whole tiles.
    per_group = max(ROWS_PER_TILE, -(-rows // max(1, TARGET_GROUPS // blocks)))
    per_group = -(-per_group // ROWS_PER_TILE) * ROWS_PER_TILE
    splits = -(-rows // per_group)
    i32 = lambda v: mx.array([v], dtype=mx.int32)
    part_acc, part_m, part_l = _partial_kernel(topk is not None)(
        inputs=[
            q_latent, q_pe, latent, k_pe, index,
            i32(rows), i32(total), i32(per_group), i32(heads),
            mx.array([scale], dtype=mx.float32),
        ],
        template=[("TILE_T", q_latent.dtype if ROWS_PER_TILE > 8 else mx.float32)],
        grid=(32 * 32, splits, blocks),
        threadgroup=(32 * 32, 1, 1),
        output_shapes=[(splits, heads, LATENT), (splits, heads), (splits, heads)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _merge_kernel()(
        inputs=[part_acc, part_m, part_l, sinks, i32(splits), i32(heads)],
        template=[("T", q_latent.dtype)],
        grid=(LATENT, heads, 1),
        threadgroup=(LATENT, 1, 1),
        output_shapes=[(1, heads, 1, LATENT)],
        output_dtypes=[q_latent.dtype],
    )
    return out
