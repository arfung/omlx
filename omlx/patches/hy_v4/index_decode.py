# SPDX-License-Identifier: Apache-2.0
"""Prototype: fused selection for Hy4 Flash's compressed indexer.

Serves one sequence with one to a few new rows (decode and draft verify).

``encode`` pools the token keys of every group a new slot closes (fp32 value
and gate products, softmax over the group, ``key_norm``, RoPE at the group's
first slot) in one kernel. ``select`` scores each closed group for each row
straight from the indexer cache (the group's last slot holds its pooled key)
and picks the ``keep`` best visible groups; it writes the token slots of
those groups plus the row's own group. Unused picks point past the cache, as
on the MLX path.

Selected groups come out by rank (small caches) or in group order (large
ones); the MLX path's order follows argpartition. Attention treats the slots
as a set.
"""

import os
from functools import cache

import mlx.core as mx

ENABLED = os.environ.get("HY4_FUSED_INDEX", "0") == "1"
MAX_ROWS = 8

# Up to this many groups every group ranks itself against all the others in
# one barrier-free pass; its rank is also its output position.
RANK_MAX_GROUPS = int(os.environ.get("HY4_INDEX_RANK_MAX", "0"))

_ENCODE = r"""
    // grid (DIM, ROWS, 1), threadgroup (DIM, 1, 1): one new slot per threadgroup
    threadgroup float red[DIM / 32];
    threadgroup float normed[DIM];
    const uint d = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int row = int(threadgroup_position_in_grid.y);
    const int start = meta[0];
    const int slot = start + row;
    const bool closes = slot >= RATIO - 1 && (slot % RATIO) == RATIO - 1;
    if (!closes) {
        pooled[row * DIM + int(d)] = T(0.0f);
        return;
    }
    float v[RATIO], g[RATIO];
    float top = -INFINITY;
    for (int j = 0; j < RATIO; ++j) {
        const int s = slot - (RATIO - 1) + j;
        float av = 0.0f, ag = 0.0f;
        for (int e = 0; e < DIM; ++e) {
            const float key = (s < start) ? float(keys[size_t(s) * DIM + e])
                                          : float(tokens[(s - start) * DIM + e]);
            av += key * float(wv[int(d) * DIM + e]);
            ag += key * float(wg[int(d) * DIM + e]);
        }
        v[j] = av;
        g[j] = ag + float(ape[j * DIM + int(d)]);
        top = max(top, g[j]);
    }
    float den = 0.0f, num = 0.0f;
    for (int j = 0; j < RATIO; ++j) {
        const float p = metal::precise::exp(g[j] - top);
        den += p;
        num += p * v[j];
    }
    const float x = num / den;
    float sq = simd_sum(x * x);
    if (lane == 0) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int s = 0; s < DIM / 32; ++s) total += red[s];
    const float inv = metal::precise::rsqrt(total / float(DIM) + EPS);
    // key_norm in fp32, then the activation dtype, as the MLX path rounds.
    const float y = float(T(float(gain[d]) * (x * inv)));
    normed[d] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int head = DIM - ROPE;
    if (int(d) < head) {
        pooled[row * DIM + int(d)] = T(y);
        return;
    }
    const int pair = (int(d) - head) / 2;
    const float even = normed[head + 2 * pair];
    const float odd = normed[head + 2 * pair + 1];
    const float theta = float(slot - (RATIO - 1)) * freqs[pair];
    const float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
    const bool is_even = ((int(d) - head) & 1) == 0;
    pooled[row * DIM + int(d)] = T(is_even ? even * c - odd * s : odd * c + even * s);
"""

_SCORES = r"""
    const uint g = thread_position_in_grid.x;
    const int row = int(thread_position_in_grid.y);
    const uint count = uint(meta[0]);
    const uint own = uint((meta[1] + row) / RATIO);
    const uint visible = min(own, count);
    if (g >= count) return;
    if (g >= visible) {
        scores[size_t(row) * count + g] = -INFINITY;
        return;
    }
    const device T* k = keys + size_t(RATIO * g + RATIO - 1) * DIM;
    float acc[HEADS];
    for (int h = 0; h < HEADS; ++h) acc[h] = 0.0f;
    for (int d = 0; d < DIM; ++d) {
        const float kv = float(k[d]);
        for (int h = 0; h < HEADS; ++h) acc[h] += float(q[(h * ROWS + row) * DIM + d]) * kv;
    }
    float s = 0.0f;
    for (int h = 0; h < HEADS; ++h) s += (float(w[row * HEADS + h]) * SCALE) * max(acc[h], 0.0f);
    scores[size_t(row) * count + g] = s;
"""

_KEY = r"""
inline uint sort_key(float v) {
    const uint b = as_type<uint>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
"""

_ROW_META = r"""
    const int row = int(ROW_INDEX);
    const uint count = uint(meta[0]);
    const int total = meta[2];
    const int own = (meta[1] + row) / RATIO;
    const uint visible = min(uint(own), count);
    const uint k = min(uint(KEEP), visible);
    const size_t sc0 = size_t(row) * count;
    device int* dst = out + size_t(row) * uint((KEEP + 1) * RATIO);
"""

_FILL = r"""
    if (FILL_INDEX < uint(KEEP) && FILL_INDEX >= k) {
        for (int r = 0; r < RATIO; ++r) dst[FILL_INDEX * uint(RATIO) + uint(r)] = total + r;
    }
    if (FILL_INDEX == uint(KEEP)) {
        for (int r = 0; r < RATIO; ++r) dst[FILL_INDEX * uint(RATIO) + uint(r)] = own * RATIO + r;
    }
"""

_RANK = (
    _ROW_META.replace("ROW_INDEX", "thread_position_in_grid.y")
    + r"""
    const uint i = thread_position_in_grid.x;
    if (i < visible) {
        const uint ki = sort_key(scores[sc0 + i]);
        uint rank = 0u;
        for (uint j = 0u; j < visible; ++j) {
            const uint kj = sort_key(scores[sc0 + j]);
            rank += (kj > ki || (kj == ki && j < i)) ? 1u : 0u;
        }
        if (rank < k) {
            for (uint r = 0u; r < uint(RATIO); ++r) dst[rank * uint(RATIO) + r] = int(i * uint(RATIO) + r);
        }
    }
"""
    + _FILL.replace("FILL_INDEX", "i")
)

# Radix select, RADIX_BITS bits a pass, one threadgroup of NT threads per row.
_SELECT = (
    r"""
    constexpr uint NT = 256u;
    constexpr uint NSG = NT / 32u;
    constexpr uint BINS = 1u << RADIX_BITS;
    threadgroup uint hist[NSG][BINS];
    threadgroup uint decided[2];
    threadgroup uint th_gt[NT];
    threadgroup uint th_eq[NT];
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
"""
    + _ROW_META.replace("ROW_INDEX", "threadgroup_position_in_grid.y")
    + r"""
    const uint chunk = (visible + NT - 1u) / NT;
    const uint lo = min(t * chunk, visible);
    const uint hi = min(lo + chunk, visible);

    uint threshold = 0u;   // sort key of the k-th best visible group
    uint above = 0u;       // groups strictly above the bits decided so far
    const bool search = k > 0u && k < visible;
    if (search) {
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            uint bins[BINS];
            for (uint b = 0u; b < BINS; ++b) bins[b] = 0u;
            const uint mask = (shift + RADIX_BITS >= 32) ? 0u : (0xFFFFFFFFu << uint(shift + RADIX_BITS));
            for (uint i = lo; i < hi; ++i) {
                const uint key = sort_key(scores[sc0 + i]);
                if ((key & mask) == (threshold & mask)) bins[(key >> uint(shift)) & (BINS - 1u)] += 1u;
            }
            for (uint b = 0u; b < BINS; ++b) {
                const uint c = simd_sum(bins[b]);
                if (lane == 0u) hist[sg][b] = c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0u) {
                // Walk the bins from the top until the k-th group is inside one.
                uint seen = above;
                uint pick = 0u;
                for (int b = int(BINS) - 1; b >= 0; --b) {
                    uint c = 0u;
                    for (uint s = 0u; s < NSG; ++s) c += hist[s][b];
                    if (seen + c >= k) { pick = uint(b); break; }
                    seen += c;
                }
                decided[0] = pick;
                decided[1] = seen;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threshold |= decided[0] << uint(shift);
            above = decided[1];
        }
    }
    const bool all = !search;
    uint cg = 0u, ce = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint key = sort_key(scores[sc0 + i]);
        if (all || key > threshold) cg += 1u;
        else if (key == threshold) ce += 1u;
    }
    th_gt[t] = cg;
    th_eq[t] = ce;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pg = 0u, pe = 0u, tg = 0u;
    for (uint j = 0u; j < NT; ++j) {
        const uint a = th_gt[j];
        if (j < t) {
            pg += a;
            pe += th_eq[j];
        }
        tg += a;
    }
    uint jg = 0u, je = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint key = sort_key(scores[sc0 + i]);
        uint pos = 0xFFFFFFFFu;
        if (all || key > threshold) pos = pg + (jg++);
        else if (key == threshold) pos = tg + pe + (je++);
        if (pos < k) {
            for (uint r = 0u; r < uint(RATIO); ++r) dst[pos * uint(RATIO) + r] = int(i * uint(RATIO) + r);
        }
    }
    for (uint f = t; f <= uint(KEEP); f += NT) {
"""
    + _FILL.replace("FILL_INDEX", "f")
    + r"""
    }
"""
)


def _consts(**values) -> str:
    lines = []
    for name, value in values.items():
        if isinstance(value, float):
            lines.append(f"constant constexpr float {name} = {value!r}f;")
        else:
            lines.append(f"constant constexpr int {name} = {int(value)};")
    return "\n".join(lines) + "\n"


@cache
def _encode_kernel(dim: int, ratio: int, rope: int, eps: float):
    return mx.fast.metal_kernel(
        name=f"hy4_index_encode_d{dim}",
        input_names=["tokens", "keys", "wv", "wg", "ape", "gain", "freqs", "meta"],
        output_names=["pooled"],
        header=_consts(DIM=dim, RATIO=ratio, ROPE=rope, EPS=float(eps)),
        source=_ENCODE,
    )


@cache
def _scores_kernel(heads: int, dim: int, ratio: int, rows: int, scale: float):
    return mx.fast.metal_kernel(
        name=f"hy4_index_scores_h{heads}_r{rows}",
        input_names=["q", "w", "keys", "meta"],
        output_names=["scores"],
        header=_consts(HEADS=heads, DIM=dim, RATIO=ratio, ROWS=rows, SCALE=float(scale)),
        source=_SCORES,
    )


@cache
def _rank_kernel(keep: int, ratio: int):
    return mx.fast.metal_kernel(
        name=f"hy4_index_rank_k{keep}",
        input_names=["scores", "meta"],
        output_names=["out"],
        header=_consts(KEEP=keep, RATIO=ratio) + _KEY,
        source=_RANK,
    )


@cache
def _select_kernel(keep: int, ratio: int, radix_bits: int):
    return mx.fast.metal_kernel(
        name=f"hy4_index_select_k{keep}_b{radix_bits}",
        input_names=["scores", "meta"],
        output_names=["out"],
        header=_consts(KEEP=keep, RATIO=ratio, RADIX_BITS=radix_bits) + _KEY,
        source=_SELECT,
    )


@cache
def _freqs(dims: int, base: float) -> mx.array:
    """The pair frequencies, from the same expression as ``rope_at``."""
    freqs = base ** (-mx.arange(0, dims, 2, dtype=mx.float32) / dims)
    mx.eval(freqs)
    return freqs


def closes_group(start: int, rows: int, ratio: int) -> bool:
    """Whether any of the ``rows`` new slots from ``start`` closes a group."""
    return any(s >= ratio - 1 and s % ratio == ratio - 1 for s in range(start, start + rows))


def encode(indexer, tokens, keys, start: int):
    """Pooled keys [1, rows, D] of the groups the new slots close (zeros elsewhere).

    ``tokens`` [1, rows, D] are the new token keys and ``keys`` the cached
    token keys [1, 1, T, D] before this update (None on an empty cache).
    """
    _, rows, dim = tokens.shape
    if keys is None:
        keys = tokens
    (pooled,) = _encode_kernel(dim, indexer.ratio, indexer.rope_dims, indexer.key_norm.eps)(
        inputs=[
            tokens,
            keys,
            indexer.key_value_projection.weight,
            indexer.key_gate_projection.weight,
            indexer.intra_group_ape,
            indexer.key_norm.weight,
            _freqs(indexer.rope_dims, float(indexer.rope_base)),
            mx.array([start], dtype=mx.int32),
        ],
        template=[("T", tokens.dtype)],
        grid=(dim, rows, 1),
        threadgroup=(dim, 1, 1),
        output_shapes=[(1, rows, dim)],
        output_dtypes=[tokens.dtype],
    )
    return pooled


def select(q, w, pooled, start: int, ratio: int, keep: int, scale: float):
    """Token slots [1, 1, rows, (keep + 1) * ratio] each new row attends to.

    ``q`` is the rotated query [1, H, rows, D], ``w`` the head weights
    [1, rows, H] (unscaled), ``pooled`` the indexer cache's values [1, T, D]
    after the update and ``start`` the first new row's slot.
    """
    heads, rows, dim = q.shape[1], q.shape[2], q.shape[-1]
    total = start + rows
    count = total // ratio
    meta = mx.array([count, start, total], dtype=mx.int32)
    threads = 256
    (scores,) = _scores_kernel(heads, dim, ratio, rows, scale)(
        inputs=[q, w, pooled, meta],
        template=[("T", pooled.dtype)],
        grid=(-(-count // threads) * threads, rows, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, count)],
        output_dtypes=[mx.float32],
    )
    shape = (1, 1, rows, (keep + 1) * ratio)
    if count <= RANK_MAX_GROUPS:
        n = max(count, keep + 1)
        (out,) = _rank_kernel(keep, ratio)(
            inputs=[scores, meta],
            grid=(-(-n // threads) * threads, rows, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[shape],
            output_dtypes=[mx.int32],
        )
        return out
    (out,) = _select_kernel(keep, ratio, 4)(
        inputs=[scores, meta],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape],
        output_dtypes=[mx.int32],
    )
    return out
