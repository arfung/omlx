# SPDX-License-Identifier: Apache-2.0
"""8-bit rows for the sparse MQA K/V cache of Mistral Large 5."""

from __future__ import annotations

import mlx.core as mx

from .kernels import _get_kernel

GROUP = 64
_SPAN = 16
_F16_MAX = 65504.0
# A Metal kernel takes at most 31 buffers, so larger batches gather in groups.
_GATHER_ROWS_MAX = 16


def row_width(width: int) -> int:
    """Bytes of the packed row that holds a ``width``-wide vector."""
    return width + 4 * (width // GROUP)


def _vector_width(packed_width: int) -> int:
    return packed_width * GROUP // (GROUP + 4)


_PACK_SOURCE = """
    uint g = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    size_t src = size_t(n) * W + g * 64;
    float lo = float(x[src]);
    float hi = lo;
    for (uint e = 1; e < 64; ++e) {
        float v = float(x[src + e]);
        lo = min(lo, v);
        hi = max(hi, v);
    }
    half hs = half((hi - lo) / 255.0f);
    half hb = half(clamp(lo, -65504.0f, 65504.0f));
    float s = float(hs);
    float b = float(hb);
    float inv = s > 0.0f ? 1.0f / s : 0.0f;
    size_t row = size_t(n) * (W + 4 * (W / 64));
    size_t dst = row + g * 64;
    for (uint e = 0; e < 64; ++e) {
        float c = floor((float(x[src + e]) - b) * inv + 0.5f);
        out[dst + e] = uint8_t(clamp(c, 0.0f, 255.0f));
    }
    ushort us = as_type<ushort>(hs);
    ushort ub = as_type<ushort>(hb);
    size_t ps = row + W + 2 * g;
    size_t pb = ps + 2 * (W / 64);
    out[ps] = uint8_t(us & 0xff);
    out[ps + 1] = uint8_t(us >> 8);
    out[pb] = uint8_t(ub & 0xff);
    out[pb + 1] = uint8_t(ub >> 8);
"""

_UNPACK_SOURCE = """
    uint t = thread_position_in_grid.x;
    uint j = thread_position_in_grid.y;
    uint r = thread_position_in_grid.z;
    size_t row = size_t(ROW_INDEX) * (W + 4 * (W / 64));
    uint g = (t * 16) / 64;
    size_t ps = row + W + 2 * g;
    size_t pb = ps + 2 * (W / 64);
    float s = float(as_type<half>(ushort(ushort(rows[ps]) | (ushort(rows[ps + 1]) << 8))));
    float b = float(as_type<half>(ushort(ushort(rows[pb]) | (ushort(rows[pb + 1]) << 8))));
    size_t src = row + t * 16;
    size_t dst = (size_t(r) * PICKS + j) * W + t * 16;
    for (uint e = 0; e < 16; ++e) {
        out[dst + e] = T_OUT(float(rows[src + e]) * s + b);
    }
"""

_COPY_SOURCE = """
    uint t = thread_position_in_grid.x;
    uint j = thread_position_in_grid.y;
    uint r = thread_position_in_grid.z;
    size_t src = size_t(ROW_INDEX) * W + t * 16;
    size_t dst = (size_t(r) * PICKS + j) * W + t * 16;
    for (uint e = 0; e < 16; ++e) {
        out[dst + e] = rows[src + e];
    }
"""


def pack(x: mx.array) -> mx.array:
    """Pack float vectors ``[..., W]`` into uint8 rows ``[..., row_width(W)]``."""
    width = x.shape[-1]
    groups = width // GROUP
    lead = x.shape[:-1]
    if mx.default_device() == mx.gpu and x.size:
        rows = x.size // width
        kernel = _get_kernel("ml5_kv_affine8_pack", ["x"], ["out"], _PACK_SOURCE)
        (out,) = kernel(
            inputs=[x],
            template=[("W", width)],
            grid=(groups, rows, 1),
            threadgroup=(groups, min(rows, 64), 1),
            output_shapes=[(*lead, row_width(width))],
            output_dtypes=[mx.uint8],
        )
        return out
    g = x.reshape(*lead, groups, GROUP).astype(mx.float32)
    lo = mx.min(g, axis=-1)
    hi = mx.max(g, axis=-1)
    params = mx.concatenate(
        [(hi - lo) / 255.0, mx.clip(lo, -_F16_MAX, _F16_MAX)], axis=-1
    ).astype(mx.float16)
    stored = params.astype(mx.float32)
    scale = stored[..., :groups, None]
    inv = mx.where(scale > 0, 1.0 / mx.where(scale > 0, scale, 1.0), 0.0)
    codes = mx.floor((g - stored[..., groups:, None]) * inv + 0.5)
    codes = mx.clip(codes, 0, 255).astype(mx.uint8).reshape(*lead, width)
    return mx.concatenate([codes, params.view(mx.uint8)], axis=-1)


def _unpack_ops(rows: mx.array, dtype: mx.Dtype) -> mx.array:
    width = _vector_width(rows.shape[-1])
    groups = width // GROUP
    lead = rows.shape[:-1]
    params = mx.contiguous(rows[..., width:]).view(mx.float16)
    codes = rows[..., :width].reshape(*lead, groups, GROUP).astype(mx.float32)
    out = codes * params[..., :groups, None] + params[..., groups:, None]
    return out.reshape(*lead, width).astype(dtype)


def unpack(rows: mx.array, dtype: mx.Dtype) -> mx.array:
    """Every packed row ``[..., row_width(W)]`` as ``dtype`` vectors ``[..., W]``."""
    width = _vector_width(rows.shape[-1])
    count = rows.size // rows.shape[-1]
    if mx.default_device() != mx.gpu or count == 0:
        return _unpack_ops(rows, dtype)
    kernel = _get_kernel(
        "ml5_kv_affine8_unpack",
        ["rows"],
        ["out"],
        _UNPACK_SOURCE.replace("ROW_INDEX", "j").replace("PICKS", "0"),
    )
    (out,) = kernel(
        inputs=[rows],
        template=[("T_OUT", dtype), ("W", width)],
        grid=(width // _SPAN, count, 1),
        threadgroup=(width // _SPAN, 16, 1),
        output_shapes=[(*rows.shape[:-1], width)],
        output_dtypes=[dtype],
    )
    return out


def gather(rows: mx.array, idx: mx.array, dtype: mx.Dtype) -> mx.array:
    """Unpack the rows ``idx`` picks.

    ``rows`` is ``[B, N, row_width(W)]`` and ``idx`` is ``[B, R, K]``; the
    result is ``[B, R, K, W]``.
    """
    batch, n_query, picks = idx.shape
    width = _vector_width(rows.shape[-1])
    if mx.default_device() != mx.gpu or batch != 1 or idx.size == 0:
        picked = mx.take_along_axis(
            rows[:, None], idx[..., None].astype(mx.int32), axis=2
        )
        return _unpack_ops(picked, dtype)
    kernel = _get_kernel(
        "ml5_kv_affine8_gather",
        ["rows", "idx"],
        ["out"],
        _UNPACK_SOURCE.replace("ROW_INDEX", "idx[size_t(r) * PICKS + j]"),
    )
    (out,) = kernel(
        inputs=[rows, idx.astype(mx.int32)],
        template=[("T_OUT", dtype), ("W", width), ("PICKS", picks)],
        grid=(width // _SPAN, picks, n_query),
        threadgroup=(width // _SPAN, 16, 1),
        output_shapes=[(1, n_query, picks, width)],
        output_dtypes=[dtype],
    )
    return out


def gather_rows(rows: list[mx.array], idx: mx.array, dtype: mx.Dtype) -> mx.array:
    """Read the rows several requests pick, each from its own ``rows[b]``.

    ``rows[b]`` is ``[1, N_b, W]`` or packed ``[1, N_b, row_width(W)]`` and
    ``idx`` is ``[B, R, K]``; the result is ``[B, R, K, W]``.
    """
    batch, n_query, picks = idx.shape
    packed = rows[0].dtype == mx.uint8
    width = _vector_width(rows[0].shape[-1]) if packed else rows[0].shape[-1]
    if mx.default_device() != mx.gpu or idx.size == 0 or width % _SPAN:
        return mx.concatenate(
            [
                gather(one, idx[b : b + 1], dtype)
                if packed
                else mx.take(one[0], idx[b : b + 1], axis=0)
                for b, one in enumerate(rows)
            ],
            axis=0,
        )
    if batch > _GATHER_ROWS_MAX:
        return mx.concatenate(
            [
                gather_rows(
                    rows[b : b + _GATHER_ROWS_MAX], idx[b : b + _GATHER_ROWS_MAX], dtype
                )
                for b in range(0, batch, _GATHER_ROWS_MAX)
            ],
            axis=0,
        )
    names = [f"rows{b}" for b in range(batch)]
    select = "".join(
        f"    if (thread_position_in_grid.z / R == {b}) rows = {name};\n"
        for b, name in enumerate(names[1:], 1)
    )
    source = _UNPACK_SOURCE if packed else _COPY_SOURCE
    kernel = _get_kernel(
        f"ml5_kv_{'affine8' if packed else 'plain'}_gather_rows{batch}",
        [*names, "idx"],
        ["out"],
        "    const device T_ROW* rows = rows0;\n"
        + select
        + source.replace("ROW_INDEX", "idx[size_t(r) * PICKS + j]"),
    )
    out_dtype = dtype if packed else rows[0].dtype
    (out,) = kernel(
        inputs=[*rows, idx.astype(mx.int32)],
        template=[
            ("T_ROW", rows[0].dtype),
            ("T_OUT", out_dtype),
            ("W", width),
            ("PICKS", picks),
            ("R", n_query),
        ],
        grid=(width // _SPAN, picks, batch * n_query),
        threadgroup=(width // _SPAN, 16, 1),
        output_shapes=[(batch, n_query, picks, width)],
        output_dtypes=[out_dtype],
    )
    return out
