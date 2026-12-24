# SPDX-License-Identifier: Apache-2.0
"""Gate for Hy4's fused one-row decode and short-verify kernels.

One-token decode on Hy4 Flash issues a few thousand Metal kernels, most of
them small steps between the weight reads, and their launch overhead is a
large part of a decode step. The modules behind this gate (``router_topk``,
``index_decode``, ``mla_decode``, ``moe_decode``) replace chains of those
steps with one or two kernels each. Their results differ from the MLX path by
rounding (fp32 reductions in a different order), so they stay off whenever
decode-exact verification is enabled, and off on GPUs they were not measured
on.

``OMLX_HY4_FUSED_KERNELS=0`` turns them off.
"""

from __future__ import annotations

import os
import sys
from functools import cache

import mlx.core as mx

_ENV = "OMLX_HY4_FUSED_KERNELS"
_GPUS = ("applegpu_g17s", "applegpu_g17d")
# Decode rows and draft-verify blocks. Prefill keeps the MLX path.
MAX_ROWS = 8
_override: bool | None = None


@cache
def _supported() -> bool:
    return (
        os.environ.get(_ENV, "1") != "0"
        and mx.metal.is_available()
        and mx.device_info().get("architecture") in _GPUS
    )


def set_enabled(flag: bool | None) -> None:
    """Force the kernels on or off (tests, benchmarks); None restores the default."""
    global _override
    _override = flag


def enabled() -> bool:
    if _override is not None:
        return _override
    language = sys.modules.get(f"{__package__}.language")
    if language is not None and getattr(language, "EXACT_VERIFY", False):
        # Exact verify promises decode's bits; decode must stay on the MLX path.
        return False
    return _supported() and mx.default_device() == mx.gpu
