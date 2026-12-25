# SPDX-License-Identifier: Apache-2.0
"""Short, batched Hy4 draft verification on the validated Metal backend."""

from contextlib import contextmanager
from functools import cache
from threading import local

import mlx.core as mx

from . import exact

_state = local()
# Rows of one request's short verify block.
MAX_ROWS = 6


def set_armed(flag: bool) -> None:
    _state.armed = flag


def armed() -> bool:
    """Whether a regular Lightning MTP target verify forward is active."""
    return getattr(_state, "armed", False) and not exact.armed()


@cache
def _supported_gpu() -> bool:
    return mx.device_info().get("architecture") in ("applegpu_g17s", "applegpu_g17d")


def short_gpu_verify(rows: int) -> bool:
    """Regular short verification, independent of the native kernel version."""
    return 2 <= rows <= MAX_ROWS and armed() and mx.default_device() == mx.gpu


def eligible(rows: int) -> bool:
    return short_gpu_verify(rows) and _supported_gpu()


SHARED_ROWS = 24


@contextmanager
def shared_rows(rows: int):
    """Several requests' verify blocks in one forward: ``rows`` rows in all."""
    _state.shared = rows
    try:
        yield
    finally:
        _state.shared = 0


def rows_eligible(rows: int) -> bool:
    """``eligible`` for a step that treats every row alone, such as the experts."""
    if rows == getattr(_state, "shared", 0):
        return armed() and mx.default_device() == mx.gpu and _supported_gpu()
    return eligible(rows)
