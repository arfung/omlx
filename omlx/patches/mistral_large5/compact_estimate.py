# SPDX-License-Identifier: Apache-2.0
"""Bytes that load-time expert compaction frees, read from the checkpoint.

The memory check runs before a load, so it cannot ask the packer. This module
applies the packer's rules (``compact_pack.pack_experts``) to the routed
experts on disk: a channel is live when any down-projection row holds a
non-zero E2M1 code in its column, each expert keeps its live channels rounded
up to eight, and a layer is packed only when that saves ``MIN_SAVING`` of its
routed expert bytes. It needs no MLX. Reading every down projection takes
about 20 s for Flash, so the result is kept per checkpoint under the base
path's cache directory.
"""

from __future__ import annotations

import json
import logging
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Routed experts of Flash: the only geometry the packer takes.
EXPERTS, CHANNELS, LATENT = 512, 7168, 1536
# The load passes this to ``pack_experts``.
MIN_SAVING = 0.10
_SPEC = {"mode": "mxfp4", "group_size": 32, "bits": 4}
_DTYPES = {"U32": np.uint32, "U8": np.uint8}
_CACHE_NAME = "mistral_large5_compact.json"


def _shapes() -> dict[str, tuple[str, list[int]]]:
    # MXFP4, group 32: eight codes a word, one scale byte per 32 inputs.
    return {
        "w1.weight": ("U32", [EXPERTS, CHANNELS, LATENT // 8]),
        "w1.scales": ("U8", [EXPERTS, CHANNELS, LATENT // 32]),
        "w2.weight": ("U32", [EXPERTS, LATENT, CHANNELS // 8]),
        "w2.scales": ("U8", [EXPERTS, LATENT, CHANNELS // 32]),
    }


def layer_saving(widths: np.ndarray) -> int:
    """Bytes one layer frees when its experts keep ``widths`` channels each.

    Mirrors ``compact_pack._meets_threshold``: a dropped channel frees an
    up-projection row with its scales and a down-projection column, the packed
    layout adds ranks, segments and offsets, and the down-projection scales stay.
    """
    full = EXPERTS * CHANNELS
    rows = int(widths.sum())
    if len(widths) != EXPERTS or int(widths.min()) == 0:
        return 0
    row_bytes = LATENT // 8 * 4 + LATENT // 32
    column_bytes = LATENT // 8 * 4
    metadata = 4 * (full + EXPERTS * (CHANNELS // 16) + EXPERTS + 1)
    saved = (full - rows) * (row_bytes + column_bytes) - metadata
    original = full * (row_bytes + column_bytes + LATENT // 32)
    return saved if saved > 0 and saved / original >= MIN_SAVING else 0


def _index(root: Path) -> dict[str, tuple[Path, int, str, list[int]]]:
    out = {}
    for shard in sorted(root.glob("*.safetensors")):
        with open(shard, "rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
        for name, info in header.items():
            if ".mlp.switch_mlp." in name and name.startswith("language_model.model."):
                out[name] = (
                    shard,
                    8 + size + info["data_offsets"][0],
                    info["dtype"],
                    info["shape"],
                )
    return out


def _candidates(config: dict) -> list[str]:
    text = config.get("text_config") or {}
    quant = config.get("quantization") or {}
    if (
        text.get("moe_latent_size") != LATENT
        or text.get("moe_intermediate_size") != CHANNELS
        or text.get("n_routed_experts") != EXPERTS
        or text.get("num_experts_per_tok") != 10
        or text.get("activation_tanh_clamp_scale", 16.0) != 16.0
    ):
        return []
    default = {key: quant.get(key) for key in _SPEC}
    prefixes = sorted(
        {
            key.rsplit(".", 1)[0] + "."
            for key in quant
            if key.startswith("language_model.model.layers.")
            and key.endswith((".mlp.switch_mlp.w1", ".mlp.switch_mlp.w2"))
        }
    )
    return [
        prefix
        for prefix in prefixes
        if all(quant.get(prefix + name, default) == _SPEC for name in ("w1", "w2"))
    ]


def _layer(index: dict, prefix: str) -> int:
    tensors = {}
    for name, (dtype, shape) in _shapes().items():
        entry = index.get(prefix + name)
        if entry is None or entry[2] != dtype or entry[3] != shape:
            return 0
        tensors[name] = np.memmap(
            entry[0], dtype=_DTYPES[dtype], mode="r", offset=entry[1], shape=tuple(shape)
        )
    # The packer keeps a bank whose scales reach the reserved top value.
    if any(int(tensors[name].max()) == 255 for name in ("w1.scales", "w2.scales")):
        return 0
    w2 = tensors["w2.weight"]
    widths = np.empty(EXPERTS, dtype=np.int64)
    for lo in range(0, EXPERTS, 16):
        words = np.bitwise_or.reduce(w2[lo : lo + 16], axis=1)
        # E2M1 codes 0 and 8 are both zero: only the low three bits count.
        nibbles = (words[..., None] >> (np.arange(8, dtype=np.uint32) * 4)) & 7
        live = (nibbles != 0).sum(axis=(1, 2))
        widths[lo : lo + 16] = (live + 7) // 8 * 8
    return layer_saving(widths)


def _cache_file() -> Path | None:
    try:
        from ...settings import get_settings

        return Path(get_settings().base_path) / "cache" / _CACHE_NAME
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        # Outside a server there are no settings, and so no cache.
        return None


def _read_cache(root: str, stamp: list) -> int | None:
    file = _cache_file()
    try:
        entry = json.loads(file.read_text(encoding="utf-8"))[root]
        if entry["stamp"] == stamp:
            return int(entry["saving"])
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _write_cache(root: str, stamp: list, saving: int) -> None:
    file = _cache_file()
    if file is None:
        return
    try:
        try:
            entries = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            entries = {}
        entries[root] = {"stamp": stamp, "saving": saving}
        file.parent.mkdir(parents=True, exist_ok=True)
        scratch = file.with_suffix(f".{os.getpid()}.tmp")
        scratch.write_text(json.dumps(entries), encoding="utf-8")
        os.replace(scratch, file)
    except OSError as exc:
        logger.debug("Could not store the compaction estimate: %s", exc)


@lru_cache(maxsize=8)
def _saving(root: str, stamp: tuple) -> int:
    path = Path(root)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    prefixes = _candidates(config)
    if not prefixes:
        return 0
    listed = [list(item) for item in stamp]
    cached = _read_cache(root, listed)
    if cached is not None:
        return cached
    index = _index(path)
    with ThreadPoolExecutor(6) as pool:
        saving = sum(pool.map(lambda prefix: _layer(index, prefix), prefixes))
    logger.info(
        "Expert compaction would free %.2f GiB of %s", saving / 2**30, path.name
    )
    _write_cache(root, listed, saving)
    return saving


def compaction_saving_bytes(model_path: str | Path) -> int:
    """Bytes the loader's expert packing frees for the checkpoint at ``model_path``.

    Zero when the checkpoint does not qualify or cannot be read. The first call
    for a checkpoint reads every routed down projection; later calls are free
    until a shard changes.
    """
    try:
        path = Path(model_path).resolve()
        stamp = tuple(
            (shard.name, shard.stat().st_size, shard.stat().st_mtime_ns)
            for shard in sorted(path.glob("*.safetensors"))
        )
        return _saving(str(path), stamp)
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return 0
