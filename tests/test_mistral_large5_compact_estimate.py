# SPDX-License-Identifier: Apache-2.0
"""The packed size the memory check uses for ``compact_experts``."""

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx


class TestCompactionEstimate(unittest.TestCase):
    """The memory check's packed size, on a small geometry."""

    def setUp(self):
        from omlx.patches.mistral_large5 import compact_estimate

        self.est = est = compact_estimate
        self.saved = est.EXPERTS, est.CHANNELS, est.LATENT, est._cache_file
        est.EXPERTS, est.CHANNELS, est.LATENT = 4, 64, 32
        self.scratch = tempfile.TemporaryDirectory()
        cache = Path(self.scratch.name) / "cache" / "estimate.json"
        est._cache_file = lambda: cache
        est._saving.cache_clear()

    def tearDown(self):
        est = self.est
        est.EXPERTS, est.CHANNELS, est.LATENT, est._cache_file = self.saved
        est._saving.cache_clear()
        self.scratch.cleanup()

    def _checkpoint(self, root, live, *, scale=127, zero_code=0):
        """Four experts whose first ``live[e]`` channels carry weight."""
        import numpy as np

        e, c, n = 4, 64, 32
        w2 = np.full((e, n, c // 8), zero_code * 0x11111111, dtype=np.uint32)
        for expert, count in enumerate(live):
            for column in range(count):
                w2[expert, column % n, column // 8] |= np.uint32(2 << (4 * (column % 8)))
        prefix = "language_model.model.layers.3.mlp.switch_mlp."
        tensors = {
            prefix + "w1.weight": mx.zeros((e, c, n // 8), dtype=mx.uint32),
            prefix + "w1.scales": mx.full((e, c, n // 32), scale, dtype=mx.uint8),
            prefix + "w2.weight": mx.array(w2),
            prefix + "w2.scales": mx.full((e, n, c // 32), 127, dtype=mx.uint8),
        }
        mx.save_safetensors(str(root / "model.safetensors"), tensors)
        spec = {"mode": "mxfp4", "group_size": 32, "bits": 4}
        config = {
            "text_config": {
                "moe_latent_size": n,
                "moe_intermediate_size": c,
                "n_routed_experts": e,
                "num_experts_per_tok": 10,
            },
            "quantization": {
                "group_size": 64,
                "bits": 8,
                "mode": "affine",
                prefix + "w1": spec,
                prefix + "w2": spec,
            },
        }
        (root / "config.json").write_text(json.dumps(config))

    def _expected(self, widths):
        rows = sum(widths)
        full = 4 * 64
        return (full - rows) * (2 * 16 + 1) - 4 * (full + 4 * 4 + 4 + 1)

    def test_counts_live_channels_per_expert_rounded_to_eight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._checkpoint(root, [8, 9, 16, 1])
            saving = self.est.compaction_saving_bytes(root)
        self.assertEqual(saving, self._expected([8, 16, 16, 8]))
        self.assertGreater(saving, 0)

    def test_result_is_kept_until_a_shard_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._checkpoint(root, [8, 8, 8, 8])
            first = self.est.compaction_saving_bytes(root)
            self.est._saving.cache_clear()
            scan, self.est._layer = self.est._layer, None
            try:
                self.assertEqual(self.est.compaction_saving_bytes(root), first)
            finally:
                self.est._layer = scan
            self._checkpoint(root, [16, 16, 16, 16])
            self.assertEqual(
                self.est.compaction_saving_bytes(root), self._expected([16] * 4)
            )

    def test_negative_zero_codes_are_dead(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._checkpoint(root, [8, 8, 8, 8], zero_code=8)
            self.assertEqual(
                self.est.compaction_saving_bytes(root), self._expected([8] * 4)
            )

    def test_keeps_layers_the_packer_would_keep(self):
        for kwargs in (
            {"live": [64, 64, 64, 60]},  # under the saving threshold
            {"live": [8, 0, 8, 8]},  # an expert with no live channel
            {"live": [8, 8, 8, 8], "scale": 255},  # reserved scale value
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._checkpoint(root, **kwargs)
                self.assertEqual(self.est.compaction_saving_bytes(root), 0, kwargs)

    def test_other_layouts_and_missing_files_save_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(self.est.compaction_saving_bytes(root), 0)
            self._checkpoint(root, [8, 8, 8, 8])
            config = json.loads((root / "config.json").read_text())
            prefix = "language_model.model.layers.3.mlp.switch_mlp."
            config["quantization"][prefix + "w2"] = {
                "mode": "affine",
                "group_size": 64,
                "bits": 3,
            }
            (root / "config.json").write_text(json.dumps(config))
            self.assertEqual(self.est.compaction_saving_bytes(root), 0)
