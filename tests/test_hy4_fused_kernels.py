# SPDX-License-Identifier: Apache-2.0
"""Hy4's fused decode and short-verify kernels against their MLX paths."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402
from mlx_lm.models.cache import KVCache  # noqa: E402

from omlx.patches.deepseek_v4.switch_layers import SwitchGLU  # noqa: E402
from omlx.patches.hy_v4 import (  # noqa: E402
    fused,
    index_decode,
    language,
    mla_decode,
    moe_decode,
    router_topk,
)
from omlx.patches.hy_v4.flash import CompressedIndexer  # noqa: E402
from omlx.patches.hy_v4.layers import MoE, Router, hc_expand  # noqa: E402
from omlx.patches.hy_v4.model import ModelConfig  # noqa: E402
from omlx.patches.mlx_lm_mtp import cache_rollback  # noqa: E402
from tests.test_hy_v4 import _flash_config, _model  # noqa: E402

BF16_STEP = 2.0**-7  # relative size of one bf16 rounding step


@pytest.fixture
def gpu():
    if not mx.metal.is_available():
        pytest.skip("the fused kernels are Metal kernels")
    with mx.stream(mx.gpu):
        yield


@pytest.fixture
def forced():
    """Toggle the gate inside a test and restore the default afterwards."""
    yield fused.set_enabled
    fused.set_enabled(None)


def _f32(x):
    return np.array(x.astype(mx.float32))


def _bf16(rng, shape, scale=1.0):
    return mx.array(rng.standard_normal(shape) * scale, dtype=mx.bfloat16)


# --- gate -----------------------------------------------------------------


def test_gate_follows_override_exact_verify_and_environment(monkeypatch):
    monkeypatch.setattr(fused, "_supported", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    assert fused.enabled()
    # Exact verify promises decode's bits, so decode keeps the MLX path.
    monkeypatch.setattr(language, "EXACT_VERIFY", True)
    assert not fused.enabled()
    monkeypatch.setattr(language, "EXACT_VERIFY", False)
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    assert not fused.enabled()
    try:
        fused.set_enabled(True)
        assert fused.enabled()
        fused.set_enabled(False)
        monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
        assert not fused.enabled()
    finally:
        fused.set_enabled(None)

    monkeypatch.undo()
    measured = mx.metal.is_available() and (
        mx.device_info().get("architecture") in fused._GPUS
    )
    try:
        fused._supported.cache_clear()
        monkeypatch.delenv("OMLX_HY4_FUSED_KERNELS", raising=False)
        assert fused._supported() == measured
        fused._supported.cache_clear()
        monkeypatch.setenv("OMLX_HY4_FUSED_KERNELS", "0")
        assert not fused._supported()
    finally:
        fused._supported.cache_clear()


# --- router ---------------------------------------------------------------


@pytest.mark.parametrize("rows", [1, 5])
@pytest.mark.parametrize(("experts", "top", "norm"), [(512, 16, True), (256, 8, False)])
def test_router_kernels_match_the_mlx_chain(gpu, rows, experts, top, norm):
    rng = np.random.default_rng(experts + rows)
    x = _bf16(rng, (rows, 3072), 0.5)
    weight = _bf16(rng, (experts, 3072), 0.05)
    bias = mx.array(rng.standard_normal((experts,)) * 0.1, dtype=mx.float32)

    want = x.astype(mx.float32) @ weight.astype(mx.float32).T
    logits = router_topk.logits(x, weight)
    np.testing.assert_allclose(_f32(logits), _f32(want), rtol=0, atol=2e-5)

    inds, weights = router_topk.route(logits, bias, top, norm, 2.5)
    scores = mx.sigmoid(want)
    chosen = mx.argpartition(-(scores + bias), kth=top - 1, axis=-1)[..., :top]
    ref = mx.take_along_axis(scores, chosen, axis=-1)
    if norm:
        ref = ref / (ref.sum(axis=-1, keepdims=True) + 1e-20)
    ref = ref * 2.5
    assert inds.dtype == mx.uint32 and weights.dtype == mx.float32
    for r in range(rows):
        got = np.array(inds[r]).tolist()
        # Ascending expert ids: one row is its own pair order.
        assert got == sorted(got)
        by_expert = dict(zip(np.array(chosen[r]).tolist(), np.array(ref[r]).tolist()))
        assert set(got) == set(by_expert)
        np.testing.assert_allclose(
            np.array(weights[r]), [by_expert[e] for e in got], rtol=1e-5
        )


def test_router_module_routes_the_same_experts_fused_or_not(gpu, forced):
    config = _flash_config()
    config["text_config"].update(n_routed_experts=256, num_experts_per_tok=6)
    router = Router(ModelConfig.from_dict(config).text_config)
    rng = np.random.default_rng(0)
    router.weight = _bf16(rng, router.weight.shape, 0.3)
    router.e_score_correction_bias = mx.array(
        rng.standard_normal((256,)) * 0.1, dtype=mx.float32
    )
    x = _bf16(rng, (3, router.weight.shape[1]))

    forced(False)
    ref_inds, ref_w = router(x)
    forced(True)
    assert router.fused_ready(x)
    inds, weights = router(x)
    # fp32 rows, 3D inputs and grouped routing keep the MLX path.
    assert not router.fused_ready(x.astype(mx.float32))
    assert not router.fused_ready(x[None])
    for r in range(3):
        ref = dict(zip(np.array(ref_inds[r]).tolist(), np.array(ref_w[r]).tolist()))
        got = dict(zip(np.array(inds[r]).tolist(), np.array(weights[r]).tolist()))
        assert set(got) == set(ref)
        np.testing.assert_allclose(
            [got[e] for e in ref], list(ref.values()), rtol=1e-4
        )


# --- compressed indexer ---------------------------------------------------


def _reference_slots(q, w, pooled, start, ratio, keep, scale):
    rows, total = q.shape[2], start + q.shape[2]
    count = total // ratio
    keys = _f32(pooled)[0, ratio - 1 :: ratio][:count]
    out = []
    for r in range(rows):
        own = (start + r) // ratio
        visible = min(own, count)
        qf, wf = _f32(q)[0, :, r], _f32(w)[0, r] * scale
        scores = (np.maximum(qf @ keys.T, 0) * wf[:, None]).sum(0)
        best = np.argsort(-scores[:visible], kind="stable")[: min(keep, visible)]
        out.append((set(best.tolist()), own))
    return out, total


@pytest.mark.parametrize(
    ("start", "rows", "keep"),
    [
        (2048, 1, 511),  # the first selection past the top-k
        (3003, 6, 511),
        (40002, 5, 511),  # thousands of groups
        (41, 3, 511),  # fewer closed groups than the kernel keeps
        (30, 1, 3),
        (130, 8, 15),
    ],
)
def test_index_select_matches_a_full_sort(gpu, start, rows, keep):
    rng = np.random.default_rng(start)
    heads, dim, ratio = 16, 128, 4
    total = start + rows
    q = _bf16(rng, (1, heads, rows, dim), 0.5)
    w = _bf16(rng, (1, rows, heads))
    pooled = _bf16(rng, (1, total, dim), 0.5)
    scale = heads**-0.5 * dim**-0.5

    out = np.array(index_decode.select(q, w, pooled, start, ratio, keep, scale))
    assert out.shape == (1, 1, rows, (keep + 1) * ratio) and out.dtype == np.int32
    want, total = _reference_slots(q, w, pooled, start, ratio, keep, scale)
    for r, (groups, own) in enumerate(want):
        slots = out[0, 0, r].reshape(keep + 1, ratio)
        # Every pick is a whole group of consecutive slots.
        assert (slots[:, 1:] - slots[:, :1] == np.arange(1, ratio)).all()
        picked = [int(s) // ratio for s in slots[:keep, 0] if s < total]
        assert len(picked) == len(set(picked))
        assert set(picked) == groups
        # Unused picks point past the cache; the row's own group comes last.
        assert all(s >= total for s in slots[len(picked) : keep, 0])
        assert slots[keep, 0] == own * ratio


def _indexer(topk=64):
    config = _flash_config()
    config["text_config"].update(index_topk=topk)
    indexer = CompressedIndexer(ModelConfig.from_dict(config).text_config)
    rng = np.random.default_rng(7)
    indexer.update(
        tree_unflatten(
            [
                (k, mx.array(rng.standard_normal(v.shape) * 0.3, dtype=v.dtype))
                for k, v in tree_flatten(indexer.parameters())
            ]
        )
    )
    return indexer


def _run_indexer(indexer, chunks, flag, forced, seed=3):
    rng = np.random.default_rng(seed)
    hidden = indexer.token_key_projection.weight.shape[1]
    rank = indexer.query_projection.weight.shape[1]
    cache, picks = KVCache(), []
    for rows in chunks:
        x, qr = _bf16(rng, (1, rows, hidden)), _bf16(rng, (1, rows, rank))
        # Prefill always takes the MLX path; the short calls are under test.
        forced(flag and rows <= fused.MAX_ROWS)
        picks.append(indexer(x, qr, None, cache))
        mx.eval(picks[-1], cache.state)
    return picks, cache


@pytest.mark.parametrize("chunks", [[96, 1, 1, 1, 1, 1], [61, 5, 3, 6, 1, 2], [3, 2, 4]])
def test_indexer_fused_rows_select_what_the_mlx_path_selects(gpu, forced, chunks):
    indexer = _indexer()
    indexer.set_dtype(mx.bfloat16)
    assert index_decode.supports(indexer)
    ref, ref_cache = _run_indexer(indexer, chunks, False, forced)
    got, cache = _run_indexer(indexer, chunks, True, forced)

    # Token keys are the same kernels; pooled keys differ by rounding only.
    np.testing.assert_array_equal(_f32(cache.keys), _f32(ref_cache.keys))
    a, b = _f32(ref_cache.state[1]), _f32(cache.state[1])
    assert ((a == 0).all(-1) == (b == 0).all(-1)).all()
    np.testing.assert_allclose(b, a, rtol=4 * BF16_STEP, atol=1e-3)

    seen = sum(chunks[:1])
    for rows, want, have in zip(chunks[1:], ref[1:], got[1:]):
        total = seen + rows
        assert (want is None) == (have is None)
        if want is not None:
            assert have.shape == want.shape and have.dtype == mx.int32
            for r in range(rows):
                # Attention keeps slots up to the row's own position.
                limit = seen + r
                a = {int(v) for v in np.array(want[0, 0, r]) if v <= limit}
                b = {int(v) for v in np.array(have[0, 0, r]) if v <= limit}
                assert a == b
        seen = total


def test_indexer_keeps_the_mlx_path_outside_the_kernels_reach(gpu, forced):
    indexer = _indexer()
    indexer.set_dtype(mx.bfloat16)
    calls = []
    original = indexer._rows_fused
    indexer._rows_fused = lambda *a: calls.append(1) or original(*a)
    rng = np.random.default_rng(0)
    hidden = indexer.token_key_projection.weight.shape[1]
    rank = indexer.query_projection.weight.shape[1]
    forced(True)

    def call(rows, batch=1, dtype=mx.bfloat16, cache="new"):
        x = _bf16(rng, (batch, rows, hidden)).astype(dtype)
        qr = _bf16(rng, (batch, rows, rank)).astype(dtype)
        indexer(x, qr, None, KVCache() if cache == "new" else cache)
        return len(calls)

    assert call(1) == 1
    assert call(fused.MAX_ROWS) == 2
    assert call(fused.MAX_ROWS + 1) == 2  # prefill
    assert call(2, batch=2) == 2  # batched requests
    assert call(1, cache=None) == 2
    forced(False)
    assert call(1) == 2

    # Quantized pooling weights are not what the kernel reads.
    indexer.key_value_projection = indexer.key_value_projection.to_quantized(
        group_size=32, bits=8
    )
    assert not index_decode.supports(indexer)


# --- MLA decode attention -------------------------------------------------


def _attention_reference(q_latent, q_pe, latent, k_pe, topk, sinks, scale):
    q, qp = _f32(q_latent)[0, :, 0], _f32(q_pe)[0, :, 0]
    lat, pe = _f32(latent)[0, 0], _f32(k_pe)[0, 0]
    if topk is not None:
        index = np.array(topk).reshape(-1)
        index = index[(index >= 0) & (index < lat.shape[0])]
        lat, pe = lat[index], pe[index]
    scores = (q @ lat.T + qp @ pe.T) * scale
    sink = _f32(sinks.astype(mx.bfloat16))[:, None]
    full = np.concatenate([scores, sink], axis=-1).astype(np.float64)
    full -= full.max(-1, keepdims=True)
    probs = np.exp(full)
    probs /= probs.sum(-1, keepdims=True)
    return probs[:, :-1] @ lat


@pytest.mark.parametrize(
    ("heads", "rows", "picks"),
    [
        (32, 3001, 2048),  # sparse layer: indexed rows, some picks unused
        (32, 700, None),  # sparse layer below the top-k
        (64, 512, None),  # sliding window
        (64, 37, None),  # a window still filling, not a whole tile
        (64, 8, None),
        (32, 1, None),  # the first decode step after a one-token prompt
    ],
)
def test_mla_decode_matches_fp32_attention(gpu, heads, rows, picks):
    rng = np.random.default_rng(heads + rows)
    q_latent, q_pe = _bf16(rng, (1, heads, 1, 512), 0.3), _bf16(rng, (1, heads, 1, 64), 0.3)
    latent, k_pe = _bf16(rng, (1, 1, rows, 512), 0.3), _bf16(rng, (1, 1, rows, 64), 0.3)
    sinks = mx.array(rng.standard_normal((heads,)), dtype=mx.float32)
    topk = None
    if picks:
        index = rng.permutation(rows)[:picks].astype(np.int32)
        index[::7] = rows + 5  # unused picks point past the cache
        topk = mx.array(index).reshape(1, 1, 1, picks)
    assert mla_decode.eligible(q_latent, q_pe, latent, k_pe, None)

    out = mla_decode.attend(q_latent, q_pe, latent, k_pe, topk, sinks, 0.0625)
    assert out.shape == (1, heads, 1, 512) and out.dtype == mx.bfloat16
    want = _attention_reference(q_latent, q_pe, latent, k_pe, topk, sinks, 0.0625)
    got = _f32(out)[0, :, 0]
    # One bf16 rounding of the result.
    np.testing.assert_allclose(
        got, want, rtol=BF16_STEP, atol=BF16_STEP * np.abs(want).max() / 64
    )


def test_mla_decode_declines_other_shapes(gpu):
    rng = np.random.default_rng(0)
    q, qp = _bf16(rng, (1, 32, 1, 512)), _bf16(rng, (1, 32, 1, 64))
    lat, pe = _bf16(rng, (1, 1, 40, 512)), _bf16(rng, (1, 1, 40, 64))
    assert mla_decode.eligible(q, qp, lat, pe, None)
    assert not mla_decode.eligible(q, qp, lat, pe, mx.ones((1, 1, 1, 40), dtype=mx.bool_))
    assert not mla_decode.eligible(q[:, :16], qp[:, :16], lat, pe, None)
    assert not mla_decode.eligible(
        mx.concatenate([q, q], axis=2), mx.concatenate([qp, qp], axis=2), lat, pe, None
    )
    assert not mla_decode.eligible(q.astype(mx.float32), qp, lat, pe, None)
    assert not mla_decode.eligible(q[..., :256], qp, lat[..., :256], pe, None)
    assert not mla_decode.eligible(
        mx.concatenate([q, q]), mx.concatenate([qp, qp]), lat, pe, None
    )


# --- sublayer tail --------------------------------------------------------


def test_weighted_sum_matches_fp32(gpu):
    rng = np.random.default_rng(1)
    values = _bf16(rng, (1, 16, 1536))
    weights = mx.array(rng.random((1, 16)), dtype=mx.float32)
    got = moe_decode.weighted_sum(values, weights)
    assert got.shape == (1, 1536) and got.dtype == mx.bfloat16
    want = (_f32(values)[0] * np.array(weights)[0][:, None]).sum(0)
    np.testing.assert_allclose(_f32(got)[0], want, rtol=BF16_STEP, atol=1e-3)


@pytest.mark.parametrize("two_branches", [False, True])
def test_tail_matches_add_norm_and_stream_update(gpu, two_branches):
    rng = np.random.default_rng(2)
    d, hc = 3072, 4
    a, b = _bf16(rng, (1, d)), _bf16(rng, (1, d))
    norm = nn.RMSNorm(d, eps=1e-6)
    norm.weight = _bf16(rng, (d,), 0.5) + 1
    streams = _bf16(rng, (1, 1, hc, d))
    post = mx.array(rng.random((1, 1, hc)), dtype=mx.float32)
    assert moe_decode.tail_eligible(streams)
    assert not moe_decode.tail_eligible(streams.astype(mx.float32))
    assert not moe_decode.tail_eligible(mx.concatenate([streams, streams], axis=1))

    got = moe_decode.tail(a, b if two_branches else None, norm, streams, post)
    update = norm((a + b) if two_branches else a).reshape(1, 1, d)
    want = hc_expand(update, streams, post)
    assert got.shape == want.shape and got.dtype == mx.bfloat16
    got, want = _f32(got), _f32(want)
    # Same rounding points as the MLX path; only the norm's reduction order
    # differs, which moves a result by at most one step.
    assert (got != want).mean() < 0.02
    np.testing.assert_allclose(got, want, rtol=2 * BF16_STEP, atol=1e-4)


def test_silu_mul_matches_the_mlp_activation(gpu):
    rng = np.random.default_rng(3)
    gate, up = _bf16(rng, (1, 1536), 2), _bf16(rng, (1, 1536))
    np.testing.assert_array_equal(
        _f32(moe_decode.silu_mul(gate, up)), _f32(nn.silu(gate) * up)
    )


# --- wiring ---------------------------------------------------------------


def test_moe_decode_parts_match_the_mlx_forward(gpu, forced):
    config = _flash_config()
    config["text_config"].update(
        hidden_size=1024,
        moe_intermediate_size=1536,
        routed_expert_hidden_size=1536,
        n_routed_experts=24,
        num_experts_per_tok=16,
    )
    mx.random.seed(5)
    mlp = MoE(ModelConfig.from_dict(config).text_config)
    mlp.update(
        tree_unflatten(
            [
                (k, mx.random.normal(v.shape) * v.shape[-1] ** -0.5)
                for k, v in tree_flatten(mlp.parameters())
                if v.ndim > 1
            ]
        )
    )
    mlp.set_dtype(mx.bfloat16)
    for name in ("gate_proj", "up_proj", "down_proj"):
        switch = mlp.switch_mlp
        switch[name] = switch[name].to_quantized(group_size=64, bits=6)
    mlp.eval()
    x = (mx.random.normal((1, 1, 1024))).astype(mx.bfloat16)
    streams = (mx.random.normal((1, 1, 4, 1024))).astype(mx.bfloat16)
    post = mx.random.uniform(shape=(1, 1, 4))

    forced(False)
    want = _f32(hc_expand(mlp(x), streams, post))
    forced(True)
    parts = mlp.decode_parts(x)
    assert parts is not None
    got = _f32(moe_decode.tail(*parts, mlp.combine_output_norm, streams, post))
    np.testing.assert_allclose(got, want, rtol=0, atol=4 * BF16_STEP * np.abs(want).max())
    assert np.abs(got - want).mean() < BF16_STEP * np.abs(want).mean()

    # Several rows, fp32 rows and unquantized experts stay on the MLX path.
    assert mlp.decode_parts(mx.concatenate([x, x], axis=1)) is None
    assert mlp.decode_parts(x.astype(mx.float32)) is None
    mlp.switch_mlp.gate_proj = SwitchGLU(1536, 1536, 24).gate_proj
    assert mlp.decode_parts(x) is None


def _wide_model(calm=False):
    """Six layers at the widths the kernels are built for.

    ``calm`` leaves no discrete routing or slot selection, so only rounding
    separates the fused and the MLX arithmetic.
    """
    config = _flash_config()
    text = config["text_config"]
    text.update(
        hidden_size=1024,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        num_attention_heads=32,
        swa_num_attention_heads=64,
        n_routed_experts=256,
        num_experts_per_tok=16,
    )
    if calm:
        text.update(n_routed_experts=4, num_experts_per_tok=4, index_topk=64)
    for params in text["rope_parameters"].values():
        params["mrope_section"] = [16, 8, 8]
    model = _model(config)
    model.set_dtype(mx.bfloat16)
    return model.language_model


def _spies(monkeypatch):
    calls = {}
    for module, name in (
        (router_topk, "route"),
        (index_decode, "select"),
        (index_decode, "encode"),
        (mla_decode, "attend"),
        (moe_decode, "tail"),
    ):
        original = getattr(module, name)

        def spy(*args, _original=original, _name=name, **kwargs):
            calls[_name] = calls.get(_name, 0) + 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, spy)
    return calls


_PROMPT = np.random.default_rng(9).integers(10, 300, size=30)


def _steps(lm, flag, forced, blocks, armed=False):
    cache = lm.make_cache()
    forced(False)
    mx.eval(lm(mx.array(_PROMPT[None]), cache=cache).logits)
    forced(flag)
    language.set_dspark_verify_armed(armed)
    cache_rollback.set_undo_armed(armed)
    outs = []
    try:
        for block in blocks:
            logits = lm(mx.array(block), cache=cache).logits
            mx.eval(logits)
            outs.append(_f32(logits))
    finally:
        language.set_dspark_verify_armed(False)
        cache_rollback.set_undo_armed(False)
    return np.concatenate(outs, axis=1)


def _one_call(lm, forced, tokens):
    """The same tokens after the prompt in one MLX forward."""
    forced(False)
    ids = np.concatenate([_PROMPT, np.array(tokens).reshape(-1)])
    logits = lm(mx.array(ids[None]), cache=lm.make_cache()).logits
    return _f32(logits)[:, len(_PROMPT) :]


def _gap(a, b):
    return float(np.abs(a - b).mean())


# A random bf16 model amplifies rounding: its own one-token and one-call
# logits differ by a few percent of their spread. The fused kernels must stay
# within that floor; a wiring error moves the logits by their whole spread.


def test_one_token_decode_runs_attention_and_tails_on_the_fused_kernels(
    gpu, forced, monkeypatch
):
    lm = _wide_model(calm=True)
    layers = len(lm.layers)
    tokens = [[[int(t)]] for t in np.random.default_rng(1).integers(10, 300, size=6)]
    want = _steps(lm, False, forced, tokens)
    floor = _gap(want, _one_call(lm, forced, tokens))
    calls = _spies(monkeypatch)
    got = _steps(lm, True, forced, tokens)

    # Attention and its output tail on every layer; four unquantized experts
    # keep routing and the MoE on the MLX path. Below the top-k the indexer
    # only pools the keys of the groups that close (two of slots 30 to 35).
    sparse = sum(layer.self_attn.index_module is not None for layer in lm.layers)
    assert calls == {
        "attend": layers * len(tokens),
        "tail": layers * len(tokens),
        "encode": 2 * sparse,
    }
    assert _gap(got, want) < 2 * floor
    assert _gap(got, want) < 0.05 * want.std()

    # Two requests at once keep the MLX path.
    calls.clear()
    forced(True)
    cache = lm.make_cache()
    mx.eval(lm(mx.array([[11, 12, 13], [14, 15, 16]]), cache=cache).logits)
    mx.eval(lm(mx.array([[17], [18]]), cache=cache).logits)
    assert not calls


def test_one_token_decode_routes_and_selects_on_the_fused_kernels(
    gpu, forced, monkeypatch
):
    lm = _wide_model()
    layers = len(lm.layers)
    sparse = sum(layer.self_attn.index_module is not None for layer in lm.layers)
    tokens = [[[int(t)]] for t in np.random.default_rng(1).integers(10, 300, size=6)]
    want = _steps(lm, False, forced, tokens)
    floor = _gap(want, _one_call(lm, forced, tokens))
    calls = _spies(monkeypatch)
    got = _steps(lm, True, forced, tokens)

    assert calls["attend"] == calls["tail"] == layers * len(tokens)
    assert calls["route"] == (layers - 1) * len(tokens)
    assert calls["select"] == sparse * len(tokens)
    # Slots 30 to 35: two of them close a group.
    assert calls["encode"] == 2 * sparse
    assert _gap(got, want) < 3 * floor


def test_draft_verify_blocks_route_and_select_on_the_fused_kernels(
    gpu, forced, monkeypatch
):
    lm = _wide_model()
    sparse = sum(layer.self_attn.index_module is not None for layer in lm.layers)
    rng = np.random.default_rng(2)
    blocks = [rng.integers(10, 300, size=(1, 5)).tolist() for _ in range(3)]
    want = _steps(lm, False, forced, blocks, armed=True)
    floor = _gap(want, _one_call(lm, forced, blocks))
    calls = _spies(monkeypatch)
    got = _steps(lm, True, forced, blocks, armed=True)

    # Routing and slot selection only: a block's attention and tails stay on
    # the compiled verify path.
    assert calls == {
        "route": (len(lm.layers) - 1) * len(blocks),
        "select": sparse * len(blocks),
        "encode": sparse * len(blocks),
    }
    assert _gap(got, want) < 3 * floor


def test_exact_verify_keeps_decode_on_the_mlx_path(gpu, monkeypatch):
    lm = _wide_model()
    calls = _spies(monkeypatch)
    monkeypatch.setattr(fused, "_supported", lambda: True)
    monkeypatch.setattr(language, "EXACT_VERIFY", True)
    cache = lm.make_cache()
    mx.eval(lm(mx.array([[11, 12, 13, 14]]), cache=cache).logits)
    mx.eval(lm(mx.array([[15]]), cache=cache).logits)
    assert not calls
