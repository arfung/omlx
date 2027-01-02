# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5: batches that keep each request's sparse cache as its own row."""

import mlx.core as mx
import pytest
from mlx_lm.models.cache import CacheList
from test_mistral_large5 import _tiny_config

from omlx.patches.mistral_large5.model import Model
from omlx.patches.mistral_large5.rows_cache import SparseRows
from omlx.patches.mistral_large5.sparse_mqa import MistralSparseMQAAttention
from omlx.patches.mlx_lm_mtp.batch_generator import _merge_row_caches
from omlx.scheduler import _extend_cache_layer, _patched_merge_caches

PREFIXES = ([3, 7, 11, 19, 23, 5, 9, 41, 2, 17, 8, 60], [44, 6, 13, 90, 31])
BLOCKS = ([15, 21, 29, 37], [50, 51, 52, 53])
TOL = 1e-4


@pytest.fixture
def lm():
    mx.random.seed(123)
    model = Model(_tiny_config(index_topk=4)).language_model
    model.attach_mtp()
    model.configure_mtp(True)
    mx.eval(model.parameters())
    return model


def _prefilled(lm, prefix):
    cache = lm.make_cache()
    lm(mx.array([prefix], dtype=mx.int32), cache=cache)
    return cache


def _sparse_layers(cache):
    return [c for c in cache if type(c) in (CacheList, SparseRows)]


def test_a_request_cache_stays_a_plain_cache_list_and_is_marked(lm):
    cache = _prefilled(lm, PREFIXES[0])
    sparse = _sparse_layers(cache)
    assert sparse and all(type(c) is CacheList for c in sparse)
    assert all(c._omlx_rows is SparseRows for c in sparse)


def test_admission_charges_no_padding_for_rows(lm):
    sparse = _sparse_layers(lm.make_cache())
    leaves = [leaf for c in sparse for leaf in c.caches]
    assert leaves and all(leaf.unpadded_rows(3, 40_000) for leaf in leaves)
    lm.configure_mtp(False)
    plain = [leaf for c in _sparse_layers(lm.make_cache()) for leaf in c.caches]
    assert not any(hasattr(leaf, "unpadded_rows") for leaf in plain)


def test_lightning_mtp_turns_batch_drafting_on(lm):
    assert lm._omlx_mtp_multi_request is True
    assert lm._omlx_mtp_batch_rollback is True
    lm.configure_mtp(False)
    assert lm._omlx_mtp_multi_request is False
    assert not any(hasattr(c, "_omlx_rows") for c in _prefilled(lm, PREFIXES[0]))


def test_without_lightning_mtp_batches_stay_padded(lm):
    lm.configure_mtp(False)
    caches = [_prefilled(lm, p) for p in PREFIXES]
    assert not any(hasattr(c, "_omlx_rows") for c in caches[0])
    merged = _patched_merge_caches(caches)
    assert not any(type(c) is SparseRows for c in merged)


@pytest.mark.parametrize("join", ["merge", "extend", "mtp_merge"])
def test_joined_batch_step_matches_each_request_alone(lm, join):
    refs = [_prefilled(lm, p) for p in PREFIXES]
    rows = [_prefilled(lm, p) for p in PREFIXES]
    live = [_sparse_layers(c) for c in rows]
    if join == "merge":
        batch = _patched_merge_caches([list(c) for c in rows])
    elif join == "extend":
        batch = [_extend_cache_layer(a, b) for a, b in zip(rows[0], rows[1])]
    else:
        batch = _merge_row_caches(rows)
    sparse = _sparse_layers(batch)
    assert sparse and all(type(c) is SparseRows for c in sparse)
    # No copy: the batch holds the requests' own caches.
    assert all(s.rows[i] is live[i][n] for n, s in enumerate(sparse) for i in (0, 1))
    assert sparse[0].offset.tolist() == [len(p) for p in PREFIXES]

    block = mx.array(BLOCKS, dtype=mx.int32)
    for width in (1, 3):
        step = block[:, :width] if width == 1 else block[:, 1:]
        got = lm(step, cache=batch, return_hidden=width > 1).logits
        for i, ref in enumerate(refs):
            want = lm(step[i : i + 1], cache=ref, return_hidden=width > 1).logits
            assert mx.max(mx.abs(got[i : i + 1] - want)).item() < TOL


def test_joined_batch_step_packs_each_request_its_own_8bit_rows():
    mx.random.seed(123)
    lm = Model(_tiny_config(index_topk=4, head_dim=64)).language_model
    lm.attach_mtp()
    lm.configure_mtp(True)
    lm.configure_kv_affine8(True)
    mx.eval(lm.parameters())
    refs = [_prefilled(lm, p) for p in PREFIXES]
    batch = _patched_merge_caches([_prefilled(lm, p) for p in PREFIXES])

    block = mx.array(BLOCKS, dtype=mx.int32)
    for width in (1, 3):
        step = block[:, :width] if width == 1 else block[:, 1:]
        got = lm(step, cache=batch, return_hidden=width > 1).logits
        for i, ref in enumerate(refs):
            want = lm(step[i : i + 1], cache=ref, return_hidden=width > 1).logits
            # Batched and lone projections differ in the last float bits,
            # which can move a code by one.
            assert mx.max(mx.abs(got[i : i + 1] - want)).item() < 0.03
    (sparse,) = _sparse_layers(batch)
    assert [row.caches[0].keys.dtype for row in sparse.rows] == [mx.uint8, mx.uint8]
    assert sparse.offset.tolist() == [len(p) + 4 for p in PREFIXES]


def test_right_padded_rows_attend_only_their_valid_tokens(lm):
    index, attn = next(
        (i, layer.self_attn)
        for i, layer in enumerate(lm.model.layers)
        if type(layer.self_attn) is MistralSparseMQAAttention
    )
    x = mx.random.normal((2, 3, lm.config.hidden_size))
    rows = SparseRows([_prefilled(lm, p)[index] for p in PREFIXES])
    rows.prepare(lengths=[3, 1])
    got, _ = attn(x, cache=rows)
    rows.finalize()

    want_long, _ = attn(x[:1], mask="causal", cache=_prefilled(lm, PREFIXES[0])[index])
    want_short, _ = attn(x[1:, :1], cache=_prefilled(lm, PREFIXES[1])[index])
    assert mx.max(mx.abs(got[:1] - want_long)).item() < TOL
    assert mx.max(mx.abs(got[1:, :1] - want_short)).item() < TOL
    assert mx.max(mx.abs(got[1:, 1:])).item() == 0
    assert rows.offset.tolist() == [len(PREFIXES[0]) + 3, len(PREFIXES[1]) + 1]


@pytest.mark.parametrize("accepted", [[0, 3], [2, 1], [3, 3], [1, 1], [3, 0]])
def test_rollback_keeps_each_request_its_own_accepted_prefix(lm, accepted):
    batch = _patched_merge_caches([_prefilled(lm, p) for p in PREFIXES])
    block = mx.array(BLOCKS, dtype=mx.int32)
    out = lm(block, cache=batch, return_hidden=True)
    lm.rollback_speculative_cache(batch, out.gdn_states, accepted, block.shape[1])
    nxt = mx.array([[42], [77]], dtype=mx.int32)
    got = lm(nxt, cache=batch).logits

    for i, (prefix, kept) in enumerate(zip(PREFIXES, accepted)):
        ref = _prefilled(lm, prefix)
        lm(block[i : i + 1, : kept + 1], cache=ref)
        want = lm(nxt[i : i + 1], cache=ref).logits
        assert mx.max(mx.abs(got[i : i + 1] - want)).item() < TOL
    sparse = _sparse_layers(batch)
    assert sparse[0].offset.tolist() == [
        len(p) + kept + 2 for p, kept in zip(PREFIXES, accepted)
    ]


def test_filter_extract_and_late_join(lm):
    caches = [_prefilled(lm, p) for p in (*PREFIXES, [9, 8, 7])]
    batch = _patched_merge_caches([list(c) for c in caches[:2]])
    batch = [_extend_cache_layer(a, b) for a, b in zip(batch, caches[2])]
    sparse = _sparse_layers(batch)
    assert [len(s) for s in sparse] == [3] * len(sparse)
    for layer in batch:
        layer.filter([0, 2])
    assert sparse[0].offset.tolist() == [len(PREFIXES[0]), 3]
    one = [layer.extract(1) for layer in batch]
    assert all(type(c) is CacheList for c in _sparse_layers(one))
    ref = _prefilled(lm, [9, 8, 7])
    tok = mx.array([[42]], dtype=mx.int32)
    assert mx.max(mx.abs(lm(tok, cache=one).logits - lm(tok, cache=ref).logits)).item() < TOL


def test_a_padded_batch_layer_is_split_into_rows(lm):
    lm.configure_mtp(False)
    padded = _patched_merge_caches([_prefilled(lm, p) for p in PREFIXES])
    lm.configure_mtp(True)
    late = _prefilled(lm, [9, 8, 7])
    batch = [_extend_cache_layer(a, b) for a, b in zip(padded, late)]
    sparse = _sparse_layers(batch)
    assert all(type(s) is SparseRows and len(s) == 3 for s in sparse)
    tok = mx.array([[42], [43], [44]], dtype=mx.int32)
    got = lm(tok, cache=batch).logits
    for i, prefix in enumerate((*PREFIXES, [9, 8, 7])):
        want = lm(tok[i : i + 1], cache=_prefilled(lm, prefix)).logits
        assert mx.max(mx.abs(got[i : i + 1] - want)).item() < TOL
