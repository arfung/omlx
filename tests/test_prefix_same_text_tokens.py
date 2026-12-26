# SPDX-License-Identifier: Apache-2.0
"""A prompt that spells a stored reply's text with other tokens takes the
stored tokens, so the prefix cache restores past the reply."""

import logging
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from omlx.scheduler import Scheduler, _CacheKeys

_TEXT_ONLY = _CacheKeys(None, None, None)

# 1..26 are single letters; the rest are merges a sampler can split.
_VOCAB = {i: chr(ord("a") + i - 1) for i in range(1, 27)}
_VOCAB.update(
    {
        30: " `",
        31: "\n\n",
        32: " `\n\n",
        33: "**",
        34: "[",
        35: "**[",
        36: " (",
        37: "?).",
        38: " (?",
        39: ").",
        40: "",  # a control token that decodes to nothing
        41: "<ctl>",
    }
)


class _Tok:
    all_special_ids = [41]

    def decode(self, ids):
        return "".join(_VOCAB[int(i)] for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [i for ch in text for i, v in _VOCAB.items() if v == ch and i <= 26]


def _scheduler(stored=(), block_size=4):
    sched = object.__new__(Scheduler)
    sched._cache_probe_seqs = deque(maxlen=4)
    for ref_id, seq in stored:
        sched._cache_probe_seqs.append((ref_id, seq, _TEXT_ONLY))
    sched.tokenizer = _Tok()
    sched.config = MagicMock(spec=[])
    sched.config.paged_cache_block_size = block_size
    sched._prefix_cache_for = lambda request: object()
    return sched


def _request(prompt, keys=_TEXT_ONLY, **extra):
    return SimpleNamespace(
        request_id="req-new",
        prompt_token_ids=list(prompt),
        num_prompt_tokens=len(prompt),
        vlm_extra_keys_for_cache=keys.extra_keys,
        vlm_extra_key_token_start_for_cache=keys.extra_key_token_start,
        vlm_extra_key_ranges_for_cache=keys.extra_key_ranges,
        generation_prompt_start=0,
        system_prefix_end=0,
        **extra,
    )


HEAD = [1, 2, 3, 4, 5, 6, 7, 8]  # earlier prompt
TAIL = [9, 10, 11, 12]  # rest of the reply, tokenized alike
NEW = [20, 21, 22]  # tool result and the next turn


class TestSameTextTokens:
    def test_takes_generated_split_and_reaches_reply_end(self, caplog):
        generated = HEAD + [30, 31, 33, 34] + TAIL  # " `", "\n\n", "**", "["
        rendered = HEAD + [32, 35] + TAIL + NEW  # " `\n\n", "**["
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
            sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW
        assert request.num_prompt_tokens == len(generated + NEW)
        assert "takes 4 stored tokens for 2 re-rendered ones" in caplog.text
        assert f"now shares {len(generated)} tokens (was {len(HEAD)})" in caplog.text

    def test_mends_every_place_in_one_reply(self):
        generated = HEAD + [30, 31, 9, 10, 36, 37, 11, 12]
        rendered = HEAD + [32, 9, 10, 38, 39, 11, 12] + NEW
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW

    def test_rendered_split_finer_than_generated(self):
        generated = HEAD + [32] + TAIL
        rendered = HEAD + [30, 31] + TAIL + NEW
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW

    def test_stored_sequence_ending_inside_the_split(self):
        generated = HEAD + [30, 31]
        rendered = HEAD + [32] + NEW
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW

    def test_different_text_is_left_alone(self):
        generated = HEAD + [30, 31] + TAIL
        rendered = HEAD + [30, 33] + TAIL + NEW  # "**" is not "\n\n"
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == rendered

    def test_same_text_that_does_not_realign_is_left_alone(self):
        # Same characters up to a point, then the sides go on differently.
        generated = HEAD + [30, 31, 1, 2]
        rendered = HEAD + [32, 3, 4]
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == rendered

    def test_token_that_decodes_to_nothing_is_not_treated_as_text(self):
        generated = HEAD + [40, 32] + TAIL
        rendered = HEAD + [32] + TAIL + NEW
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == rendered

    def test_special_token_is_not_mended(self):
        _VOCAB[42] = "<ctl>"  # same text as the special token 41
        try:
            generated = HEAD + [41] + TAIL
            rendered = HEAD + [42] + TAIL + NEW
            sched = _scheduler([("req-old", generated)])
            request = _request(rendered)

            sched._mend_same_text_tokens(request)

            assert request.prompt_token_ids == rendered
        finally:
            del _VOCAB[42]

    def test_full_match_and_no_store_change_nothing(self):
        generated = HEAD + TAIL
        sched = _scheduler([("req-old", generated)])
        request = _request(generated + NEW)
        sched._mend_same_text_tokens(request)
        assert request.prompt_token_ids == generated + NEW

        empty = _scheduler()
        request = _request(HEAD + [32])
        empty._mend_same_text_tokens(request)
        assert request.prompt_token_ids == HEAD + [32]

    def test_without_prefix_cache_or_with_image_keys_nothing_changes(self):
        generated = HEAD + [30, 31] + TAIL
        rendered = HEAD + [32] + TAIL + NEW

        sched = _scheduler([("req-old", generated)])
        sched._prefix_cache_for = lambda request: None
        request = _request(rendered)
        sched._mend_same_text_tokens(request)
        assert request.prompt_token_ids == rendered

        sched = _scheduler([("req-old", generated)])
        request = _request(rendered, keys=_CacheKeys(("img",), 2, None))
        sched._mend_same_text_tokens(request)
        assert request.prompt_token_ids == rendered

    def test_picks_the_stored_sequence_sharing_most(self):
        generated = HEAD + [30, 31] + TAIL
        sched = _scheduler([("req-a", [1, 2, 9, 9]), ("req-b", generated)])
        request = _request(HEAD + [32] + TAIL + NEW)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW

    def test_generation_prompt_start_follows_the_new_length(self):
        generated = HEAD + [30, 31] + TAIL
        rendered = HEAD + [32] + TAIL + NEW
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered, generation_prompt_text="uv")  # tokens 21, 22
        request.generation_prompt_start = len(rendered) - 2

        sched._mend_same_text_tokens(request)

        assert request.generation_prompt_start == len(generated + NEW) - 2

    def test_stored_array_sequence(self):
        from array import array

        generated = HEAD + [30, 31] + TAIL
        sched = _scheduler([("req-old", array("i", generated))])
        request = _request(HEAD + [32] + TAIL + NEW)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW
        assert all(type(t) is int for t in request.prompt_token_ids)


_NEMOCHONK = (
    Path.home() / ".omlx/models/mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp"
)


@pytest.mark.skipif(not _NEMOCHONK.exists(), reason="NemoChonk tokenizer not present")
def test_nemochonk_reasoning_split_from_a_live_miss():
    """The 2026-12-26 miss: the reasoning text "e.g. `" + blank line + "**[AI"
    re-renders as one " `\\n\\n" token where the model wrote " `" then "\\n\\n"."""
    from omlx.patches.mistral_large5.processing import load_tokenizer

    tok = load_tokenizer(_NEMOCHONK)
    head = tok.encode("could make headline itself a citation marker? e.g.", add_special_tokens=False)
    rest = tok.encode("**[AI and democracy papers]** [1] and so on.", add_special_tokens=False)
    merged = tok.encode(" `\n\n", add_special_tokens=False)
    assert len(merged) == 1
    split = tok.encode(" `", add_special_tokens=False) + tok.encode("\n\n", add_special_tokens=False)
    assert tok.decode(split) == tok.decode(merged)

    generated = head + split + rest
    rendered = tok.encode(
        "could make headline itself a citation marker? e.g. `\n\n**[AI and democracy papers]** [1] and so on. Next turn.",
        add_special_tokens=False,
    )
    assert rendered[: len(head)] == head and rendered[: len(generated)] != generated

    sched = _scheduler([("req-old", generated)])
    sched.tokenizer = tok
    request = _request(rendered)

    sched._mend_same_text_tokens(request)

    assert request.prompt_token_ids[: len(generated)] == generated
    assert tok.decode(request.prompt_token_ids) == tok.decode(rendered)


def test_tokenizer_that_does_not_decode_text_is_not_trusted():
    """A decode that reads only the count (the suite's mock tokenizer) must
    not make different sequences of one length look alike."""

    class _CountTok:
        def decode(self, ids):
            return f"<decoded:{len(ids)} tokens>"

    generated = [20, 21, 22, 26, 27, 28, 29]
    rendered = [20, 21, 22, 30, 31, 0, 29]
    sched = _scheduler([("req-old", generated)])
    sched.tokenizer = _CountTok()
    request = _request(rendered)

    sched._mend_same_text_tokens(request)

    assert request.prompt_token_ids == rendered
