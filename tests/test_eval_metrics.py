from __future__ import annotations

import math

import pytest

from tinyllm.eval import (
    bits_per_byte,
    build_word_ngram_set,
    copy_from_train_rate,
    distinct_token_ratio,
    is_proper_ending,
    longest_copied_span_words,
    perplexity,
    repeated_ngram_rate,
    required_word_inclusion,
)


def test_bits_per_byte_and_perplexity() -> None:
    loss_nats = math.log(4.0)
    assert math.isclose(perplexity(loss_nats), 4.0, rel_tol=1e-6)
    assert math.isclose(bits_per_byte(loss_nats, 1.0), 2.0, rel_tol=1e-6)
    # 4 bytes per token with 4x higher per-token loss yields the exact same BPB.
    assert math.isclose(bits_per_byte(4.0 * loss_nats, 4.0), 2.0, rel_tol=1e-6)
    with pytest.raises(ValueError):
        bits_per_byte(1.0, 0.0)


def test_generation_metrics() -> None:
    assert repeated_ngram_rate([1, 2, 3, 1, 2, 3], n=3) == pytest.approx(0.25)
    assert repeated_ngram_rate([1, 2, 3, 4, 5], n=3) == 0.0
    assert distinct_token_ratio([1, 1, 2, 3]) == pytest.approx(0.75)
    assert is_proper_ending("The dog ran home.") is True
    assert is_proper_ending("The dog ran", ended_with_eos=True) is True
    assert is_proper_ending("The dog ran") is False


def test_copy_from_train_and_required_words() -> None:
    train = ["Once upon a time a tiny blue cat jumped over the green fence quickly."]
    ngrams = build_word_ngram_set(train, n=6)
    samples = [
        "Once upon a time a tiny blue cat slept.",
        "A completely fresh story about a happy squirrel.",
    ]
    assert copy_from_train_rate(samples, ngrams, n=6) == pytest.approx(0.5)
    max_len, snippet = longest_copied_span_words(samples, train, seed_n=6)
    assert max_len == 8
    assert snippet == "once upon a time a tiny blue cat"
    assert required_word_inclusion("The dog chased a red ball.", ["dog", "ball", "cat"]) == pytest.approx(
        2.0 / 3.0
    )
