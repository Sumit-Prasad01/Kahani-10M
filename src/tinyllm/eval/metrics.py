from __future__ import annotations

import math
import re
from collections.abc import Sequence

_WORD_RE = re.compile(r"[a-z0-9']+")


def perplexity(loss_nats: float) -> float:
    return math.exp(min(loss_nats, 50.0))


def bits_per_byte(loss_nats: float, bytes_per_token: float) -> float:
    if bytes_per_token <= 0.0:
        raise ValueError("bytes_per_token must be positive")
    return loss_nats / (math.log(2.0) * bytes_per_token)


def repeated_ngram_rate(token_ids: Sequence[int], n: int = 3) -> float:
    if len(token_ids) < n:
        return 0.0
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def distinct_token_ratio(token_ids: Sequence[int]) -> float:
    if not token_ids:
        return 0.0
    return len(set(token_ids)) / len(token_ids)


def is_proper_ending(text: str, ended_with_eos: bool = False) -> bool:
    if ended_with_eos:
        return True
    stripped = text.strip()
    if not stripped:
        return False
    return stripped[-1] in ".!?\"'"


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def build_word_ngram_set(
    texts: Sequence[str],
    n: int = 8,
    max_texts: int | None = None,
) -> set[tuple[str, ...]]:
    ngrams: set[tuple[str, ...]] = set()
    limit = len(texts) if max_texts is None else min(len(texts), max_texts)
    for text in texts[:limit]:
        ws = _words(text)
        if len(ws) < n:
            continue
        for i in range(len(ws) - n + 1):
            ngrams.add(tuple(ws[i : i + n]))
    return ngrams


def copy_from_train_rate(
    generated_texts: Sequence[str],
    train_ngrams: set[tuple[str, ...]],
    n: int = 8,
) -> float:
    """Fraction of generated samples containing at least one n-gram copied from train."""
    if not generated_texts or not train_ngrams:
        return 0.0
    copied = 0
    for text in generated_texts:
        ws = _words(text)
        if len(ws) < n:
            continue
        if any(tuple(ws[i : i + n]) in train_ngrams for i in range(len(ws) - n + 1)):
            copied += 1
    return copied / len(generated_texts)


def longest_copied_span_words(
    generated_texts: Sequence[str],
    train_texts: Sequence[str],
    seed_n: int = 8,
    max_train_texts: int | None = None,
) -> tuple[int, str]:
    """Return `(max_contiguous_word_match, snippet)` across generated vs train texts.

    Uses an inverted index over `seed_n`-grams so clichés (< 15 words) are cleanly
    distinguished from genuine verbatim memorization.
    """
    if not generated_texts or not train_texts or seed_n <= 0:
        return 0, ""
    limit = len(train_texts) if max_train_texts is None else min(len(train_texts), max_train_texts)
    train_docs = [_words(t) for t in train_texts[:limit]]
    index: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for doc_id, ws in enumerate(train_docs):
        if len(ws) < seed_n:
            continue
        for pos in range(len(ws) - seed_n + 1):
            key = tuple(ws[pos : pos + seed_n])
            hits = index.get(key)
            if hits is None:
                index[key] = [(doc_id, pos)]
            elif len(hits) < 8:
                hits.append((doc_id, pos))

    best_len = 0
    best_span: list[str] = []
    for text in generated_texts:
        g_ws = _words(text)
        if len(g_ws) < seed_n:
            continue
        for g_pos in range(len(g_ws) - seed_n + 1):
            hits = index.get(tuple(g_ws[g_pos : g_pos + seed_n]))
            if not hits:
                continue
            for doc_id, t_pos in hits:
                t_ws = train_docs[doc_id]
                k = seed_n
                while (
                    g_pos + k < len(g_ws)
                    and t_pos + k < len(t_ws)
                    and g_ws[g_pos + k] == t_ws[t_pos + k]
                ):
                    k += 1
                if k > best_len:
                    best_len = k
                    best_span = g_ws[g_pos : g_pos + k]
    return best_len, " ".join(best_span)


def required_word_inclusion(text: str, required_words: Sequence[str]) -> float:
    if not required_words:
        return 1.0
    lower = text.lower()
    hits = 0
    for word in required_words:
        pattern = re.compile(rf"\b{re.escape(word.strip().lower())}\b")
        if pattern.search(lower):
            hits += 1
    return hits / len(required_words)
