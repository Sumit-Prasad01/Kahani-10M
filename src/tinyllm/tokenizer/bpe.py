from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .base import SPECIAL_TOKENS

# Lossless GPT-style pre-tokenization pattern using stdlib `re` (no external dependency).
PRETOKENIZE_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)

_MAX_ENCODE_CACHE = 65_536


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contains_pair(word: list[int], a: int, b: int) -> bool:
    for i in range(len(word) - 1):
        if word[i] == a and word[i + 1] == b:
            return True
    return False


def _merge_word(word: list[int], a: int, b: int, new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    n = len(word)
    while i < n:
        if i + 1 < n and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


class BPETokenizer:
    """Pure-Python byte-level BPE tokenizer trained from scratch.

    Token ID layout:
      0..255                raw UTF-8 bytes (lossless fallback, zero <unk>)
      256..256+S-1          special tokens (never emitted by encode() on literal text)
      256+S..vocab_size-1   learned BPE merges
    """

    def __init__(self, special_tokens: Sequence[str] = SPECIAL_TOKENS) -> None:
        self.special_tokens: tuple[str, ...] = tuple(special_tokens)
        self._merges: list[tuple[int, int, int]] = []
        self._merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        self._vocab_bytes: dict[int, bytes] = {}
        self._special_ids: dict[str, int] = {}
        self._sha256: str | None = None
        self._trained = False
        self._encode_cache: dict[bytes, tuple[int, ...]] = {}

    def _require_loaded(self) -> None:
        if not self._trained:
            raise RuntimeError("BPETokenizer must be trained or loaded before use.")

    def _rebuild_tables(self) -> None:
        vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        special_ids: dict[str, int] = {}
        for offset, sp in enumerate(self.special_tokens):
            tid = 256 + offset
            special_ids[sp] = tid
            vocab[tid] = sp.encode("utf-8")

        ranks: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, (a, b, new_id) in enumerate(self._merges):
            vocab[new_id] = vocab[a] + vocab[b]
            ranks[(a, b)] = (rank, new_id)

        self._vocab_bytes = vocab
        self._special_ids = special_ids
        self._merge_ranks = ranks
        self._encode_cache.clear()
        self._trained = True

    @property
    def vocab_size(self) -> int:
        self._require_loaded()
        return len(self._vocab_bytes)

    @property
    def sha256(self) -> str | None:
        return self._sha256

    @property
    def pad_id(self) -> int:
        return self.special_id("<|pad|>")

    @property
    def eos_id(self) -> int:
        return self.special_id("<|endoftext|>")

    @property
    def user_id(self) -> int:
        return self.special_id("<|user|>")

    @property
    def assistant_id(self) -> int:
        return self.special_id("<|assistant|>")

    def special_id(self, token: str) -> int:
        self._require_loaded()
        if token not in self._special_ids:
            raise KeyError(f"Unknown special token: {token}")
        return self._special_ids[token]

    def train(
        self,
        files: Sequence[str | Path],
        vocab_size: int = 4096,
        min_frequency: int = 2,
    ) -> None:
        base_size = 256 + len(self.special_tokens)
        if vocab_size < base_size:
            raise ValueError(
                f"vocab_size ({vocab_size}) must be >= {base_size} "
                f"(256 bytes + {len(self.special_tokens)} special tokens)"
            )

        # Count unique pre-tokenized chunks line-by-line to keep peak RAM small.
        word_counts: Counter[bytes] = Counter()
        for path in files:
            with Path(path).open("r", encoding="utf-8") as f:
                for line in f:
                    if not line:
                        continue
                    for piece in PRETOKENIZE_PATTERN.findall(line):
                        word_counts[piece.encode("utf-8")] += 1

        words: list[list[int]] = []
        freqs: list[int] = []
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for w_idx, (chunk, freq) in enumerate(word_counts.items()):
            token_ids = list(chunk)
            words.append(token_ids)
            freqs.append(freq)
            if len(token_ids) < 2:
                continue
            for i in range(len(token_ids) - 1):
                pair = (token_ids[i], token_ids[i + 1])
                pair_counts[pair] += freq
                pair_words[pair].add(w_idx)

        heap: list[tuple[int, tuple[int, int]]] = [
            (-count, pair) for pair, count in pair_counts.items() if count >= min_frequency
        ]
        heapq.heapify(heap)

        merges: list[tuple[int, int, int]] = []
        num_merges = vocab_size - base_size
        next_id = base_size

        while len(merges) < num_merges and heap:
            neg_count, pair = heapq.heappop(heap)
            count = -neg_count
            current = pair_counts.get(pair, 0)
            if current != count:
                continue
            if count < min_frequency:
                break

            a, b = pair
            merges.append((a, b, next_id))
            affected = pair_words.pop(pair, ())
            dirty_pairs: set[tuple[int, int]] = set()

            for w_idx in affected:
                old_word = words[w_idx]
                if len(old_word) < 2 or not _contains_pair(old_word, a, b):
                    continue
                freq = freqs[w_idx]

                for i in range(len(old_word) - 1):
                    p = (old_word[i], old_word[i + 1])
                    new_c = pair_counts.get(p, 0) - freq
                    if new_c <= 0:
                        pair_counts.pop(p, None)
                    else:
                        pair_counts[p] = new_c
                        dirty_pairs.add(p)

                new_word = _merge_word(old_word, a, b, next_id)
                words[w_idx] = new_word

                for i in range(len(new_word) - 1):
                    p = (new_word[i], new_word[i + 1])
                    pair_counts[p] = pair_counts.get(p, 0) + freq
                    pair_words[p].add(w_idx)
                    dirty_pairs.add(p)

            pair_counts.pop(pair, None)
            for p in dirty_pairs:
                c = pair_counts.get(p, 0)
                if c >= min_frequency:
                    heapq.heappush(heap, (-c, p))

            next_id += 1

        self._merges = merges
        self._rebuild_tables()
        self._sha256 = None

    def _encode_chunk(self, chunk: bytes) -> tuple[int, ...]:
        cached = self._encode_cache.get(chunk)
        if cached is not None:
            return cached

        ids = list(chunk)
        ranks = self._merge_ranks
        while len(ids) >= 2:
            best_pair: tuple[int, int] | None = None
            best_rank = 1 << 30
            best_new_id = -1
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                entry = ranks.get(pair)
                if entry is not None and entry[0] < best_rank:
                    best_rank, best_new_id = entry
                    best_pair = pair
            if best_pair is None:
                break
            ids = _merge_word(ids, best_pair[0], best_pair[1], best_new_id)

        result = tuple(ids)
        if len(self._encode_cache) < _MAX_ENCODE_CACHE:
            self._encode_cache[chunk] = result
        return result

    def encode(self, text: str) -> list[int]:
        """Encode literal text strictly via bytes+merges; never emits special token IDs."""
        self._require_loaded()
        out: list[int] = []
        for piece in PRETOKENIZE_PATTERN.findall(text):
            out.extend(self._encode_chunk(piece.encode("utf-8")))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        self._require_loaded()
        data = b"".join(self._vocab_bytes[int(i)] for i in ids)
        return data.decode("utf-8", errors="replace")

    def save(self, out_dir: str | Path, extra_meta: dict[str, Any] | None = None) -> str:
        self._require_loaded()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        tok_path = out / "tokenizer.json"

        payload = {
            "format": "tinyllm-bpe-v1",
            "vocab_size": len(self._vocab_bytes),
            "special_tokens": list(self.special_tokens),
            "special_token_ids": dict(self._special_ids),
            "merges": [[a, b, new_id] for a, b, new_id in self._merges],
        }
        tok_path.write_text(json.dumps(payload), encoding="utf-8")
        sha = file_sha256(tok_path)
        self._sha256 = sha

        meta: dict[str, Any] = {
            "format": "tinyllm-bpe-v1",
            "vocab_size": len(self._vocab_bytes),
            "special_tokens": list(self.special_tokens),
            "special_token_ids": dict(self._special_ids),
            "num_merges": len(self._merges),
            "sha256": sha,
        }
        if extra_meta:
            meta.update(extra_meta)
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return sha

    @classmethod
    def load(cls, dir_path: str | Path, expected_sha256: str | None = None) -> BPETokenizer:
        dirp = Path(dir_path)
        tok_path = dirp / "tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")

        actual_sha = file_sha256(tok_path)
        meta_path = dirp / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            recorded_sha = meta.get("sha256")
            if recorded_sha is not None and recorded_sha != actual_sha:
                raise ValueError(
                    f"Tokenizer sha256 mismatch against meta.json: "
                    f"expected {recorded_sha}, got {actual_sha}"
                )
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise ValueError(
                f"Tokenizer sha256 mismatch against checkpoint: "
                f"expected {expected_sha256}, got {actual_sha}"
            )

        payload = json.loads(tok_path.read_text(encoding="utf-8"))
        if payload.get("format") != "tinyllm-bpe-v1":
            raise ValueError(f"Unsupported tokenizer format: {payload.get('format')}")

        instance = cls(special_tokens=tuple(payload["special_tokens"]))
        instance._merges = [(int(a), int(b), int(nid)) for a, b, nid in payload["merges"]]
        instance._rebuild_tables()
        instance._sha256 = actual_sha
        return instance


def measure_bytes_per_token(tokenizer: BPETokenizer, text: str) -> float:
    raw_bytes = len(text.encode("utf-8"))
    num_tokens = len(tokenizer.encode(text))
    return raw_bytes / max(num_tokens, 1)
