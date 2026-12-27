from __future__ import annotations

from collections.abc import Sequence


class ByteTokenizer:
    """UTF-8 byte-level tokenizer (vocab_size=256) matching TokenizerProtocol."""

    @property
    def vocab_size(self) -> int:
        return 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(int(i) for i in ids).decode("utf-8", errors="ignore")
