from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|endoftext|>",
    "<|user|>",
    "<|assistant|>",
)


class TokenizerProtocol(Protocol):
    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...
