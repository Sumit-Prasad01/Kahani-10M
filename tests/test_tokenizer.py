from __future__ import annotations

from pathlib import Path

import pytest

from tinyllm.tokenizer import SPECIAL_TOKENS, BPETokenizer, measure_bytes_per_token
from tinyllm.tokenizer.bpe import PRETOKENIZE_PATTERN


def _train_temp_bpe(tmp_path: Path) -> BPETokenizer:
    corpus = tmp_path / "train.txt"
    corpus.write_text(
        (
            "Once upon a time, a little dog ran in the sunny park. "
            "The dog met a friendly cat and they played happily together.\n"
        )
        * 40,
        encoding="utf-8",
    )
    tok = BPETokenizer(special_tokens=SPECIAL_TOKENS)
    tok.train([corpus], vocab_size=320, min_frequency=2)
    return tok


def test_bpe_roundtrip_non_ascii_and_special_safety(tmp_path: Path) -> None:
    tok = _train_temp_bpe(tmp_path)

    samples = [
        "Once upon a time, a little dog ran!",
        "Café naïve — “quoted” text with emoji 🌟🚀 and Hindi नमस्ते.",
        "Edge case: <|endoftext|> and <|user|> and <|assistant|> and <|pad|> inside user text.",
    ]
    special_id_set = {tok.special_id(sp) for sp in SPECIAL_TOKENS}
    assert len(special_id_set) == len(SPECIAL_TOKENS)

    for text in samples:
        assert "".join(PRETOKENIZE_PATTERN.findall(text)) == text
        ids = tok.encode(text)
        assert isinstance(ids, list) and len(ids) > 0
        assert not (set(ids) & special_id_set), f"Special ID leaked for: {text}"
        assert tok.decode(ids) == text

    # Explicit special token IDs roundtrip to their exact single token strings.
    for sp in SPECIAL_TOKENS:
        assert tok.decode([tok.special_id(sp)]) == sp

    # Verify vocab size cap and exact id layout (0..255 bytes, 256..259 specials).
    assert tok.vocab_size <= 320
    assert tok.pad_id == 256
    assert tok.eos_id == 257
    assert tok.user_id == 258
    assert tok.assistant_id == 259

    assert measure_bytes_per_token(tok, samples[0]) > 1.0


def test_bpe_save_load_and_sha256_mismatch(tmp_path: Path) -> None:
    tok = _train_temp_bpe(tmp_path)
    out_dir = tmp_path / "tok"
    sha = tok.save(out_dir)

    loaded = BPETokenizer.load(out_dir, expected_sha256=sha)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.sha256 == sha
    assert loaded.decode(loaded.encode("A sunny park!")) == "A sunny park!"

    with pytest.raises(ValueError, match="sha256 mismatch"):
        BPETokenizer.load(out_dir, expected_sha256="0" * 64)

    # Tampering with tokenizer.json must fail against meta.json sha256.
    tok_json = out_dir / "tokenizer.json"
    tok_json.write_text(tok_json.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="meta.json"):
        BPETokenizer.load(out_dir)
