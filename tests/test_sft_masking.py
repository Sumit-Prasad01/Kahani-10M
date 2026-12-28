from __future__ import annotations

from pathlib import Path

from tinyllm.data.tinystories_instruct import (
    build_sft_sequence,
    parse_instruct_record,
    split_by_prompt,
)
from tinyllm.posttrain import SFTDataset, token_f1
from tinyllm.tokenizer import SPECIAL_TOKENS, BPETokenizer


def _tiny_tok(tmp_path: Path) -> BPETokenizer:
    corpus = tmp_path / "c.txt"
    corpus.write_text("Write a short story using these words: dog, ball, sunny. Once a dog ran.\n" * 20, encoding="utf-8")
    tok = BPETokenizer(special_tokens=SPECIAL_TOKENS)
    tok.train([corpus], vocab_size=300, min_frequency=2)
    return tok


def test_parse_instruct_record_handles_field_order_and_missing() -> None:
    raw = (
        "Summary: A dog finds a ball.\n"
        "Words: dog, ball, happy\n"
        'Random sentence: "That was very naughty."\n'
        "Features: Dialogue\n"
        "Story: Once upon a time, a dog found a ball.\n"
        "He was happy!\n"
    )
    ex = parse_instruct_record(raw)
    assert ex is not None
    assert ex.words == ["dog", "ball", "happy"]
    assert ex.features == ["Dialogue"]
    assert "He was happy!" in ex.story
    assert parse_instruct_record("Summary: no words or story") is None

    # Also handle inline "Random sentence:" glued onto the Words line.
    inline = 'Words: taste, shelf, charming Random sentence: "Hi."\nStory: A nice shelf.'
    ex2 = parse_instruct_record(inline)
    assert ex2 is not None and ex2.words == ["taste", "shelf", "charming"]


def test_sft_sequence_exact_boundary_masking() -> None:
    # prompt_ids=[10, 11], response_ids=[20, 21], user=258, asst=259, eos=257, pad=256
    built = build_sft_sequence(
        prompt_ids=[10, 11],
        response_ids=[20, 21],
        user_id=258,
        assistant_id=259,
        eos_id=257,
        pad_id=256,
        context_len=8,
    )
    assert built is not None
    x, y = built
    assert x == [258, 10, 11, 259, 20, 21, 256, 256]
    assert y == [-100, -100, -100, 20, 21, 257, -100, -100]
    # Position 3 has <|assistant|> (259) predicting first story token (20).
    assert x[3] == 259 and y[3] == 20
    # Over-length sequences return None instead of silently truncating EOS.
    assert build_sft_sequence([1, 2, 3], [4, 5, 6], 258, 259, 257, 256, context_len=5) is None


def test_split_by_prompt_disjoint_and_curriculum(tmp_path: Path) -> None:
    tok = _tiny_tok(tmp_path)
    items = [
        parse_instruct_record(f"Words: w{i}, cat\nStory: " + ("word " * (10 - i)) + ".")
        for i in range(6)
    ]
    clean = [it for it in items if it is not None]
    # Duplicate one prompt to verify grouping keeps duplicates together.
    clean.append(parse_instruct_record("Words: w0, cat\nStory: Different story."))  # type: ignore[arg-type]

    tr, va, te = split_by_prompt(clean, val_count=2, test_count=1, seed=0)
    assert {e.prompt_digest for e in tr}.isdisjoint({e.prompt_digest for e in va})
    assert {e.prompt_digest for e in tr}.isdisjoint({e.prompt_digest for e in te})
    assert {e.prompt_digest for e in va}.isdisjoint({e.prompt_digest for e in te})

    ds_curr = SFTDataset(clean, tokenizer=tok, context_len=64, sort_by_curriculum=True)
    lengths = [int((y != -100).sum().item()) for _, y in ds_curr]
    assert lengths == sorted(lengths)
    assert token_f1("the dog ran", "dog ran fast") > 0.5
