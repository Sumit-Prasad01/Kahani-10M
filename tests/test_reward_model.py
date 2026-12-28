from __future__ import annotations

from pathlib import Path

import torch

from tinyllm.config import ModelConfig
from tinyllm.data.preferences import build_preference_pairs, rule_based_story_score, strip_eos_marker
from tinyllm.data.tinystories_instruct import InstructExample
from tinyllm.posttrain import (
    RewardModel,
    bradley_terry_loss,
    encode_rm_input,
    margin_ranking_loss,
)
from tinyllm.tokenizer import SPECIAL_TOKENS, BPETokenizer


def _tiny_tok(tmp_path: Path) -> BPETokenizer:
    corpus = tmp_path / "c.txt"
    corpus.write_text("Once a happy dog ran in the park. He found a ball and smiled.\n" * 20, encoding="utf-8")
    tok = BPETokenizer(special_tokens=SPECIAL_TOKENS)
    tok.train([corpus], vocab_size=300, min_frequency=2)
    return tok


def test_eos_stripping_invariance_in_reward_model(tmp_path: Path) -> None:
    tok = _tiny_tok(tmp_path)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, context_len=64)
    rm = RewardModel(cfg).eval()
    device = torch.device("cpu")

    prompt = "Write a short story using these words: dog, ball."
    story = "The dog played with the ball. He was very happy."
    ids_plain, last_plain = encode_rm_input(tok, prompt, story, context_len=64)
    ids_eos, last_eos = encode_rm_input(tok, prompt, story + "<|endoftext|>", context_len=64)

    assert ids_plain == ids_eos
    assert last_plain == last_eos
    assert tok.eos_id not in ids_plain

    s_plain = rm.score_text(tok, prompt, story, device)
    s_eos = rm.score_text(tok, prompt, story + "<|endoftext|>", device)
    assert s_plain == s_eos


def test_preference_pairs_and_losses() -> None:
    examples = [
        InstructExample(
            words=["dog", "ball", "park"],
            story="One day, a dog ran to the park. He chased a red ball. Then he smiled happily.",
        ),
        InstructExample(
            words=["cat", "milk", "night"],
            story="A little cat drank warm milk. It was a quiet night. The cat slept soundly.",
        ),
    ]
    pairs = build_preference_pairs(examples, seed=0, pairs_per_example=2)
    assert len(pairs) > 0
    for p in pairs:
        assert "<|endoftext|>" not in p.chosen
        assert "<|endoftext|>" not in p.rejected
        assert p.chosen != p.rejected
        assert strip_eos_marker(p.chosen) == p.chosen

    # Rule-based score favors complete story with required words over truncated/repetitive.
    good = rule_based_story_score(examples[0].story, examples[0].words)["total"]
    trunc = rule_based_story_score("One day, a dog ran", examples[0].words)["total"]
    assert good > trunc

    # Loss math checks.
    r_pos = torch.tensor([2.0, 1.5])
    r_neg = torch.tensor([0.5, 0.5])
    bt = bradley_terry_loss(r_pos, r_neg)
    mg = margin_ranking_loss(r_pos, r_neg, margin=1.0)
    assert torch.isfinite(bt) and bt.item() > 0.0
    assert torch.isfinite(mg) and mg.item() == 0.0  # both diffs >= 1.0
