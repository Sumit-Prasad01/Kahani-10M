from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tinyllm.data import (
    MemmapDataset,
    clean_and_dedup_stories,
    split_stories,
    split_valid_test,
    take_stories_up_to_bytes,
)


def test_story_cleaning_dedup_and_disjoint_splits() -> None:
    raw = (
        "Story one.\r\n<|endoftext|>\n"
        "  Story one.  <|endoftext|>\n"
        "   <|endoftext|>\n"
        "Story two is here.<|endoftext|>\n"
        "Story three is here.<|endoftext|>\n"
        "Story four is here.<|endoftext|>\n"
        "Story five is here.<|endoftext|>\n"
    )
    parts = split_stories(raw, separator="<|endoftext|>")
    train, t_stats = clean_and_dedup_stories(parts[:3])
    assert train == ["Story one."]
    assert t_stats["dropped_duplicates"] == 1
    assert t_stats["dropped_empty"] == 1

    # Inject duplicate of Story one into valid candidates.
    from tinyllm.data.prepare_tinystories import story_digest

    valid_raw = ["Story one.", "Story A.", "Story B.", "Story C.", "Story D."]
    valid_clean, v_stats = clean_and_dedup_stories(
        valid_raw, exclude_digests={story_digest(s) for s in train}
    )
    assert v_stats["dropped_overlap"] == 1

    val, test = split_valid_test(valid_clean, val_max_bytes=50, test_max_bytes=50, seed=42)
    assert set(val).isdisjoint(set(test))
    assert set(train).isdisjoint(set(val))
    assert set(train).isdisjoint(set(test))


def test_take_stories_never_cuts_story_in_half() -> None:
    stories = ["alpha beta", "gamma delta", "epsilon zeta"]
    picked = take_stories_up_to_bytes(stories, max_bytes=30, separator="<|endoftext|>")
    assert picked == ["alpha beta"]


def test_memmap_dataset_uint16_non_overlapping(tmp_path: Path) -> None:
    bin_path = tmp_path / "train.bin"
    arr = np.arange(0, 100, dtype=np.uint16)
    arr.tofile(bin_path)

    ds = MemmapDataset(bin_path, context_len=16)
    assert ds.num_tokens == 100
    assert len(ds) == (100 - 1) // 16

    x0, y0 = ds[0]
    x1, y1 = ds[1]
    assert x0.dtype == torch.int64 and y0.dtype == torch.int64
    assert torch.equal(y0[:-1], x0[1:])
    assert x1[0].item() == 16
