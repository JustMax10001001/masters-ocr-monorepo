"""Custom collator for HTR evaluation with variable-sized images."""

from typing import Any

import torch

from src.structs.test_lyst import TestLyst, TestLystBatch


def simple_htr_collate(batch: list[TestLyst]) -> TestLyst:
    """Simple collation for batch_size=1 — returns the single item unwrapped."""
    if len(batch) != 1:
        raise ValueError(
            f"simple_htr_collate expects batch_size=1, got {len(batch)}"
        )
    return batch[0]


def dynamic_padding_collate(batch: list[TestLyst]) -> TestLystBatch:
    """Pads images to the max H and W found in the batch.

    Images are zero-padded on the bottom-right so that all tensors share the
    same spatial dimensions and can be returned as a list inside TestLystBatch.
    """
    images = [sample.image for sample in batch]
    ground_truths = [sample.ground_truth for sample in batch]

    max_h = max(img.shape[1] for img in images)
    max_w = max(img.shape[2] for img in images)

    padded: list[torch.Tensor] = []
    for img in images:
        c, h, w = img.shape
        padded_tensor = torch.zeros(c, max_h, max_w, dtype=img.dtype)
        padded_tensor[:, :h, :w] = img
        padded.append(padded_tensor)

    return TestLystBatch(
        images=padded,
        ground_truth=ground_truths,
    )


def get_htr_collate_fn(strategy: str = "simple") -> Any:
    """Factory function to get appropriate collate function.

    Args:
        strategy: Collation strategy (``"simple"`` or ``"dynamic_padding"``).

    Returns:
        Collate function.

    Raises:
        ValueError: If *strategy* is unknown.

    Example:
        >>> collate_fn = get_htr_collate_fn("dynamic_padding")
        >>> dataloader = DataLoader(dataset, batch_size=8, collate_fn=collate_fn)
    """
    strategies: dict[str, Any] = {
        "simple": simple_htr_collate,
        "dynamic_padding": dynamic_padding_collate,
    }

    if strategy not in strategies:
        raise ValueError(
            f"Unknown collation strategy: {strategy!r}. "
            f"Available: {list(strategies.keys())}"
        )

    return strategies[strategy]
