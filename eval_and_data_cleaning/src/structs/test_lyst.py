from typing import NamedTuple
import torch


class TestLyst(NamedTuple):
    image: torch.Tensor
    ground_truth: str


class TestLystBatch(NamedTuple):
    images: list[torch.Tensor]
    ground_truth: list[str]