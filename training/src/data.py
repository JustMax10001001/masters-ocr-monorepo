from __future__ import annotations
from datasets.combine import interleave_datasets, concatenate_datasets

import logging
import random
from typing import Any, cast

from torch.utils.data import Dataset as TorchDataset

from datasets import (
    Dataset,
    Image as HfImage,
    IterableDataset,
    load_dataset,
    Features,
    List,
    Value,
)
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)


class SinglePageDataset(TorchDataset):
    def __init__(self, hf_dataset: Dataset, instructions: list[str]):
        self.hf_dataset = hf_dataset
        self.instructions = instructions

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.hf_dataset[idx]
        return {
            "messages": [
                {"role": "<|User|>", "content": random.choice(self.instructions)},
                {"role": "<|Assistant|>", "content": sample["text"]},
            ],
            "images": [sample["image"]],
        }


def _parse_instructions(dataset_cfg: DictConfig) -> list[str]:
    if "instructions" in dataset_cfg:
        _raw = OmegaConf.to_container(dataset_cfg.instructions, resolve=True)
        assert isinstance(_raw, list), "'instructions' must be a YAML list"
        return [str(x) for x in _raw]
    if "instruction" in dataset_cfg:
        return [dataset_cfg.instruction]
    raise ValueError("Dataset config must have 'instructions' or 'instruction'.")


def _load_hf_dataset(
    path: str, split: str | None, streaming: bool
) -> Dataset | IterableDataset:
    ds: Dataset | IterableDataset = cast(
        Dataset | IterableDataset,
        load_dataset(path, split=split, streaming=streaming),
    )
    # don't decode images on first load, decode in collator
    col_names: list[str] = getattr(ds, "column_names", None) or []
    if "image" in col_names:
        ds = ds.cast_column("image", HfImage(decode=False))
    return ds


def _source_single(
    source: DictConfig,
    instructions: list[str],
    max_chars: int | None = 4096,
) -> list[Dataset]:
    """Load a single-image-per-sample source."""
    path: str = source.path
    split: str | None = source.get("split")
    image_col: str = source.get("image_col", "image")
    text_col: str = source.get("text_col", "text")

    log.info("Loading single source %s  split=%s", path, split)
    ds = _load_hf_dataset(path, split, streaming=False)

    # Normalise column names
    col_names: list[str] = getattr(ds, "column_names", None) or []
    if image_col != "image" and image_col in col_names:
        ds = ds.rename_column(image_col, "image")
    if text_col != "text" and text_col in col_names:
        ds = ds.rename_column(text_col, "text")

    assert isinstance(ds, Dataset), "Dataset must be a Dataset, not an IterableDataset"

    if max_chars is not None:
        original_length = len(ds)
        ds = ds.filter(lambda x: len(x["text"]) <= max_chars, num_proc=16)
        log.info("Filtered %s from %d to %d examples (max_chars=%s)", path, original_length, len(ds), max_chars)

    return [ds]


def _source_multi_page(
    source: DictConfig,
    instructions: list[str],
    max_chars: int | None = 4096,
) -> list[dict[str, Any]]:
    """Load a multi-page source (lysty-style): group by image_folder, sort by page_index.

    When ``streaming: true`` is set on the source, images stay as raw bytes dicts
    during grouping and are only decoded by the collator on demand.
    """
    path: str = source.path
    split: str | None = source.get("split")
    streaming: bool = source.get("streaming", False)

    log.info(
        "Loading multi_page source %s  split=%s  streaming=%s", path, split, streaming
    )
    ds = _load_hf_dataset(path, split, streaming)

    # Stream/iterate once; group by image_folder
    groups: dict[str, list[dict[str, Any]]] = {}
    n_rows = 0
    for row in ds:
        groups.setdefault(row["image_folder"], []).append(row)
        n_rows += 1

    log.info("  → %d page rows, %d letter groups", n_rows, len(groups))

    conversations: list[dict[str, Any]] = []
    dropped = 0
    for rows in groups.values():
        rows_sorted = sorted(rows, key=lambda r: r["page_index"])
        images = [r["image"] for r in rows_sorted]
        ground_truth: str = rows_sorted[0]["ground_truth"]
        
        if max_chars is not None and len(ground_truth) > max_chars:
            dropped += 1
            continue

        instruction = random.choice(instructions)

        # 1 <image> token at the start, then the instruction text
        user_content = "<image>\n" + instruction

        conversations.append(
            {
                "messages": [
                    {
                        "role": "<|User|>",
                        "content": user_content,
                        "images": [{"atlas_pages": images}],
                    },
                    {"role": "<|Assistant|>", "content": ground_truth, "images": []},
                ],
            }
        )

    if dropped > 0:
        log.info("  → Dropped %d multi-page conversations exceeding max_chars=%s", dropped, max_chars)
    log.info("  → %d multi-page conversations", len(conversations))
    return conversations


_SOURCE_LOADERS = {
    "single": _source_single,
    "multi_page": _source_multi_page,
}


def torch_dataset_as_generator(dataset: TorchDataset) -> IterableDataset:
    for i in range(len(dataset)):
        yield dataset[i]


def load_dataset_from_cfg(cfg: DictConfig) -> tuple[Dataset, Dataset]:
    """Load all dataset sources and return the combined conversation list."""
    dataset_cfg = cfg.dataset
    instructions = _parse_instructions(dataset_cfg)
    max_chars = dataset_cfg.get("max_chars", 4096)
    log.info("Instruction pool: %d prompts", len(instructions))

    def _transform(x: dict[str, list[Any]]) -> dict[str, Any]:
        return {
            "messages": [
                [
                {"role": "<|User|>", "content": random.choice(instructions)},
                {"role": "<|Assistant|>", "content": text},
                ] for text in x["text"]
            ],
            "images": [img for img in x["image"]],
        }

    train_datasets: list[Dataset] = []
    validation_datasets: list[Dataset] = []

    for source in dataset_cfg.train_sources:
        mode: str = source.get("mode", "single")
        loader = _SOURCE_LOADERS.get(mode)
        if loader is None:
            raise ValueError(
                f"Unknown source mode: {mode!r}. Expected one of {list(_SOURCE_LOADERS)}"
            )

        train_datasets += loader(source, instructions, max_chars)

    mixed_train_dataset = interleave_datasets(
        train_datasets, stopping_strategy="all_exhausted_without_replacement", seed=42
    )
    train_dataset = mixed_train_dataset.with_transform(_transform)

    validation_datasets: dict[str, Dataset] = {}

    for source in dataset_cfg.get("validation_sources", []):
        mode: str = source.get("mode", "single")
        loader = _SOURCE_LOADERS.get(mode)
        if loader is None:
            raise ValueError(f"Unknown source mode: {mode!r}. Expected one of {list(_SOURCE_LOADERS)}")

        datasets = loader(source, instructions, max_chars)
        ds = concatenate_datasets(datasets) if isinstance(datasets, list) and len(datasets) > 0 and isinstance(datasets[0], Dataset) else datasets[0]
        ds_transformed = ds.with_transform(_transform)
        
        name = source.get("name", source.path.split("/")[-1])
        validation_datasets[name] = ds_transformed

    log.info("Total train datasets: %d", len(train_datasets))
    log.info("Total validation datasets: %d", len(validation_datasets))
    return train_dataset, validation_datasets
