import os

from datasets import load_dataset

import torch
import torchvision.transforms.v2.functional as F
from lightning import LightningDataModule
from torch.utils.data import Dataset, DataLoader

from src.structs.test_lyst import TestLyst


class HfDataset(Dataset):
    def __init__(
        self,
        path: str,
        split: str = "train",
        text_column: str = "text",
        max_size: int | None = None,
    ) -> None:
        """Dataset backed by a parquet file with one image per row.

        Args:
            path: Path to the parquet file (relative or absolute).
            max_size: If set, images are resized so neither dimension exceeds this value.
            limit_num_samples: If set, only the first N rows are used.
        """
        if not os.path.exists(path):
            self.dataset = load_dataset(path, split=split)
        else:
            self.dataset = load_dataset("parquet", data_files=path, split=split)

        if text_column != "text":
            self.dataset = self.dataset.rename_column(text_column, "text")
        self.max_size = max_size

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> TestLyst:
        row = self.dataset[idx]

        pil_image = row['image']

        image_tensor = F.to_dtype(F.to_image(pil_image), dtype=torch.float32, scale=True)
        
        if image_tensor.shape[0] != 3 or image_tensor.shape[0] == 1:
            image_tensor = F.grayscale_to_rgb(image_tensor)

        if self.max_size is not None:
            h, w = image_tensor.shape[-2], image_tensor.shape[-1]
            if h > self.max_size or w > self.max_size:
                image_tensor = F.resize(image_tensor, None, max_size=self.max_size)

        return TestLyst(image=image_tensor, ground_truth=str(row["text"]))


class TestLystyDataModule(LightningDataModule):
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        num_workers: int = 0,
        collate_fn: str | None = None,
    ) -> None:
        """Initialize the Lysty test datamodule.

        Args:
            dataset: The dataset to use for testing.
            batch_size: Batch size for the test dataloader.
            num_workers: Number of workers for data loading.
            collate_fn: Collation function name (\"simple\", \"dynamic_padding\", or None).
        """
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.collate_fn_name = collate_fn

        if collate_fn:
            from src.data.htr_collator import get_htr_collate_fn
            self._collate_fn = get_htr_collate_fn(collate_fn)
        else:
            self._collate_fn = None

    def setup(self, stage: str | None = None) -> None:
        pass

    def train_dataloader(self) -> None:
        pass

    def val_dataloader(self) -> None:
        pass

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn,
        )
