"""Dataset loading and layout inference for lapa-llm/lysty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from PIL import Image


@dataclass
class DatasetLayout:
    image_column: str
    text_column: str
    folder_column: str
    order_column: Optional[str]


@dataclass
class FolderInfo:
    name: str        # folder column value
    page_start: int  # index into flat page list (inclusive)
    page_end: int    # exclusive
    gold_text: str
    page_order_values: list  # original dataset order-column value per page


def load_lysty(repo_id: str, token: str, split: str = "train"):
    from datasets import load_dataset

    return load_dataset(repo_id, split=split, token=token, num_proc=4)


def infer_layout(
    dataset,
    image_column: Optional[str] = None,
    text_column: Optional[str] = None,
) -> DatasetLayout:
    import datasets as hf_datasets

    features = dataset.features

    # --- Image column ---
    if image_column is not None:
        img_col = image_column
    else:
        img_cols = [
            name
            for name, feat in features.items()
            if isinstance(feat, hf_datasets.Image)
        ]
        if not img_cols:
            img_cols = [
                name
                for name in features
                if name.lower() in ("image", "img", "page", "scan")
            ]
        if not img_cols:
            raise ValueError(
                "Cannot infer image column. Use --image-column to specify."
            )
        img_col = img_cols[0]

    # --- Text column ---
    if text_column is not None:
        txt_col = text_column
    else:
        preferred = ("text", "gold", "transcription", "content")
        string_cols = [
            name
            for name, feat in features.items()
            if hasattr(feat, "dtype") and feat.dtype == "string"
            or isinstance(feat, hf_datasets.Value)
            and feat.dtype == "string"
        ]
        txt_col = None
        for name in preferred:
            if name in string_cols:
                txt_col = name
                break
        if txt_col is None:
            candidates = [c for c in string_cols if c != img_col]
            if len(candidates) == 1:
                txt_col = candidates[0]
            elif candidates:
                txt_col = candidates[0]
                print(
                    f"[warn] Multiple string columns: {candidates}. "
                    f"Using '{txt_col}'. Override with --text-column."
                )
            else:
                raise ValueError(
                    "Cannot infer text column. Use --text-column to specify."
                )

    # --- Folder column ---
    folder_col = None
    for name in ("image_folder", "folder", "document", "doc_id", "letter_id"):
        if name in features:
            folder_col = name
            break
    if folder_col is None:
        raise ValueError(
            "Cannot find folder column (tried: image_folder, folder, document, doc_id, letter_id)."
        )

    # --- Order column ---
    order_col = None
    for name in ("page", "order", "index", "page_index", "page_number"):
        if name in features:
            order_col = name
            break

    return DatasetLayout(
        image_column=img_col,
        text_column=txt_col,
        folder_column=folder_col,
        order_column=order_col,
    )


def extract_pages(
    dataset, layout: DatasetLayout, limit: Optional[int] = None
) -> tuple[Callable[[int], Image.Image], int, list[FolderInfo]]:
    """Return (get_image, n_pages, folders).

    Rows are grouped by folder_column; each FolderInfo holds the page range
    and gold text for that folder. Images are loaded on demand via get_image.
    """
    if layout.order_column:
        indices = sorted(range(len(dataset)), key=lambda i: dataset[i][layout.order_column])
    else:
        indices = list(range(len(dataset)))

    # Group rows by folder preserving first-appearance order.
    # Deduplicate by (folder, page_index) — keep first occurrence.
    grouped: dict = {}
    seen_pages: set = set()
    for row_idx in indices:
        row = dataset[row_idx]
        folder_val = row[layout.folder_column]
        page_key = (folder_val, row[layout.order_column] if layout.order_column else row_idx)
        if page_key in seen_pages:
            continue
        seen_pages.add(page_key)
        if folder_val not in grouped:
            grouped[folder_val] = []
        grouped[folder_val].append(row_idx)

    page_map: list[int] = []
    folders: list[FolderInfo] = []
    for folder_val, row_idxs in list(grouped.items())[:limit]:
        page_start = len(page_map)
        page_map.extend(row_idxs)
        order_vals = [
            dataset[ri][layout.order_column] if layout.order_column else (page_start + li)
            for li, ri in enumerate(row_idxs)
        ]
        folders.append(FolderInfo(
            name=folder_val,
            page_start=page_start,
            page_end=len(page_map),
            gold_text=dataset[row_idxs[0]][layout.text_column],
            page_order_values=order_vals,
        ))

    n_pages = len(page_map)

    def get_image(page_idx: int) -> Image.Image:
        row_idx = page_map[page_idx]
        raw = dataset[row_idx][layout.image_column]
        img = raw if isinstance(raw, Image.Image) else Image.fromarray(raw)
        return img.convert("RGB")

    return get_image, n_pages, folders
