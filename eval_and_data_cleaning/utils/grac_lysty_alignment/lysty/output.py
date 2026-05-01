"""Write alignment results to JSONL and TSV, print summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from lysty.alignment import AlignmentResult
from lysty.dataset import FolderInfo


# ---------------------------------------------------------------------------
# OCR intermediate file (step 1 output / step 2 input)
# ---------------------------------------------------------------------------

def write_ocr_output(folders: list[FolderInfo], ocr_texts: list[str], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pages = []
    for folder in folders:
        for local_i in range(folder.page_end - folder.page_start):
            pages.append({
                "page_index": folder.page_start + local_i,
                "original_page_index": folder.page_order_values[local_i],
                "ocr_text": ocr_texts[folder.page_start + local_i],
            })
    data = {
        "folders": [
            {
                "name": f.name,
                "page_start": f.page_start,
                "page_end": f.page_end,
                "gold_text": f.gold_text,
                "page_order_values": f.page_order_values,
            }
            for f in folders
        ],
        "pages": pages,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_ocr_output(path: str) -> tuple[list[FolderInfo], list[str]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    folders = [
        FolderInfo(
            name=fd["name"],
            page_start=fd["page_start"],
            page_end=fd["page_end"],
            gold_text=fd["gold_text"],
            page_order_values=fd.get("page_order_values", list(range(fd["page_end"] - fd["page_start"]))),
        )
        for fd in data["folders"]
    ]
    pages = sorted(data["pages"], key=lambda p: p["page_index"])
    return folders, [p["ocr_text"] for p in pages]


def write_jsonl(results: list[AlignmentResult], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            obj = {
                "folder_name": r.folder_name,
                "page_index_fixed": r.page_index_fixed,
                "original_page_index": r.original_page_index,
                "gold_start": r.gold_start,
                "gold_end": r.gold_end,
                "gold_text": r.gold_text,
                "ocr_text": r.ocr_text,
                "similarity_score": r.similarity_score,
                "confidence": r.confidence,
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def write_tsv(results: list[AlignmentResult], path: str) -> None:
    header = [
        "folder_name", "page_index_fixed", "original_page_index",
        "gold_start", "gold_end", "gold_text", "ocr_text",
        "similarity_score", "confidence",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        for r in results:
            row = [
                r.folder_name,
                str(r.page_index_fixed) if r.page_index_fixed is not None else "",
                str(r.original_page_index),
                str(r.gold_start),
                str(r.gold_end),
                r.gold_text.replace("\n", "\\n").replace("\t", "\\t"),
                r.ocr_text.replace("\n", "\\n").replace("\t", "\\t"),
                str(r.similarity_score),
                r.confidence,
            ]
            f.write("\t".join(row) + "\n")


def print_summary(results: list[AlignmentResult]) -> None:
    if not results:
        print("No results.")
        return

    aligned = [r for r in results if r.confidence not in ("skipped", "too-many-pages")]
    skipped = [r for r in results if r.confidence in ("skipped", "too-many-pages")]
    scores = [r.similarity_score for r in aligned]
    counts = {"high": 0, "medium": 0, "low": 0}
    for r in aligned:
        counts[r.confidence] += 1
    low_pages = [(r.folder_name, r.page_index_fixed) for r in aligned if r.confidence == "low"]

    print(f"\n=== Alignment Summary ===")
    print(f"Pages: {len(aligned)} aligned, {len(skipped)} skipped")
    if scores:
        print(f"Similarity — mean: {sum(scores)/len(scores):.3f}, "
              f"min: {min(scores):.3f}, max: {max(scores):.3f}")
    print(f"Confidence — high: {counts['high']}, "
          f"medium: {counts['medium']}, low: {counts['low']}")
    if low_pages:
        print(f"Low-confidence pages: {low_pages}")
