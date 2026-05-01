"""CLI orchestrator for gold text alignment to page images."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align gold transcript to handwritten page images via HTR + DP.",
    )
    parser.add_argument("--dataset", default="lapa-llm/lysty", help="HuggingFace dataset repo ID")
    parser.add_argument("--split", default="train", help="Dataset split to use")
    parser.add_argument(
        "--model",
        default="trocr-cyrillic",
        choices=["trocr-cyrillic", "ukr-htr-convtext", "cyrillic-trocr"],
        help="HTR model to use",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Compute device",
    )
    parser.add_argument("--cache-file", default="cache/ocr_cache.json", help="OCR disk cache path")
    parser.add_argument("--output-dir", default=".", help="Directory for results.jsonl / results.tsv")
    parser.add_argument(
        "--ocr-file",
        default=None,
        help="Path to OCR intermediate JSON (default: <output-dir>/ocr_output.json)",
    )
    parser.add_argument("--slack", type=float, default=0.15, help="DP search window fraction")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence cutoff for warnings")
    parser.add_argument("--no-cache", action="store_true", help="Ignore existing OCR cache")
    parser.add_argument("--inspect-only", action="store_true", help="Print dataset layout and exit")
    parser.add_argument("--image-column", default=None, help="Override inferred image column name")
    parser.add_argument("--text-column", default=None, help="Override inferred text column name")
    parser.add_argument("--dry-run", action="store_true", help="Synthetic 5-page test (no HF creds needed)")
    parser.add_argument("--limit", type=int, default=None, metavar="N", help="Process only the first N image_folders")
    parser.add_argument("--min-words", type=int, default=5, metavar="N", help="Skip pages with fewer than N words in OCR output")
    parser.add_argument("--max-folder-pages", type=int, default=4, metavar="N", help="Skip folders with more than N pages (default: 4)")
    parser.add_argument(
        "--step",
        default="all",
        choices=["all", "ocr", "align"],
        help=(
            "Which step to run: "
            "'ocr' runs HTR and writes <ocr-file>; "
            "'align' reads <ocr-file> and writes results; "
            "'all' runs both in sequence (default)"
        ),
    )
    return parser.parse_args()


def make_synthetic_data():
    """Build a synthetic 5-page dataset for --dry-run testing."""
    from PIL import Image, ImageDraw

    gold_text = (
        "This is the first page of the handwritten document with some text. "
        "The second page continues with more words and sentences here. "
        "On the third page we find additional content that was written carefully. "
        "The fourth page has yet more text that needs to be aligned properly. "
        "Finally the fifth page concludes the document with closing remarks."
    )
    page_texts = [
        "This is the first page of the handwritten document with some text.",
        "The second page continues with more words and sentences here.",
        "On the third page we find additional content that was written carefully.",
        "The fourth page has yet more text that needs to be aligned properly.",
        "Finally the fifth page concludes the document with closing remarks.",
    ]

    images = []
    for text in page_texts:
        img = Image.new("RGB", (640, 128), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((10, 40), text, fill=(0, 0, 0))
        images.append(img)

    ocr_texts = page_texts[:]
    return images, gold_text, ocr_texts


def _ocr_file_path(args) -> str:
    return args.ocr_file or str(Path(args.output_dir) / "ocr_output.json")


def run_ocr_step(args, token) -> tuple[list, list[str]]:
    from lysty.dataset import extract_pages, infer_layout, load_lysty
    from lysty.ocr import OcrCache, run_ocr_all_pages
    from lysty.output import write_ocr_output

    print(f"[dataset] Loading '{args.dataset}'...")
    dataset = load_lysty(args.dataset, token, split=args.split)
    layout = infer_layout(dataset, args.image_column, args.text_column)

    print("[dataset] Layout:")
    print(f"  image_column  : {layout.image_column}")
    print(f"  text_column   : {layout.text_column}")
    print(f"  folder_column : {layout.folder_column}")
    print(f"  order_column  : {layout.order_column}")
    print(f"  num_rows      : {len(dataset)}")

    if args.inspect_only:
        sys.exit(0)

    get_image, n_pages, folders = extract_pages(dataset, layout, limit=args.limit)
    print(f"[dataset] {len(folders)} folders, {n_pages} pages total")

    cache = OcrCache(args.cache_file, disabled=args.no_cache)
    ocr_texts = run_ocr_all_pages(get_image, n_pages, args.model, cache, args.device, token)

    ocr_file = _ocr_file_path(args)
    write_ocr_output(folders, ocr_texts, ocr_file)
    print(f"[ocr] Intermediate results written to {ocr_file}")

    return folders, ocr_texts


def _align_folder_worker(task):
    import time
    from lysty.alignment import AlignmentResult, dp_align_best_order

    folder_name, folder_ocr, gold_text, page_order_values, slack, min_words = task

    valid = [(i, t) for i, t in enumerate(folder_ocr) if len(t.split()) >= min_words]
    skipped_indices = [i for i, t in enumerate(folder_ocr) if len(t.split()) < min_words]

    skipped_results = [
        AlignmentResult(
            folder_name=folder_name,
            page_index_fixed=None,
            original_page_index=page_order_values[i],
            gold_start=0,
            gold_end=0,
            gold_text="",
            ocr_text=folder_ocr[i],
            similarity_score=0.0,
            confidence="skipped",
        )
        for i in skipped_indices
    ]

    if not valid:
        return folder_name, [], skipped_results, [], 0.0

    valid_indices, valid_ocr = zip(*valid)
    t0 = time.perf_counter()
    order, folder_results = dp_align_best_order(list(valid_ocr), gold_text, slack=slack)
    elapsed = time.perf_counter() - t0

    for fixed_i, (r, orig) in enumerate(zip(folder_results, order)):
        r.folder_name = folder_name
        r.page_index_fixed = fixed_i
        r.original_page_index = page_order_values[valid_indices[orig]]

    return folder_name, folder_results, skipped_results, order, elapsed


def run_align_step(args, folders: list, ocr_texts: list[str]) -> None:
    from multiprocessing import Pool
    from lysty.output import print_summary, write_jsonl, write_tsv

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[align] Running DP alignment...")
    results = []
    tasks = []
    for folder in folders:
        folder_ocr = ocr_texts[folder.page_start:folder.page_end]
        n_pages = len(folder_ocr)
        gold_words = len(folder.gold_text.split())
        n_valid = sum(1 for t in folder_ocr if len(t.split()) >= args.min_words)

        if n_pages > args.max_folder_pages:
            print(f"[align] {folder.name}: {n_pages} pages, {gold_words} gold words — skipped (>{args.max_folder_pages} pages)")
            from lysty.alignment import AlignmentResult
            for local_i, ocr_text in enumerate(folder_ocr):
                results.append(AlignmentResult(
                    folder_name=folder.name,
                    page_index_fixed=None,
                    original_page_index=folder.page_order_values[local_i],
                    gold_start=0,
                    gold_end=0,
                    gold_text="",
                    ocr_text=ocr_text,
                    similarity_score=0.0,
                    confidence="too-many-pages",
                ))
            continue

        print(f"[align] {folder.name}: {n_valid} pages, {gold_words} gold words")
        tasks.append((folder.name, folder_ocr, folder.gold_text, folder.page_order_values, args.slack, args.min_words))

    N = len(tasks)
    # with Pool() as pool:
    for i, (fname, folder_results, skipped_results, order, elapsed) in enumerate(map(_align_folder_worker, tasks), 1):
        print(f"[align {i}/{N}] {fname}: done in {elapsed:.2f}s")
        if list(order) != list(range(len(order))):
            print(f"[align {i}/{N}] {fname}: reordered pages {order}")
        results.extend(skipped_results)
        results.extend(folder_results)

    print_summary(results)
    write_jsonl(results, str(output_dir / "results.jsonl"))
    write_tsv(results, str(output_dir / "results.tsv"))
    print(f"\nResults written to {output_dir}/results.{{jsonl,tsv}}")


def main() -> None:
    args = parse_args()

    # --- Auth ---
    token = os.environ.get("HF_TOKEN")
    if not token and not args.dry_run and args.step != "align":
        try:
            from huggingface_hub import get_token
            token = get_token()
        except Exception:
            token = None
    if not token and not args.dry_run and args.step != "align":
        print(
            "Error: Not authenticated with HuggingFace.\n"
            "Run: huggingface-cli login\n"
            "Or set HF_TOKEN environment variable.\n"
            "Or use --dry-run for a synthetic test.",
            file=sys.stderr,
        )
        sys.exit(1)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # --- Dry run ---
    if args.dry_run:
        from lysty.dataset import FolderInfo
        print("[dry-run] Generating synthetic 5-page test...")
        _, gold_text, ocr_texts = make_synthetic_data()
        folders = [FolderInfo(name=str(i), page_start=i, page_end=i+1, gold_text=t, page_order_values=[i])
                   for i, t in enumerate(ocr_texts)]
        run_align_step(args, folders, ocr_texts)
        return

    # --- Step: OCR only ---
    if args.step == "ocr":
        run_ocr_step(args, token)
        return

    # --- Step: Align only ---
    if args.step == "align":
        from lysty.output import load_ocr_output
        ocr_file = _ocr_file_path(args)
        print(f"[align] Loading OCR output from {ocr_file}...")
        folders, ocr_texts = load_ocr_output(ocr_file)
        print(f"[align] {len(folders)} folders, {len(ocr_texts)} pages total")
        run_align_step(args, folders, ocr_texts)
        return

    # --- Step: All ---
    folders, ocr_texts = run_ocr_step(args, token)
    run_align_step(args, folders, ocr_texts)


if __name__ == "__main__":
    main()
