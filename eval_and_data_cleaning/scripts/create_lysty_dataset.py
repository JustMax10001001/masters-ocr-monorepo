from pathlib import Path
import pandas as pd
import click
import cv2
import numpy as np
import re
from pdf2image import convert_from_path

TARGET_FORMAT = ".jpg"
duplicate_copy_re = re.compile(r"\(\d+\)")

def fix_page_ordering(image_paths: list[Path]) -> list[Path]:
    """
    Fix page ordering by moving the image with "(1)" suffix to the front.
    """
    if len(image_paths) <= 1:
        return image_paths

    first_image_contains_duplicate_mark = duplicate_copy_re.search(image_paths[0].name)
    all_images_contain_duplicate_mark = all(duplicate_copy_re.search(p.name) for p in image_paths)

    should_reorder = first_image_contains_duplicate_mark and not all_images_contain_duplicate_mark

    if should_reorder:
        image_paths.insert(0, image_paths.pop(-1))
    
    return image_paths


def load_image_as_bytes(image_path: Path) -> bytes | list[bytes]:
    suffix = image_path.suffix.lower()

    if suffix == ".pdf":
        images = convert_from_path(image_path, dpi=200)
        image_bytes_list = []

        for img in images:
            img_array = np.array(img.convert("RGB"))
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            success, encoded = cv2.imencode(TARGET_FORMAT, img_bgr)
            if not success:
                raise ValueError(f"Failed to encode image from {image_path}")

            image_bytes_list.append(encoded.tobytes())

        return image_bytes_list

    else:
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")
        success, encoded = cv2.imencode(TARGET_FORMAT, img)
        if not success:
            raise ValueError(f"Failed to encode image: {image_path}")

        return encoded.tobytes()


@click.command()
@click.option(
    "--root-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("."),
    help="Project root directory.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output parquet file path. Defaults to data/lysty_dataset.parquet",
)
def main(root_dir: Path, output: Path | None):
    """Create a parquet dataset from lysty images and texts."""
    data_dir = root_dir / "data"
    lysty_dir = data_dir / "lysty"
    images_dir = lysty_dir / "images"
    texts_dir = lysty_dir / "texts"
    mapping_path = data_dir / "lysty_mapping.csv"

    if output is None:
        output = data_dir / "lysty_dataset.parquet"

    if not mapping_path.exists():
        click.echo(f"Error: Mapping file not found at {mapping_path}", err=True)
        return

    if not images_dir.exists() or not texts_dir.exists():
        click.echo(f"Error: Data directories not found at {lysty_dir}", err=True)
        return

    click.echo(f"Loading mapping from {mapping_path}...")
    mapping_df = pd.read_csv(mapping_path)

    matched_df = mapping_df[
        mapping_df["text_file"].notna() & mapping_df["image_folder"].notna()
    ].copy()

    click.echo(f"Found {len(matched_df)} matched image-text pairs")

    dataset_rows = []
    total_pages = 0
    with click.progressbar(
        matched_df.iterrows(), length=len(matched_df), label="Processing pairs"
    ) as bar:
        for _, row in bar:
            image_folder = images_dir / row["image_folder"]
            text_file = texts_dir / row["text_file"]

            with open(text_file, "r", encoding="utf-8") as f:
                ground_truth = f.read().strip()

            file_paths = sorted(list(image_folder.glob("*")))

            file_paths = [
                p
                for p in file_paths
                if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg", ".pdf"]
            ]

            file_paths = fix_page_ordering(file_paths)

            page_idx = 0
            doc_pages = 0
            for file_path in file_paths:
                try:
                    result = load_image_as_bytes(file_path)

                    if isinstance(result, list):
                        for pdf_page_bytes in result:
                            dataset_rows.append(
                                {
                                    "image": pdf_page_bytes,
                                    "page_index": page_idx,
                                    "ground_truth": ground_truth,
                                    "image_folder": row["image_folder"],
                                    "text_file": row["text_file"],
                                    "image_filename": file_path.name,
                                }
                            )
                            page_idx += 1
                            total_pages += 1
                            doc_pages += 1
                    else:
                        dataset_rows.append(
                            {
                                "image": result,
                                "page_index": page_idx,
                                "ground_truth": ground_truth,
                                "image_folder": row["image_folder"],
                                "text_file": row["text_file"],
                                "image_filename": file_path.name,
                            }
                        )
                        page_idx += 1
                        total_pages += 1
                        doc_pages += 1
                except Exception as e:
                    click.echo(
                        f"\nWarning: Failed to process {file_path}: {e}", err=True
                    )

            click.echo(f"\n[DOC] {row['image_folder']}: {doc_pages} pages")

    click.echo(
        f"\nProcessed {total_pages} total pages from {len(matched_df)} documents"
    )

    click.echo("Creating parquet dataset...")
    dataset_df = pd.DataFrame(dataset_rows)

    click.echo(f"Saving to {output}...")
    dataset_df["image"].attrs = {"dtype": "image"}
    dataset_df.to_parquet(output, engine="pyarrow", index=False)

    click.echo("\nDataset saved successfully!")
    click.echo(f"  Total rows: {len(dataset_df)}")
    click.echo(f"  Unique documents: {dataset_df['image_folder'].nunique()}")
    click.echo(
        f"  Average pages per document: {len(dataset_df) / dataset_df['image_folder'].nunique():.2f}"
    )
    click.echo(f"  Output: {output}")


if __name__ == "__main__":
    main()
