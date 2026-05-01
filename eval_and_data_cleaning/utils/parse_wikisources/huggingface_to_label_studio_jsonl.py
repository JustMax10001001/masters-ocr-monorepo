import click
from pathlib import Path
from PIL.Image import Image
from datasets import load_dataset


def clean_up_title(title: str) -> str:
    return title.replace("/", "_").replace(":", "_").replace("(", "_").replace(")", "_").replace("\n", "_")


def process_single_row_partial(
    title_column: str,
    text_column: str,
    image_column: str,
    output_path: Path,
    label_studio_root: Path,
):
    def process_single_row(row: dict[str, str | Image], index: int) -> dict[str, str]:
        title = row[title_column]
        text = row[text_column]
        image = row[image_column]

        assert isinstance(title, str)
        assert isinstance(text, str)
        assert isinstance(image, Image)

        partition = index // 1000
        image_output_dir = output_path / f"{partition:03d}"
        image_output_dir.mkdir(parents=True, exist_ok=True)
        image_path = image_output_dir / f"{clean_up_title(title)}.png"

        with open(image_path, "wb") as f:
            image.save(f, "PNG")

        return {
            "title": title,
            "text": text,
            "image": "/data/local-files/?d="
            + str(image_path.relative_to(label_studio_root)),
        }

    return process_single_row


@click.command()
@click.argument("huggingface_dataset", required=True, type=str)
@click.option("--title-column", "title_column", type=str, default="Title_Cleaned")
@click.option("--text-column", "text_column", type=str, default="Text_Cleaned")
@click.option("--image-column", "image_column", type=str, default="Image_Filename")
@click.option(
    "--output",
    "output_path",
    required=True,
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
)
@click.option(
    "--label-studio-root",
    "label_studio_root",
    required=True,
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
)
def main(
    huggingface_dataset: str,
    title_column: str,
    text_column: str,
    image_column: str,
    output_path: Path,
    label_studio_root: Path,
):
    dataset = load_dataset(
        "parquet",
        data_dir="out",
        streaming=False,
        split="train",
    )

    print(f"Saving to {output_path.absolute()}")
    output_path.mkdir(parents=True, exist_ok=True)

    mapped = dataset.map(
        process_single_row_partial(
            title_column,
            text_column,
            image_column,
            output_path,
            label_studio_root,
        ),
        with_indices=True,
        num_proc=16,
    )

    mapped = mapped.select_columns(["title", "text", "image"])

    mapped.to_json(output_path / "data.jsonl", orient="records", lines=True)


if __name__ == "__main__":
    main()
