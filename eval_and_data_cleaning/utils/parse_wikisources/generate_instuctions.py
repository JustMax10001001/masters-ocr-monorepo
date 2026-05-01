import datasets
import pandas as pd
import random

# ocr prompts
OCR_PROMPTS = [
    "Що написано на зображеній сторінці?",
    "Прочитай текст на картинці",
    "OCR",
    "OCR сторінки",
    "Прочитай",
    "Опрацюй зображення та поверни текст",
    "витягни текст з цього зображення.",
    "what's written here?",
    "читай",
    "розпізнай текст на картинці",
    "розпізнай текст на зображенні",
]

def data_parser_internal(row: pd.Series):
    row["conversations"] = [
        {
            "role": "user",
            "content": random.choice(OCR_PROMPTS),
        },
        {
            "role": "assistant",
            "content": row["Text_Cleaned"],
        },
    ]

    return row

def main():
    dataset = datasets.load_dataset(
        "parquet",
        data_files="out/dataset.parquet",
        streaming=False,
    )

    dataset = dataset.map(
        data_parser_internal,
    )

    dataset = dataset.rename_column("Image_Filename", "image")
    dataset['train'].to_parquet("out/dataset.parquet")

if __name__ == "__main__":
    main()
