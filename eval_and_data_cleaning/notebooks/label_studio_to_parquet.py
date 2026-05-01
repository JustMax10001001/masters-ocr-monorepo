import marimo

__generated_with = "0.23.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import json
    from typing import Any
    from datasets import Dataset, Features, Value, Image
    from datasets import load_from_disk, load_dataset
    from datasets import DatasetDict, concatenate_datasets
    import random
    import pandas as pd
    import re


    from urllib.parse import urlparse, parse_qs
    import os

    return (
        Any,
        Dataset,
        DatasetDict,
        Features,
        Image,
        Value,
        concatenate_datasets,
        json,
        load_dataset,
        load_from_disk,
        mo,
        os,
        parse_qs,
        pd,
        re,
        urlparse,
    )


@app.cell
def _():
    import fasttext
    import numpy as np


    def _patched_predict(self, text, k=1, threshold=0.0, on_unicode_error="strict"):
        def check(entry):
            if entry.find("\n") != -1:
                raise ValueError("predict processes one line at a time (remove '\\n')")
            entry += "\n"
            return entry

        if isinstance(text, list):
            text = [check(t) for t in text]
            all_labels, all_probs = self.f.multilinePredict(text, k, threshold, on_unicode_error)
            return all_labels, [np.asarray(probs) for probs in all_probs]
        else:
            text = check(text)
            predictions = self.f.predict(text, k, threshold, on_unicode_error)
            if predictions:
                labels, probs = zip(*predictions)
            else:
                labels, probs = (), ()
            return labels, np.asarray(probs)

    fasttext.FastText._FastText.predict = _patched_predict
    fasttext_predictor = fasttext.load_model("lid.176.bin")
    return (fasttext_predictor,)


@app.cell
def _(Any, Dataset, Dict, List, json, os, parse_qs, pd, re, urlparse):
    def ls_localfiles_to_relpath(ls_image_value: str) -> str | None:
        """
        Label Studio часто зберігає шлях так:
          "/data/local-files/?d=masters/label-studio-lysty/validation_00000.jpg.png"
        Повертає "masters/label-studio-lysty/validation_00000.jpg.png"
        або None, якщо не вдалося розпарсити.
        """
        if not isinstance(ls_image_value, str) or not ls_image_value:
            return None

        # Може бути або повний URL, або просто path з query
        parsed = urlparse(ls_image_value)
        qs = parse_qs(parsed.query)

        # Найтиповіше: ?d=...
        if "d" in qs and len(qs["d"]) > 0:
            return qs["d"][0].lstrip("/")

        # Інколи можуть зберігати як прямий шлях (рідше)
        # Спробуємо евристику: якщо це виглядає як файл
        if "local-files" not in ls_image_value and os.path.splitext(ls_image_value)[1]:
            return ls_image_value.lstrip("/")

        return None


    def extract_transcription(task: dict[str, Any]) -> tuple[str | None, bool]:
        """
        Повертає (text, skipped_flag).
        skipped_flag=True якщо task/annotation виглядає як пропущений/скасований.
        """
        annotations = task.get("annotations") or []
        if not annotations:
            return None, True  # нічого не розмічено -> вважай як skipped

        # Візьмемо першу валідну (не cancelled) аннотацію
        for ann in annotations:
            if ann.get("was_cancelled") is True:
                continue

            results = ann.get("result") or []
            text_parts: List[str] = []
            for r in results:
                if r.get("from_name") == "transcription":
                    val = (r.get("value") or {}).get("text")
                    # Label Studio: value.text = ["..."]
                    if isinstance(val, list) and val:
                        text_parts.append(val[0])
                    elif isinstance(val, str) and val.strip():
                        text_parts.append(val)

            text = "\n".join([t for t in text_parts if isinstance(t, str) and t.strip()]).strip()
            if text:
                return text, False

            # якщо аннотація не cancelled, але тексту нема — це теж “skipped” для нашого use-case
            return None, True

        # всі аннотації cancelled
        return None, True


    def build_rows(
        ls_json_path: str,
        images_root: str,
        metadata_df: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        metadata_df = metadata_df.copy().set_index('image')
        with open(ls_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError()

        rows: List[Dict[str, Any]] = []
        for task in data:
            text, skipped = extract_transcription(task)
            if skipped:
                continue

            task_data = task.get("data") or {}
            rel = ls_localfiles_to_relpath(task_data.get("image", ""))
            if rel is None:
                continue

            img_path = os.path.join(images_root, rel)
            if not os.path.isfile(img_path):
                print(f"Skipping image {img_path}")
                continue

            image_name = task_data['image'].split("/")[-1]
            image_name = re.sub(r"(train|validation)_\d{5}_", "", image_name)
            meta_entry = metadata_df.loc[image_name]
            if isinstance(meta_entry, pd.DataFrame):
                print("Found multiple rows for query")
                meta_entry = meta_entry.iloc[0]

            rows.append(
                {
                    "id": task.get("id"),
                    "page_index": task_data.get("page_index"),
                    "image_filename": task_data.get("image_filename"),
                    "image": img_path,   # шлях; потім можемо “embed bytes”
                    "text": text,
                    "image_folder": meta_entry['image_folder'],
                    "text_file": meta_entry['text_file'],
                }
            )

        return rows


    def embed_image_bytes(ds: Dataset, keep_path: bool = True) -> Dataset:
        """
        Для HF Hub зазвичай краще, щоб parquet містив bytes зображень.
        Це робимо мапом: читаємо файл і кладемо bytes (та опціонально path).
        """
        def _read_bytes(ex):
            path = ex["image"].filename
            with open(path, "rb") as f:
                b = f.read()
            if keep_path:
                return {"image": {"path": path, "bytes": b}}
            else:
                return {"image": {"bytes": b}}

        ds = ds.map(_read_bytes, num_proc=None)
        return ds

    return build_rows, embed_image_bytes


@app.cell
def _(pd):
    pd.read_json("./data/lysty_validation_manual_annotation.json")
    return


@app.cell
def _(pd):
    _metadata_df = pd.concat([
        pd.read_csv("./data/label_studio_lysty_train_metadata.csv"),
        pd.read_csv("./data/label_studio_lysty_validation_metadata.csv"),
    ], ignore_index=True)#.set_index('image')
    # _metadata_df['image'] = _metadata_df['image'].str.slice(start=54).replace(r"(train|validation)_\d{5}_", "", regex=True)
    # _metadata_df.loc["/data/local-files/?d=masters/label-studio-lysty/validation_00000_2_Lyst_2_Lyst.jpg.png"]
    _metadata_df
    return


@app.cell
def _(Dataset, Features, Image, Value, build_rows, embed_image_bytes, pd):
    images_root = "/data/Projects/"
    anno_json, split = (
        "./data/lysty_validation_manual_annotation.json",
        "validation",
    )
    # anno_json, split = (
    #     "./data/lysty_train_dp_reviewed_label_studio.json",
    #     "train",
    # )
    _metadata_df = pd.concat([
        pd.read_csv("./data/label_studio_lysty_train_metadata.csv"),
        pd.read_csv("./data/label_studio_lysty_validation_metadata.csv"),
    ], ignore_index=True)
    _metadata_df['image'] = _metadata_df['image'].str.slice(start=54).replace(r"(train|validation)_\d{5}_", "", regex=True)
    rows = build_rows(anno_json, images_root, _metadata_df)
    features = Features(
        {
            "id": Value("int64"),
            "page_index": Value("int64"),
            "image_filename": Value("string"),
            "image_folder": Value("string"),
            "image": Image(),  # datasets.Image
            "text": Value("string"),
            "text_file": Value("string"),
        }
    )

    ds = Dataset.from_list(rows, features=features)
    ds = embed_image_bytes(ds, keep_path=True)
    ds = ds.cast_column("image", Image())
    ds.to_parquet(f"{split}.parquet")
    return


@app.cell
def _(Dataset):
    _val = Dataset.from_parquet("validation.parquet")
    _val_folders = set(_val['image_folder'])
    _train = Dataset.from_parquet("train.parquet")
    _remainder = _train.filter(lambda t: t['image_folder'] not in _val_folders)
    print(f"Train reduced from {len(_train)} to {len(_remainder)} due to contamination")
    _remainder.to_parquet("train_removed_val.parquet")
    return


@app.cell
def _(Dataset):
    Dataset.from_parquet("validation.parquet")['image_folder']
    return


@app.cell
def _(Dataset):
    Dataset.from_parquet("train.parquet")['image_folder']
    return


@app.cell
def _(Dataset, DatasetDict):

    splits_ds = DatasetDict(
        {
            "validation": Dataset.from_parquet("validation.parquet"),
            "train": Dataset.from_parquet("train_removed_val.parquet"),
        }
    )
    splits_ds.save_to_disk("data/lysty_manually_reviewed")
    return


@app.cell
def _(load_from_disk):
    load_from_disk("data/lysty_manually_reviewed/").push_to_hub("lapa-llm/lysty-manual-annotation-subset", private=True)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Concatenate and upload OCR dataset
    """)
    return


@app.cell
def _(concatenate_datasets, fasttext_predictor, load_dataset):
    _hf_ocr = load_dataset("JustQuiteMadMax/Wikisource-OCR-uk-clean")
    _hf_ocr = _hf_ocr.remove_columns("conversations")
    _new_parquet_ocr = load_dataset("parquet", data_files="./utils/parse_wiki/dataset.parquet")
    _new_parquet_ocr = _new_parquet_ocr.remove_columns("Unnamed: 0").rename_column("Image_Filename", "image")

    concat_ocr = concatenate_datasets([_hf_ocr['train'], _new_parquet_ocr['train']])
    def create_title(row):
        row['Book_Title'] = row['Title_Cleaned'].rsplit("/", maxsplit=1)[0]
        row['Text_Length'] = len(row['Text_Cleaned'])

        row['lang_0'] = None
        row['lang_0_prob'] = None
        row['lang_1'] = None
        row['lang_1_prob'] = None

        probs, labels = fasttext_predictor.predict(row['Text_Cleaned'].replace("\n", ""), k=2, threshold=0.1)

        for i, (p, l) in enumerate(zip(probs, labels)):
            row[f"lang_{i}"] = l[9:]
            row[f"lang_{i}_prob"] = p

        return row

    def _resize(d):
        for i in d['image']:
            i.thumbnail((1280, 1280))
        return d

    concat_ocr = concat_ocr.map(create_title)
    concat_ocr = concat_ocr.filter(lambda l: l > 50, input_columns=['Text_Length'])

    concat_ocr = concat_ocr.map(_resize, batched=True, num_proc=16, batch_size=100)
    return (concat_ocr,)


@app.cell
def _(concat_ocr):
    concat_ocr_df = concat_ocr.remove_columns("image").to_pandas()
    concat_ocr_df.groupby("Book_Title").agg(
        lang=("lang_0", lambda x: x.mode()[0]),
        lang_ratio=("lang_0", lambda x: x.value_counts().iloc[0] / len(x)),
        mean_prob_0=("lang_0_prob", "mean"),
        page_count=("Text_Cleaned", "count"),
        text_sample=("Text_Cleaned", "first")
    )
    return (concat_ocr_df,)


@app.cell
def _():
    selected_val_books = [
        "Сторінка:Універсал національної єдності.djvu",
        "Сторінка:Рішення Дніпропетровської обласної ради 1998.10.16 №70-3 XXIII.djvu",
        "Сторінка:Ідея та дійсність (1932).djvu",
        "Сторінка:М. Савур-Ципріянович. Останні дні Вячеслава Липинського (1932).djvu",
        "Сторінка:Володимир Загайкевич. На Поділлі (1938).djvu",
        "Сторінка:Letter from Yanukovych to Putin (2014-03-01).pdf",
        "Сторінка:Воля. – 1920. – Т. 2, Рік 2. – Ч. 1-10.djvu",
        "Сторінка:Верховний Суд України. Постанова по справі №21-417а13 (2013).djvu",
        "Сторінка:Вячеслав Липинський Твори Т. 2 Участь шляхти у Великому Українському Повстанні під проводом Богдана Хмельницького (1980).djvu",
        "Сторінка:Науковий збірник за рік 1925.pdf",
        "Сторінка:Історичні джерела та їх використання. Вип. 2 (1966).pdf",
        "Сторінка:Вячеслав Липинський. Листи до Олександра Барвінського.djvu",
        "Сторінка:Постанова Верховної Ради України про день незалежності. 20 лютого 1992.djvu",
        "Сторінка:Про походженє людини (1919).djvu",
        "Сторінка:Коцюбинський М. Твори в 2-х т. Т. 2 (1955).djvu",
        "Сторінка:Еміль Золя. Мрія (1932).djvu",
        "Сторінка:Повне видання творів Тараса Шевченка.\nТом 10.pdf",
        "Сторінка:Богдан-Ігор Антонич. Ротації. (1938).djvu",
        "Сторінка:Тимчасовий Закон Ради Міністрів від 1.8.1918 «Про верховне управління Державою..».djvu",
        "Сторінка:Грушевський М. Якої автономії і федерації хоче Україна (1917).djvu",
        "Сторінка:Lyrics by Anatoly Svydnytski.djvu",
        "Сторінка:Історично-географічний збірник. Том 3 (1929).djvu",
        "Сторінка:Україна в міжнародних відносинах. Енциклопедичний словник-довідник. Випуск 6 (2016).pdf",
        "Сторінка:Д. Мамин-Сібіряк. Старий Горобець (1919).djvu",
        "Сторінка:Микола Сціборський. Демократія (1942).djvu",
        "Сторінка:Яків Жарко. Діткам (1930ті).djvu",
        "Сторінка:Юрій Отрошенко.\nП'єси і переклади співаної поезії.djvu",
        "Сторінка:Стенограма засідання Ради національної безпеки і оборони України від 28 лютого 2014 року.djvu",
        "Сторінка:Шпитко Осип - Хруніяда. Балляда про Микиту Хруня як він жив і загинув (1913).djvu",
        "Сторінка:Іван Франко. Ріпка (1918).djvu",
        "Сторінка:Журнал «Краєзнавство», 2009. – Ч. 1–2.pdf",
    ]
    return (selected_val_books,)


@app.cell
def _(concat_ocr_df, selected_val_books):
    concat_ocr_df[concat_ocr_df['Book_Title'].isin(selected_val_books)]
    return


@app.cell
def _():
    # concat_ocr.push_to_hub("JustQuiteMadMax/Wikisource-OCR-uk-clean-expanded")
    return


@app.cell
def _(Dataset, DatasetDict, selected_val_books):
    # def split_dataset_into_train_val(
    #     ds: Dataset,
    #     group_column: str,
    #     seed: int = 42,
    #     val_frac: float = 0.2,
    # ) -> DatasetDict:
    #     groups = list(set(ds[group_column]))
    #     rng = random.Random(seed)
    #     rng.shuffle(groups)

    #     n_val = max(1, int(len(groups) * val_frac))
    #     val_groups = set(groups[:n_val])

    #     print("Val groups: ", *val_groups, sep='\n')

    #     val_ds = ds.filter(lambda x: x[group_column] in val_groups, num_proc=8)
    #     train_ds = ds.filter(lambda x: x[group_column] not in val_groups, num_proc=8)

    #     print(f"Split sizes: train: {len(train_ds)}, val: {len(val_ds)}")

    #     ds_dict = DatasetDict({
    #         "train": train_ds,
    #         "validation": val_ds,
    #     })
    #     return ds_dict
    def split_dataset_into_train_val(
        ds: Dataset,
    ) -> DatasetDict:
        val_subset = ds.filter(lambda t: t in selected_val_books, input_columns=['Book_Title'])
        train_subset = ds.filter(lambda t: t not in selected_val_books, input_columns=['Book_Title'])

        ds_dict = DatasetDict({
            "train": train_subset,
            "validation": val_subset,
        })
        return ds_dict

    return (split_dataset_into_train_val,)


@app.cell
def _(concat_ocr):
    concat_ocr[0]
    return


@app.cell
def _(concat_ocr):
    concat_ocr[0]['image'].height
    return


@app.cell
def _(concat_ocr, split_dataset_into_train_val):
    concat_ocr_splits = split_dataset_into_train_val(concat_ocr,)
    # concat_ocr_splits
    concat_ocr_splits.push_to_hub("JustQuiteMadMax/Wikisource-OCR-uk-clean-expanded", num_proc=16)
    return


@app.cell
def _(load_dataset):
    load_dataset("JustQuiteMadMax/Wikisource-OCR-uk-clean-expanded")['train'][0]['image'].size
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Ukrainian handwritten text
    """)
    return


@app.cell
def _(load_dataset):
    _ds = load_dataset("parquet", data_files="./data/ukrainian-handwritten-text.parquet")
    def _resize(d):
        for i in d['image']:
            i.thumbnail((1280, 1280))
        return d

    _ds = _ds.map(_resize, batched=True, num_proc=16, batch_size=100)
    _ds.push_to_hub("JustQuiteMadMax/ukrainian-handwritten-text-full-pages", private=True)
    return


@app.cell
def _(load_dataset):
    load_dataset("JustQuiteMadMax/ukrainian-handwritten-text-full-pages")['train'][0]['image'].size
    return


if __name__ == "__main__":
    app.run()
