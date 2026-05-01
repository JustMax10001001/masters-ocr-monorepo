import marimo

__generated_with = "0.23.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import datasets
    import pandas as pd
    from pathlib import Path
    import numpy as np
    import cv2
    from uuid import uuid4
    import json

    image_export_path = Path('/data/Projects/masters/label-studio-lysty-train/')
    image_export_path.mkdir(exist_ok=True)
    label_studio_document_root = Path('/data/Projects/')

    def resize_to_fit(image: np.ndarray, max_dimension: int):
        h, w = image.shape[:2]

        if h <= max_dimension and w <= max_dimension:
            return image

        if h > w:
            ratio = max_dimension / float(h)
            new_h = max_dimension
            new_w = int(w * ratio)
        else:
            ratio = max_dimension / float(w)
            new_w = max_dimension
            new_h = int(h * ratio)

        if ratio < 1:
            interpolation = cv2.INTER_AREA
        else:
            interpolation = cv2.INTER_CUBI

        resized_image = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

        return resized_image

    return (
        cv2,
        datasets,
        image_export_path,
        json,
        label_studio_document_root,
        mo,
        np,
        pd,
        resize_to_fit,
        uuid4,
    )


@app.cell
def _(datasets):
    _ds = datasets.load_from_disk("./data/lysty_hf")
    ds_train = _ds['train']
    ds_val = _ds['validation']
    return ds_train, ds_val


@app.cell
def _(ds_train):
    ds_train['image_folder']
    return


@app.cell
def _(ds_val):
    ds_val['image_folder']
    return


@app.cell
def _(
    cv2,
    ds_train,
    image_export_path,
    label_studio_document_root,
    mo,
    np,
    pd,
    resize_to_fit,
):
    _ds, _split = ds_train, "train"
    # _ds, _split = ds_val, "validation"

    _entries = []
    _metadata_lookup_entries = []

    for i in mo.status.progress_bar(list(range(len(_ds)))):
        entry = _ds[i]
        abs_path = image_export_path / f"{_split}_{i:05d}_{entry['image_folder']}_{entry['image_filename']}.png"
        im = np.array(entry['image'])
        im = resize_to_fit(im, 1280)
        im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(abs_path), im)

        rel_path = abs_path.relative_to(label_studio_document_root)
        ls_path = f"/data/local-files/?d={rel_path}"
        _entries.append({
            "image": ls_path,
            "page_index": entry['page_index'],
            "image_filename": entry['image_filename'],
            "image_folder": entry["image_folder"],
            "lyst_text": entry['ground_truth'],
        })

        _metadata_lookup_entries.append({
            "image": ls_path,
            "image_folder": entry['image_folder'],
            "image_filename": entry['image_filename'],
            "text_file": entry['text_file'],
        })

        # break

    pd.DataFrame(_entries).to_csv(f"./data/label_studio_lysty_{_split}.csv", index=False)
    pd.DataFrame(_metadata_lookup_entries).to_csv(f"./data/label_studio_lysty_{_split}_metadata.csv", index=False)
    return


@app.cell
def _():
    return


@app.cell
def _(pd):
    lysty_df = pd.read_parquet('data/lysty_dataset.parquet')
    lysty_df = lysty_df.drop(columns=["image"])
    lysty_df
    return (lysty_df,)


@app.cell
def _(lysty_df):
    lysty_df[lysty_df.ground_truth.str.contains("Святому")]
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Generate label studio annotations from automatic markup
    """)
    return


@app.cell
def _(json, mo, np, pd, uuid4):
    _train_df = pd.read_csv(f"./data/label_studio_lysty_train.csv")

    # step 1 - import train csv to label studio
    # step 2 - export json from label studio
    # step 3 - run this script
    # step 4 - remove all tasks and import the new annotations
    # step 5 - go to label_studio_to_parquet notebook and export reviewed annotations
    _raw_anno_df = pd.read_json("./data/raw_label_studio_lysty_train_tasks.json")
    _raw_anno_df = (
        _raw_anno_df.join(pd.json_normalize(_raw_anno_df["data"]), how="inner")
        .drop(columns="data")
        .set_index(["image_folder", "page_index"])
    )

    _auto_anno_df = pd.read_json(f"./data/lysty_train_dp_output.jsonl", lines=True).set_index(
        ["folder_name", "original_page_index"]
    )
    _entries_to_save = []
    _i = 0
    for _, d in mo.status.progress_bar(_train_df.iterrows(), total=len(_train_df)):
        _i += 1
        ddict = d.to_dict()
        image = ddict["image_folder"]
        pi = ddict["page_index"]
        print((image, pi))
        task_id = _raw_anno_df.loc[image, pi]["id"].item()

        if (image, pi) not in _auto_anno_df.index:
            # could be a problem with detecting lines, running OCR, or otherwise
            print("SKIPPED")
            continue

        # page_index is source, pageIndex is annotated...
        auto_anno = _auto_anno_df.loc[image, pi]

        fixedPageIndex = auto_anno["page_index_fixed"].item()
        fixedPageIndex = fixedPageIndex if np.isnan(fixedPageIndex) else int(fixedPageIndex)
        print("fixed page index: ", fixedPageIndex)

        if np.isnan(auto_anno["page_index_fixed"]):
            # this annotation failed
            annotation_result = []
        else:
            annotation_result = [
                {
                    "value": {"number": fixedPageIndex},
                    "id": str(uuid4()),
                    "from_name": "pageIndex",
                    "to_name": "image",
                    "type": "number",
                    "origin": "manual",
                },
                {
                    "value": {"text": [auto_anno["gold_text"]]},
                    "id": str(uuid4()),
                    "from_name": "transcription",
                    "to_name": "image",
                    "type": "textarea",
                    "origin": "manual",
                },
            ]


        new_dict = {
            # "id": id,
            "data": {**ddict},
            # "project": 5,
            "annotations": [
                {
                    "id": _i,
                    "result": annotation_result,
                }
            ],
        }

        _entries_to_save.append(new_dict)

    with open("./data/lysty_train_dp_matched_label_studio_for_import.json", "wt") as _f:
        json.dump(_entries_to_save, _f)
    return


@app.cell
def _():
    """{
      "Unnamed: 0": 2,
      "image": "\/data\/local-files\/?d=masters\/label-studio-lysty-train\/train_00002_4_Lyst_4_lyst (1).jpg.png",
      "page_index": 0,
      "image_filename": "4_lyst (1).jpg",
      "lyst_text": "Добрий день, мої рідні! Привіт Вам з Полтавщини, Диканського району. Приїхали ми в Полтаву в п'ятницю вечером в 9 годині. З цього колгоспу, де давав телеграму, не було нікого, але були покупці з другого колгоспу і так ми опинились в селі Петроградівка. В суботу оформилися в конторі. Живем в колгоспному готелі, всі в одній кімнаті. Шість мужчин і шість жінок. Кімнату розділили на дві половини простинями поки що, тому що немає місць, багато приїжджих людей. Площу вже бачили, не дуже страшна, говорять жінки працювати можна.\nА тепер одна неприємність, я забув вдома паспорт і ви мусите його вислати зараз як дістанете листа. Оксана бо хтось другий ідіть на пошту і там взнаєте як його вислати. Мій точний адрес:\nПолтавська обл.\nДиканський р-н.\nс. Петро-Давидів\nПаспорт вишліть цінною бандероллю, обов'язково. Поки все.\nТато",
      "id": 6069,
      "pageIndex": [
        {
          "number": 1
        }
      ],
      "transcription": "Площу вже бачили, не дуже страшна, говорять жінки працювати можна.\nА тепер одна неприємність, я забув вдома паспорт і ви мусите його вислати зараз як дістанете листа. Оксана бо хтось другий ідіть на пошту і там взнаєте як його вислати. Мій точний адрес:\nПолтавська обл.\nДиканський р-н.\nс. Петро-Давидів\nПаспорт вишліть цінною бандероллю, обов'язково. Поки все.\nТато",
      "annotator": 2,
      "annotation_id": 372,
      "created_at": "2026-03-31T22:07:25.265766Z",
      "updated_at": "2026-03-31T22:07:25.265782Z",
      "lead_time": 15.721
    },"""
    return


@app.cell
def _(pd):
    pd.read_json(f"./data/lysty_train_dp_matched.jsonl", lines=True)
    return


@app.cell
def _(pd):
    pd.read_csv(f"./data/label_studio_lysty_train.csv")
    return


@app.cell
def _(pd):
    _raw_anno_df = pd.read_json("./data/raw_label_studio_lysty_train_tasks.json")
    _raw_anno_df = (
        _raw_anno_df.join(pd.json_normalize(_raw_anno_df["data"]), how="inner")
        .drop(columns="data")
        .set_index(["image_folder", "page_index"])
    )

    # _raw_anno_df.loc['1_Lyst', 0]['id'].item()
    _raw_anno_df.loc["4_Lyst", 1]
    return


@app.cell
def _(pd):
    pd.read_csv(f"./data/label_studio_lysty_train.csv")
    return


@app.cell
def _(ds_train, pd):
    _f = ds_train['image_folder']
    _pi = ds_train['page_index']

    _df = pd.DataFrame(data={"imf": _f, "pi": _pi})
    _df['dum'] = 1
    # _df = _df.set_index(["imf", "pi"])
    _df.drop_duplicates()
    return


@app.cell
def _(datasets):
    ds = datasets.load_dataset("parquet", data_files="data/lysty_dataset.parquet", split='train')
    ds['text_file']
    return


if __name__ == "__main__":
    app.run()
