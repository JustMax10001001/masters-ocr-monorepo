import marimo

__generated_with = "0.23.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import cv2
    from pathlib import Path
    import pandas as pd
    import numpy as np

    root_path = Path("./data/ukrainian-handwritten-text/OriginalPhotos/")
    return Path, cv2, mo, np, pd, root_path


@app.cell
def _():
    import re
    re.sub(r'a0\d-0\d\d-00\d\d-\d\d\.png.+', "", "sadfsadf a01-005-0023-02.png\tбільше цінувати, коли світ")
    return


@app.cell
def _(pd, root_path):
    meta_df = pd.read_csv(root_path / ".." / "METAFILE.tsv", sep='\t', engine='pyarrow')

    meta_df['task'] = meta_df['filename'].str.split('-', expand=True)[1]
    meta_df['subm_id'] = meta_df['filename'].str.split('-', expand=True)[2]
    # pat = re.compile(r'\sa0\d-0\d\d-00\d\d-\d\d\.png.+')
    # meta_df['transcription_fixed'] = meta_df['transcription'].str.replace(pat, '', regex=True)
    # meta_df = meta_df[meta_df['task'].isin(["082"])] # its bwoken :(
    meta_df
    return (meta_df,)


@app.cell
def _(advanced_merge, first_submissions, meta_df):
    _first_submissions = meta_df.groupby(by=["task"]).first().reset_index().set_index(["task", "subm_id"])

    _unmerged_golds = meta_df[meta_df.set_index(["task", "subm_id"]).index.isin(first_submissions.index)].reset_index(
        drop=True
    )



    _golds_df = _unmerged_golds.drop(columns=['filename']).groupby(["task", "subm_id"]).agg(advanced_merge)['transcription']
    _golds_df = _golds_df.reset_index()
    _golds_df = _golds_df[~_golds_df['task'].isin(["005", "013", "022", "082", "034", "155", "337"])]
    _golds_df
    return


@app.cell
def _(meta_df, pd):
    def advanced_merge(a: list[str]) -> str:
        a = a.to_list()
        parts = []
        for s in a[:-1]:
            parts.append(s)
            if s.endswith('-'):
                if len(s) >= 2 and str.isalpha(s[-2]):
                    continue
                # else it's an em-dash
            parts.append(' ')
        parts.append(a[-1])

        return ''.join(parts)

    first_submissions = meta_df.groupby(by=["task"]).first().reset_index().set_index(["task", "subm_id"])

    unmerged_golds = meta_df[meta_df.set_index(["task", "subm_id"]).index.isin(first_submissions.index)].reset_index(
        drop=True
    )
    golds_df = unmerged_golds
    golds_df = unmerged_golds.drop(columns=["filename"]).groupby(["task", "subm_id"]).agg(advanced_merge)["transcription"]
    golds_df = golds_df.reset_index()
    golds_df = golds_df[~golds_df["task"].isin(["005", "013", "022", "041", "082", "034", "155", "337"])]  # its bwoken :(

    # golds_df["005", "0000"] = "\"Горіхи, зокрема мигдаль, стали більше цінувати, коли світ усвідомив неймовірно поживну цінність мигдалю й те, яку користь він приносить організму\", — пояснює 70-літній Девід Фіппен, який усе життя вирощує ці дерева на найкращих сільськогосподарських землях центральної Каліфорнії, що в Сполучених Штатах Америки."
    # golds_df["013", "0000"] = "Наприкінці ХІХ століття англійці ввели в моду різнокольорові конверти, що відзначали окремі дні тижня: у понеділок було прийнято писати листи на папері кольору морської хвилі, у вівторок — на блідо-рожевому, у середу — на сірому, щочетверга — на світло-блакитному, щоп'ятниці — на сріблястому, у суботу — на жовтому, а в неділю — на білому папері."
    # golds_df["022", "0000"] = "\"Мурал-арт — це осучаснена традиція розпису хати. Його можна назвати явищем фольклору, - вважає професор університету Олена Івановська. — Ми зараз у такій соціально-політичній ситуації, що можна розглядати цю орнаменталістику, яка постає на бруківці, на будинках, як своєрідне маркування свого простору\"."
    # golds_df["082", "0000"] = "Фразеологізми часто використовують в своїх творах, віршах всі автори, адже вони прикрашають твір, надають йому глибокого змісту; наприклад, \"Він відразу запалився бажанням вилити хоч раз перед живою, чужою людиною свою душу\"; \"А мені так і кортить розпитати про Марію, так і крутиться на язиці ймення її, та ніяково розпитувати\"."
    fixed_df = pd.DataFrame(
        data={
            "transcription": [
                '"Горіхи, зокрема мигдаль, стали більше цінувати, коли світ усвідомив неймовірно поживну цінність мигдалю й те, яку користь він приносить організму", — пояснює 70-літній Девід Фіппен, який усе життя вирощує ці дерева на найкращих сільськогосподарських землях центральної Каліфорнії, що в Сполучених Штатах Америки.',
                "Наприкінці ХІХ століття англійці ввели в моду різнокольорові конверти, що відзначали окремі дні тижня: у понеділок було прийнято писати листи на папері кольору морської хвилі, у вівторок — на блідо-рожевому, у середу — на сірому, щочетверга — на світло-блакитному, щоп'ятниці — на сріблястому, у суботу — на жовтому, а в неділю — на білому папері.",
                '"Мурал-арт — це осучаснена традиція розпису хати. Його можна назвати явищем фольклору, - вважає професор університету Олена Івановська. — Ми зараз у такій соціально-політичній ситуації, що можна розглядати цю орнаменталістику, яка постає на бруківці, на будинках, як своєрідне маркування свого простору".',
                'Фразеологізми часто використовують в своїх творах, віршах всі автори, адже вони прикрашають твір, надають йому глибокого змісту; наприклад, "Він відразу запалився бажанням вилити хоч раз перед живою, чужою людиною свою душу"; "А мені так і кортить розпитати про Марію, так і крутиться на язиці ймення її, та ніяково розпитувати".',
                "У південно-східній частині Подільської височини є невисокі вапнякові пасма з мальовничими вершинами, залишки давнього тропічного Сарматського моря, яке плескалося тут десь двадцять-двадцять п'ять мільйонів років тому.",
                "Є особливе задоволення у тому, щоб пити гарячий чай, загорнувшись у плед, слухаючи, як вітер за вікном шаленіє, і відчуваючи, що тут, у твоєму затишному куточку, тобі нічого не загрожує.",
                "Попри величезну кількість інформації, яка доступна кожному завдяки інтернету, рівень освіченості людей не завжди зростає, адже багато хто споживає лише розважальний контент, не намагаючись заглиблюватися у серйозні теми, що потребують аналізу та роздумів.",
                "Речовини, які виділяє неопалима купина, здатні спричинити серйозні пошкодження шкіри до пухирів і підвищення температури тіла."
            ],
            "task": ["005", "013", "022", "082", "034", "155", "337", "041"],
            "subm_id": ["0000"] * 8,
        }
    )

    golds_df = pd.concat((golds_df, fixed_df), ignore_index=True)
    golds_df = golds_df.set_index(["task"])
    golds_df.sort_index(inplace=True)


    golds_df.to_csv("original_golds.csv")
    # golds_df
    golds_df["num_words"] = golds_df["transcription"].str.split("\\s", regex=True).str.len()
    golds_df
    return advanced_merge, first_submissions, golds_df


@app.cell
def _(meta_df):
    # per_submission_golds_df = meta_df.drop(columns=['filename']).groupby(["task", "subm_id"]).agg(' '.join)['transcription']
    # per_submission_golds_df
    # valid_submissions = meta_df.set_index(["task", "subm_id"])
    # valid_submissions = valid_submissions[~valid_submissions.index.duplicated()].drop(['filename', 'transcription'])
    valid_submissions = meta_df.groupby(["task", "subm_id"]).agg(count=("filename", "count"))
    valid_submissions
    return (valid_submissions,)


@app.cell
def _(golds_df, valid_submissions):
    num_submissions = valid_submissions.reset_index().groupby("task").agg(count=("subm_id", "count"))
    num_submissions['num_words'] = num_submissions['count'] * golds_df['num_words']
    num_submissions['num_words'].sum()
    return


@app.cell
def _(root_path):
    images = list(root_path.glob("*.png"))
    len(images)
    return (images,)


@app.cell
def _(images, valid_submissions):
    valid_images = ((i, *i.stem.split("-")[1:3]) for i in images)
    valid_images = [(i, task, subm_id) for i, task, subm_id in valid_images if (task, subm_id) in valid_submissions.index]
    valid_images[0]
    # next(valid_images)
    return (valid_images,)


@app.cell
def _(images):
    images[0]
    return


@app.cell
def _(images, mo):
    mo.image(images[0])
    return


@app.cell
def _(cv2, images, np):
    np.unique(cv2.imread(str(images[0])))
    return


@app.cell
def _(Path, golds_df):
    from typing import Iterable, Sequence

    from datasets import Dataset, Image
    from PIL import Image as PILImage


    def make_hf_parquet_dataset(
        image_paths: Sequence[tuple[str, str, str]],
        out_parquet: str,
        apply_crop: bool = False,
        crop_box: tuple[int, int, int, int] | None = None,
    ) -> Dataset:
        texts = [golds_df.loc[task, 'transcription'] for _, task, _ in image_paths]

        image_paths = [str(Path(p)) for p, _, _ in image_paths]
        missing = [p for p in image_paths if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} image files. Example: {missing[:3]}"
            )



        ds = Dataset.from_dict({"image": image_paths, "text": texts})
        ds = ds.cast_column("image", Image())

        if apply_crop:
            if crop_box is None:
                raise ValueError("crop_box must be provided when apply_crop=True")

            def preprocess(example):
                img = example["image"]
                img = img.crop(crop_box)
                img.thumbnail((1280, 1280))

                return {"image": img}

            ds = ds.map(preprocess, num_proc=12)

        ds.to_parquet(out_parquet)

        return ds

    return PILImage, make_hf_parquet_dataset


@app.cell
def _(mo, valid_images):
    slider = mo.ui.slider(0, len(valid_images) - 1)
    slider
    return (slider,)


@app.cell
def _(PILImage, slider, valid_images):
    PILImage.open(valid_images[slider.value or 0][0]).crop((00, 520, 1724, 2200))
    return


@app.cell
def _(make_hf_parquet_dataset, valid_images):
    ds = make_hf_parquet_dataset(valid_images, "data/ukrainian-handwritten-text.parquet", apply_crop=True, crop_box=(00, 520, 1724, 2200))
    ds
    return (ds,)


@app.cell
def _(ds):
    ds[0]
    return


@app.cell
def _():
    from datasets import load_dataset

    load_dataset("parquet", data_files="data/ukrainian-handwritten-text.parquet")['train'][0]
    return


@app.cell
def _(ds):
    ds.push_to_hub("JustQuiteMadMax/ukrainian-handwritten-text-full-pages", num_proc=8)
    return


if __name__ == "__main__":
    app.run()
