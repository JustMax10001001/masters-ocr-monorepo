import marimo

__generated_with = "0.23.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    from typing import Any
    import datasets
    from PIL import Image
    import re
    Image.MAX_IMAGE_PIXELS = None
    return Any, datasets, mo, re


@app.cell
def _(datasets):
    ds = datasets.load_dataset("UkrainianCatholicUniversity/rukopys")
    return (ds,)


@app.cell
def _(ds):
    train_ds = ds['train']

    train_ds[0]
    return (train_ds,)


@app.cell
def _(Any):
    def ends_with_punct(s: str) -> bool:
        if len(s) == 0:
            return False

        return s[-1] in ".,!?;:"

    def ends_with_dash(s: str) -> bool:
        if len(s) == 0:
            return False

        return s[-1] == "-"

    def map_to_common_form_single(b: dict[str, Any]) -> list[dict]:
        # print(b)
        # image = b['image']
        # image.thumbnail((1280, 1280))
        # b['image'] = image

        regions = b['regions']
        regions.sort(key=lambda k: k['bbox'][1])

        text = ""

        for ss in (r['text'] for r in regions):
            if ends_with_dash(text):
                if len(text) >= 2 and text[-2] in " ,":
                    text += " " + ss

                text = text[:-1].strip() + ss.strip()  
                #elif ends_with_punct(text):
            else:
                text += " " + ss

        b['text'] = text

        return b

    return (map_to_common_form_single,)


@app.cell
def _(train_ds):
    _r = train_ds[0]['regions']
    _r.sort(key=lambda k: k['bbox'][1])
    _r
    return


@app.cell
def _(map_to_common_form_single, train_ds):
    # fixed_train_ds = train_ds.map(map_to_common_form, num_proc=8, batch_size=32, batched=True)
    fixed_train_ds = train_ds.remove_columns(["image_width", "image_height"])
    fixed_train_ds = fixed_train_ds.map(map_to_common_form_single, num_proc=16, batched=False)
    return (fixed_train_ds,)


@app.cell
def _(fixed_train_ds):
    fixed_train_ds[0]['image'].width
    return


@app.cell
def _(fixed_train_ds):
    fixed_train_ds[0]['text']
    return


@app.cell
def _(fixed_train_ds):
    fixed_train_ds.save_to_disk("./data/fixed-rukopys")
    return


@app.cell
def _(datasets):
    fixed_train_ds_2 = datasets.load_from_disk("./data/fixed-rukopys")
    fixed_train_ds_2
    return (fixed_train_ds_2,)


@app.cell
def _(fixed_train_ds_2, re):
    def _resize(d):
        for i in d['image']:
            i.thumbnail((1280, 1280))

        for i, t in enumerate(d['text']):
            d['text'][i] = re.sub("( )+", " ", t)
        return d

    fixed_train_ds_3 = fixed_train_ds_2.map(_resize, batched=True, num_proc=16, batch_size=100, remove_columns=["regions"])
    # _ds[0]['image'].width
    # _ds.push_to_hub("JustQuiteMadMax/rukopys-normalized")
    return (fixed_train_ds_3,)


@app.cell
def _(fixed_train_ds_3):
    fixed_train_ds_3.features
    return


@app.cell
def _(fixed_train_ds_3):
    fixed_train_ds_3.push_to_hub("JustQuiteMadMax/rukopys-normalized", num_proc=4)
    return


@app.cell
def _(fixed_train_ds, mo):
    slider = mo.ui.slider(0, len(fixed_train_ds) - 1)
    slider
    return (slider,)


@app.cell
def _(fixed_train_ds_3, mo, slider):
    mo.vstack(
        [
            fixed_train_ds_3[slider.value]['text'],
            mo.image(fixed_train_ds_3[slider.value]['image'])
        ]
    )
    return


@app.cell
def _(datasets):

    _ds = datasets.load_dataset("JustQuiteMadMax/rukopys-normalized")
    # _ds.push_to_hub("JustQuiteMadMax/rukopys-normalized")
    _ds
    return


if __name__ == "__main__":
    app.run()
