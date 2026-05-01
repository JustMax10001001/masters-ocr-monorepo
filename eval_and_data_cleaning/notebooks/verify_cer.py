import marimo

__generated_with = "0.23.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import evaluate



    return evaluate, pd


@app.cell
def _(pd):
    df = pd.read_csv("eval_table_deepseek_ocr_lora.csv")
    df = df.fillna("")
    # df = pd.read_csv("eval_table.csv")
    # df = pd.read_csv("eval_table_many_epochs.csv").rename(columns={
    #     "Prediction": "prediction",
    #     "Label": "ground_truth",
    # })
    df
    return (df,)


@app.cell
def _(cer):
    help(cer.add_batch)
    return


@app.cell
def _(cer, df):
    # for i, (pred, gt) in df.iterrows():
    _df = df.copy()
    _df = _df[df['cer'] < 0.98]
    cer.add_batch(predictions=_df['prediction'], references=_df['ground_truth'])

    cer.compute()
    return


@app.cell
def _(df, evaluate):

    # for i, (pred, gt) in df.iterrows():
        # cer.add(predictions=pred, references=gt)

    # cer.compute()
    cer = evaluate.load("cer")
    wer = evaluate.load("wer")

    def _compute_cer(row) -> float:
        cer.add(predictions=row['prediction'], references=row['ground_truth'])
        return cer.compute()

    def _compute_wer(row) -> float:
        wer.add(predictions=row['prediction'], references=row['ground_truth'])
        return wer.compute()
    df['cer'] = df.apply(_compute_cer, axis=1)
    df['cer_cap'] = df['cer'].clip(0, 1)
    df['wer'] = df.apply(_compute_wer, axis=1)
    df
    return (cer,)


@app.cell
def _(cer):
    cer.add(predictions="hello", references="helo")
    cer.compute()
    return


@app.cell
def _(cer):
    cer.add(predictions="hello", references="helllo")
    cer.compute()
    return


@app.cell
def _(cer):
    # cer.add_batch(predictions=["hello", "hello"], references=["helo", "hello"])
    cer.compute(predictions=["hello me", "hello me"], references=["helllo me", "hello me"], concatenate_texts=False)
    return


if __name__ == "__main__":
    app.run()
