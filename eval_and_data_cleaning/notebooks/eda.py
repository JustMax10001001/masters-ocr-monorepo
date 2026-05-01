import marimo

__generated_with = "0.23.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    import datasets
    import pandas as pd

    import seaborn as sns
    import matplotlib.pyplot as plt

    # Apply the paper context and a clean style
    sns.set_context("paper", font_scale=1.2)
    sns.set_theme(style="whitegrid", palette="muted")
    sns.set_style("whitegrid", {'axes.grid': True, 'grid.linestyle': '--'})
    plt.rcParams.update({"text.usetex": True, "font.family": "serif"})

    # You still need these for LaTeX font integration
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "figure.figsize": [5.0, 3.5],
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.labelpad": 18,
    })
    return datasets, mo, pd, plt, sns


@app.cell
def _(datasets):
    printed_ds = datasets.load_dataset("JustQuiteMadMax/Wikisource-OCR-uk-clean-expanded")
    printed_ds = datasets.concatenate_datasets(dsets=printed_ds.values())
    return (printed_ds,)


@app.cell
def _(pd, printed_ds):
    _data = {'title': printed_ds['Title_Cleaned'], 'text': printed_ds['Text_Cleaned']}
    printed_df = pd.DataFrame(_data)
    printed_df['title'] = printed_df['title'].str.replace("/\d+$", "", regex=True)
    printed_df['title'] = printed_df['title'].astype(str)
    printed_df
    return (printed_df,)


@app.cell
def _(printed_df):
    len(printed_df)
    return


@app.cell
def _(printed_df):
    _df = printed_df.groupby('title').agg(page_count=("text", "count"))
    print("Total pages:", _df['page_count'].sum())
    _df
    return


@app.cell
def _(printed_df):
    printed_df['word_count'] = printed_df['text'].str.split('\\s', regex=True).str.len()
    printed_df['word_count'].sum()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Letters
    """)
    return


@app.cell
def _(datasets):
    letters_ds = datasets.load_dataset("lapa-llm/lysty-manual-annotation-subset")
    letters_ds
    return (letters_ds,)


@app.cell
def _(letters_ds):
    letters_ds['validation'][1]
    return


@app.cell
def _(letters_ds, pd):
    letters_df = pd.concat([
        pd.DataFrame({'title': _ds['image_folder'], 'text': _ds['text'], 'split': split}) for split, _ds in letters_ds.items()
    ], ignore_index=True)
    # letters_df['title'].str.slice(start=2, stop=-2).unique()
    train_letters = set(letters_df[letters_df['split'] == 'train']['title'])
    val_letters = set(letters_df[letters_df['split'] == 'validation']['title'])
    common_letters = train_letters & val_letters
    print(common_letters)

    letters_df[letters_df['split'] == 'validation']
    return (letters_df,)


@app.cell
def _(letters_df):
    letters_df['author'] = letters_df['title'].str.replace("(\()?\\d+(\))?", "", regex=True)
    len(letters_df['author'].unique())
    return


@app.cell
def _(letters_df, pd):
    _letters_split_df = letters_df[letters_df['split'] != 'validation']
    pd.Series(_letters_split_df['text'].unique()).str.split('\\s', regex=True).str.len().sum()
    # letters_df['word_count'] = letters_df['text'].str.split('\\s', regex=True).str.len()
    # letters_df['word_count'].sum()
    return


@app.cell
def _():
    # letters_df = letters_df.unique()
    return


@app.cell
def _():
    return


@app.cell
def _(pd):
    from datasets import load_dataset, Image

    def dataset_as_df(name: str, split: str, text_column:str="text") -> pd.DataFrame:
        ds = load_dataset(name, split=split)
        if text_column != "text":
            ds = ds.rename_column(text_column, "text")

        ds_df = ds.select_columns(["text"]).to_pandas()
        ds_df['chars'] = ds_df['text'].str.len()
        ds_df['words'] = ds_df['text'].str.split('\\s', regex=True).str.len()

        return ds_df

    eval_lysty_df = dataset_as_df("lapa-llm/lysty-manual-annotation-subset", split="validation")
    train_lysty_df = dataset_as_df("lapa-llm/lysty-manual-annotation-subset", split="train")

    eval_ws_df = dataset_as_df("JustQuiteMadMax/Wikisource-OCR-uk-clean-expanded", split="validation", text_column="Text_Cleaned")
    train_ws_df = dataset_as_df("JustQuiteMadMax/Wikisource-OCR-uk-clean-expanded", split="train", text_column="Text_Cleaned")

    train_uhwt_df = dataset_as_df("JustQuiteMadMax/ukrainian-handwritten-text-full-pages", split="train")
    train_rukopys_df = dataset_as_df("JustQuiteMadMax/rukopys-normalized", split="train")

    train_ws_df


    # import pandas as pd
    return (
        Image,
        eval_lysty_df,
        eval_ws_df,
        load_dataset,
        train_lysty_df,
        train_rukopys_df,
        train_uhwt_df,
        train_ws_df,
    )


@app.cell
def _(
    eval_lysty_df,
    eval_ws_df,
    pd,
    train_lysty_df,
    train_rukopys_df,
    train_uhwt_df,
    train_ws_df,
):
    ds_map = [
        {
            "name": "Ukrainian Handwritten Text",
            "eval": False,
            "print": False,
            "df": train_uhwt_df,
        },
        {
            "name": "RUKOPYS",
            "eval": False,
            "print": False,
            "df": train_rukopys_df,
        },
        {
            "name": "GRAC mail",
            "eval": False,
            "print": False,
            "df": train_lysty_df,
        },
        {
            "name": "GRAC mail",
            "eval": True,
            "print": False,
            "df": eval_lysty_df,
        },
        {
            "name": "Wikisource",
            "eval": False,
            "print": True,
            "df": train_ws_df,
        },
        {
            "name": "Wikisource",
            "eval": True,
            "print": True,
            "df": eval_ws_df,
        },
    ]

    all_dfs = []
    for _m in ds_map:
        _df = _m.pop('df').copy()
        for k, v in _m.items():
            _df[k] = v

        all_dfs.append(_df)

    merged_df = pd.concat(all_dfs)
    merged_df = merged_df[merged_df['chars'] <= 4096]
    merged_df
    return (merged_df,)


@app.cell
def _(merged_df):
    print(merged_df.dtypes.to_markdown())
    return


@app.cell
def _(Image, model, pd):
    # _ds = load_dataset("lapa-llm/lysty-manual-annotation-subset", split="train")
    # _ds = load_dataset("JustQuiteMadMax/Wikisource-OCR-uk-clean-expanded", split="validation")
    # _ds = load_dataset("JustQuiteMadMax/ukrainian-handwritten-text-full-pages", split="train")
    # _ds = load_dataset("JustQuiteMadMax/rukopys-normalized", split="train")

    w, h = [], []

    def parse_imgsz(d):
        image: Image = d['image']
        w.append(image.width)
        h.append(image.height)

    def _pred(r: pd.Series) -> pd.Series:
        # probs, labels = model.predict(r['text'], k=2, threshold=0.1)
        probs, labels = model.predict(r['Text_Cleaned'].replace("\n", ""), k=2, threshold=0.1)

        r["lang_0"] = None
        r["lang_0_prob"] = 0
        r["lang_1"] = None
        r["lang_1_prob"] = 0

        for i, (p, l) in enumerate(zip(probs, labels)):
            r[f"lang_{i}"] = l[9:]
            r[f"lang_{i}_prob"] = p

        return r

    # _ds = _ds.map(_pred)
    # pd.DataFrame(data={'width': w, 'height': h})
    _df = _ds.remove_columns(["image"]).to_pandas()
    _df
    # pd.Series(_df['Text_Cleaned'].unique()).str.split('\\s', regex=True).str.len().sum()
    return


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



    texts = [
        "Hello, how are you?",
        "Привіт, як справи? Wie geht es dir?",
        "Bonjour tout le monde",
        "Das ist ein Test"
    ]

    # Завантаження моделі
    model = fasttext.load_model("lid.176.bin")

    for text in texts[:]:
        probs, labels = model.predict(text, k=2, threshold=0.1)

        lang = [l.replace("__label__", "") for l in labels]
        score = list(probs)

        print(f"Text: {text}")
        print(f"Predicted languages: {lang}")
        print(f"Confidence: {score}")
        print("-" * 40)
    return model, texts


@app.cell
def _(model, pd):
    def _pred(r: pd.Series) -> pd.Series:
        probs, labels = model.predict(r['text'], k=2, threshold=0.1)

        for i, (p, l) in enumerate(zip(probs, labels)):
            r[f"lang_{i}"] = l[9:]
            r[f"lang_{i}_prob"] = p

        return r

    # texts_df = pd.DataFrame({"text": texts})
    # texts_df = texts_df.apply(_pred, axis=1)
    # texts_df
    # pd.DataFrame()
    return


@app.cell
def _(model, pd, texts):
    _l = list(zip(*model.predict(texts, k=2, threshold=0.1)))
    _l = [list(zip((sl[9:] for sl in l), s)) for l, s in _l]
    pd.DataFrame(_l)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # WikiSource language composition
    """)
    return


@app.cell
def _(load_dataset):
    _ds = load_dataset("JustQuiteMadMax/Wikisource-OCR-uk-clean-expanded", split="train")

    ws_ocr_lang_df = _ds.select_columns(['lang_0', 'lang_1']).to_pandas()
    return (ws_ocr_lang_df,)


@app.cell
def _(plt, sns, ws_ocr_lang_df):
    _ax = sns.countplot(
        data=ws_ocr_lang_df, 
        x='lang_1', 
        order=ws_ocr_lang_df['lang_1'].value_counts().index,
        stat='percent',
    )

    plt.xlabel("Language Code")
    plt.ylabel("Frequency")
    # plt.yscale('log')
    plt.xticks(rotation=45)

    plt.show()
    return


@app.cell
def _(pd, plt, sns):
    def language_bar_plot(
        df,
        column,
        filename,
        threshold=1,
        log_scale=False,
        x_label="lang",
        annotate_y: bool = False,
    ):
        na_label = "n/a"
        df = df.copy()
        df[column] = df[column].str.upper()
        df = df.fillna(na_label)
        counts_norm = df[column].value_counts(normalize=True)
        counts_raw = df[column].value_counts()

        big_langs = counts_norm[counts_norm >= threshold].index

        others_label = f"$\\sum$ Others $(<{threshold}\%)$"

        total_count = len(df)
        raw_counts = df[column].value_counts(dropna=False)
        ratios = raw_counts / total_count * 100

        display_ratios = ratios.drop(labels=[na_label], errors="ignore")

        big_langs = display_ratios[display_ratios >= threshold].index
        others_ratio = display_ratios[display_ratios < threshold].sum()

        # 3. Build the plotting dataframe
        plot_map = {l: display_ratios[l] for l in big_langs}
        if others_ratio > 0:
            plot_map[others_label] = others_ratio

        plot_df = pd.DataFrame({"Language": plot_map.keys(), "Ratio": plot_map.values()}).sort_values(
            by="Ratio", ascending=False
        )

        print(plot_df)

        fig, ax = plt.subplots()
        sns.set_style("whitegrid")

        sns.barplot(data=plot_df, x="Language", y="Ratio", edgecolor="0.3", linewidth=0.5, ax=ax)

        ax.set_xlabel(x_label)
        ax.set_ylabel("Prevalence (\%)")
        ax.set_ylim(0, plot_df["Ratio"].max() * 1.2)

        if log_scale:
            ax.set_yscale("log")
            ax.set_ylabel("Frequency (log scale)")

        if annotate_y:
            for p in ax.patches:
                width = p.get_width()
                height = p.get_height()
                x, y = p.get_xy() 
                ax.annotate(f'{height:.2f}\%', 
                            (x + width/2, height), 
                            ha='center', va='center', 
                            xytext=(0, 12),
                            textcoords='offset points',
                            fontsize=10)

        sns.despine()
        plt.tight_layout()

        plt.savefig(f"{filename}", format="pdf", bbox_inches="tight")
        print(f"Saved: {filename}")
        # plt.close()
    return (language_bar_plot,)


@app.cell
def _(language_bar_plot, plt, ws_ocr_lang_df):
    language_bar_plot(ws_ocr_lang_df, 'lang_0', 'figures/wikisource_1st_lang_share.pdf', x_label="Language")
    plt.show()
    return


@app.cell
def _(language_bar_plot, plt, ws_ocr_lang_df):
    language_bar_plot(ws_ocr_lang_df, 'lang_1', 'figures/wikisource_2nd_lang_share.pdf', x_label="Language", annotate_y=False)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Character lengths
    """)
    return


@app.cell
def _(merged_df, plt, sns):


    def plot_char_length_comparison(df, filename="figures/char_density_comparison"):
        # Create subplots: [Handwritten | Printed]
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7, 3.5))
    
        # Mapping for titles
        split_types = {False: "Handwritten", True: "Printed"}
        colors = {False: "#4C72B0", True: "#C44E52"} # Blue for Train, Red for Eval

        for is_print, ax in zip([False, True], axes):
            # Filter for the specific OCR type
            subset = df[df['print'] == is_print]
        
            # Pre-calculate counts for the legend
            n_train = len(subset[subset['eval'] == False])
            n_eval = len(subset[subset['eval'] == True])
        
            # 2. Histogram with Density Normalization
            # common_norm=False ensures both areas sum to 1 independently
            sns.histplot(
                data=subset, 
                x='chars', 
                hue='eval',
                stat="density", 
                common_norm=False, 
                element="step", 
                palette=colors,
                ax=ax,
                alpha=0.3,
                linewidth=1.5
            )

            # 3. Formal Labels and Legend
            ax.set_title(rf"\textbf{{{split_types[is_print]} OCR}}")
            ax.set_xlabel("Character Length")
        
            # Customize legend with sample sizes
            handles = ax.get_legend().legend_handles
            ax.legend(
                handles, 
                [f"Train ($N={n_train:,}$)", f"Eval ($N={n_eval:,}$)" ],
                frameon=True
            )

        axes[0].set_ylabel("Density")
        sns.despine()
        plt.tight_layout()
    
        plt.savefig(f"{filename}.pdf", format="pdf", bbox_inches='tight')
        plt.show()

    # Execution
    plot_char_length_comparison(merged_df)
    return


@app.cell
def _(merged_df, plt, sns):
    import numpy as np
    import matplotlib.ticker as ticker

    def plot_hw_composition(df, filename="figures/handwritten_data_composition", threshold=0, max_chars=4096):
        # 2. Filter for Handwritten only
        train_hw = df[(df['eval'] == False) & (df['print'] == False)].copy()
        train_hw.loc[train_hw['name'] == 'Ukrainian Handwritten Text', 'name'] = 'UHT$^\\ast$'
        # Sort by size so the plot looks organized
        order = train_hw['name'].value_counts().index
        counts = train_hw['name'].value_counts()

        fig, ax = plt.subplots()
        sns.violinplot(
            data=train_hw[train_hw['chars'] <= max_chars], 
            x="chars", 
            y="name", 
            order=order,
            # palette="viridis", 
        
            # inner="quartile", # Shows median and quartiles inside the violin
            inner=None,
            linewidth=1,
            density_norm="area",
            ax=ax
        )

        for i, name in enumerate(counts.index):
            ax.text(ax.get_xlim()[1], i, f" $N={counts[name]:,}$", 
                    va='center', fontsize=9, color='#444444')

        # ax.set_xscale("log")
        # Make log-ticks look like normal numbers for the reader
        # ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        # ax.set_xticks([10, 100, 500, 1000, 3000])
    
        ax.set_ylabel("Dataset")
        ax.set_xlabel("Character Length")
        # plt.yticks(rotation=45) # Rotate names if they are long
    
        sns.despine()
        plt.tight_layout()
        plt.savefig(f"{filename}.pdf", format="pdf")
        plt.show()
    
    # Run the method
    plot_hw_composition(merged_df)
    return


@app.cell
def _(merged_df):
    merged_df[merged_df['print'] & ~merged_df['eval']]
    return


@app.cell
def _(merged_df):
    merged_df[~merged_df['print'] & ~merged_df['eval']]

    return


@app.cell
def _(merged_df):
    merged_df[~merged_df['eval']]

    return


if __name__ == "__main__":
    app.run()
