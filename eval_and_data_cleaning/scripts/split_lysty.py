from datasets import load_dataset, DatasetDict, Image
import random

ds = load_dataset("parquet", data_files="data/lysty_dataset.parquet", split="train")
ds = ds.cast_column("image", Image())

group_col = "text_file"
val_frac = 0.2
seed = 42

groups = list(set(ds[group_col]))
rng = random.Random(seed)
rng.shuffle(groups)

n_val = max(1, int(len(groups) * val_frac))
val_groups = set(groups[:n_val])

val_ds = ds.filter(lambda x: x[group_col] in val_groups)
train_ds = ds.filter(lambda x: x[group_col] not in val_groups)

print(len(train_ds), len(val_ds))

ds_dict = DatasetDict({
    "train": train_ds,
    "validation": val_ds,
})

# ds_dict.push_to_hub("lapa-llm/lysty")
ds_dict.save_to_disk("data/lysty_hf")