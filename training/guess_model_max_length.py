from transformers import AutoTokenizer
from datasets import load_dataset
import numpy as np

from deepseek_ocr2.modeling_deepseekocr2 import (
    text_encode,
)

# tokenizer = AutoTokenizer.from_pretrained(
#     "./deepseek_ocr2",
#     trust_remote_code=True,
# )

dataset = load_dataset("JustQuiteMadMax/Wikisource-OCR-uk-clean-expanded", split="validation")
text_column = "Text_Cleaned"

# dataset = load_dataset("lapa-llm/lysty-manual-annotation-subset", split="validation")
# text_column = "text"

def count_tokens(row):
    row["tokens"] = []
    for i in range(len(row[text_column])):
        # row["tokens"].append(len(text_encode(tokenizer, row[text_column][i])))
        row["tokens"].append(len(row[text_column][i]))
    return row

dataset = dataset.map(count_tokens, batched=True, num_proc=16, batch_size=100)

lengths = dataset["tokens"]

print("Tokens per percentile:\nPercentile | Tokens")
for p in [50, 75, 90, 95, 98, 99, 100]:
    print(f"{p:3d} | {int(np.percentile(lengths, p)):-6d}")

# print(dataset.sort("tokens", reverse=True)[:5])