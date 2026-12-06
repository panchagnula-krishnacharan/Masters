"""Load the MMDocIR train shards through the Hugging Face `datasets` library.

The repo has no dataset config, so the equivalent of
`load_dataset("MMDocIR/MMDocIR_Train_Dataset")` is `load_dataset("parquet",
data_files=...)` pointed at the repo's own files. Streaming keeps memory flat.
"""
from __future__ import annotations

REPO = "MMDocIR/MMDocIR_Train_Dataset"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"

SHARDS = {
    "TAT-DQA": "parquet/TAT-DQA_filter.parquet",
    "DUDE": "parquet/DUDE_filter.parquet",
    "MP-DocVQA": "parquet/MP-DocVQA_filter.parquet",
}


def load_shard(domain: str, streaming: bool = True, local_dir: str | None = None):
    from datasets import load_dataset

    files = [f"{local_dir}/{SHARDS[domain]}"] if local_dir else [BASE + SHARDS[domain]]
    return load_dataset("parquet", data_files=files, split="train", streaming=streaming)


def load_annotations(domain: str, local_dir: str | None = None):
    from datasets import load_dataset

    name = f"annotations_top1_negative/{domain}_train.jsonl"
    files = [f"{local_dir}/{name}"] if local_dir else [BASE + name]
    return load_dataset("json", data_files=files, split="train")
