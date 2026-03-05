"""Push SDPO LiveCodeBench v6 dataset splits to HuggingFace.

Pushes two configurations to bzz2/live_code_bench_v6_lite_sdpo (private):
  - json:    raw split output (datasets/lcb_v6/train.json + test.json)
  - parquet: RL-training-ready (datasets/lcb_v6/train.parquet + test.parquet)

Usage:
    HF_TOKEN=<token> python scripts/push_lcb_v6_to_hf.py

Loading examples:
    import datasets
    # Raw split (human-readable fields)
    ds = datasets.load_dataset("bzz2/live_code_bench_v6_lite_sdpo", "json", token=HF_TOKEN)
    # RL-training-ready (messages-format prompt)
    ds = datasets.load_dataset("bzz2/live_code_bench_v6_lite_sdpo", "parquet", token=HF_TOKEN)
"""

import os
import datasets
from huggingface_hub import login

REPO_ID = "bzz2/live_code_bench_v6_lite_sdpo"
HF_TOKEN = os.environ["HF_TOKEN"]

login(token=HF_TOKEN)

# --- Config 1: JSON (pre-preprocessing, raw split output) ---
print("Pushing 'json' config (raw split)...")
json_ds = datasets.DatasetDict({
    "train": datasets.load_dataset("json", data_files="datasets/lcb_v6/train.json", split="train"),
    "test":  datasets.load_dataset("json", data_files="datasets/lcb_v6/test.json",  split="train"),
})
print(f"  train: {len(json_ds['train'])} examples")
print(f"  test:  {len(json_ds['test'])} examples")
json_ds.push_to_hub(
    REPO_ID,
    config_name="json",
    private=True,
    token=HF_TOKEN,
)
print("Pushed 'json' config")

# --- Config 2: Parquet (post-preprocessing, RL-training-ready) ---
print("Pushing 'parquet' config (RL-ready)...")
parquet_ds = datasets.load_dataset(
    "parquet",
    data_files={
        "train": "datasets/lcb_v6/train.parquet",
        "test":  "datasets/lcb_v6/test.parquet",
    },
)
print(f"  train: {len(parquet_ds['train'])} examples")
print(f"  test:  {len(parquet_ds['test'])} examples")
parquet_ds.push_to_hub(
    REPO_ID,
    config_name="parquet",
    private=True,
    token=HF_TOKEN,
)
print("Pushed 'parquet' config")

print(f"\nDone! Dataset at https://huggingface.co/datasets/{REPO_ID}")
