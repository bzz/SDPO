#!/usr/bin/env bash
# Reproduce the SDPO LiveCodeBench v6 dataset split from the paper and push to HuggingFace.
#
# Paper split details:
#   - Source:         livecodebench/code_generation_lite (revision refs/pr/6)
#   - Problem window: 2025-02-01 <= contest_date < 2025-05-01
#   - Test case split: 50% train / 100% test, np.random.seed(0)
#
# Requires:
#   - HF_TOKEN env var (for downloading private test cases and uploading)
#   - Run from the root of the SDPO repository
#
# Output:
#   datasets/lcb_v6.json          Raw JSON with all benchmark problems
#   datasets/lcb_v6/train.json    50% test cases per problem (for RL training)
#   datasets/lcb_v6/test.json     100% test cases per problem (for evaluation)
#   datasets/lcb_v6/train.parquet RL-training-ready Parquet
#   datasets/lcb_v6/test.parquet  Evaluation-ready Parquet
#
# HuggingFace dataset: https://huggingface.co/datasets/bzz2/live_code_bench_v6_lite_sdpo

set -euo pipefail

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

echo "=== Step 1: Load LCB v6 from HuggingFace (Feb–May 2025 window) ==="
python data/load_dataset.py \
    --dataset_name livecodebench/code_generation_lite-v6 \
    --output_path datasets/lcb_v6.json

echo "=== Step 2: Split test cases (seed=0, 50% train / 100% test) ==="
mkdir -p datasets/lcb_v6
python data/split_tests.py \
    --json_path datasets/lcb_v6.json \
    --output_dir datasets/lcb_v6

echo "=== Step 3: Preprocess to Parquet (RL-training-ready format) ==="
python data/preprocess.py --data_source datasets/lcb_v6

echo "=== Step 4: Push both configs to HuggingFace (private) ==="
python scripts/push_lcb_v6_to_hf.py

echo "=== Done ==="
