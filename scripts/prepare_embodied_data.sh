#!/usr/bin/env bash
# Prepare the natural-image (embodied pointing) data for IntentLoc-Embodied, step by step.
#
#   bash scripts/prepare_embodied_data.sh                 # download benchmark + training data, verify
#   bash scripts/prepare_embodied_data.sh --benchmark-only
#   bash scripts/prepare_embodied_data.sh --check          # verify an existing layout only
#
# Resulting layout (EMBODIED_ROOT defaults to ./data/embodied):
#
#   data/embodied/roborefit/test-00000-of-00002.parquet    RoboRefIt 2K test split (benchmark)
#   data/embodied/roborefit/test-00001-of-00002.parquet
#   data/embodied/train/roborefit/train.parquet            35K RoboRefIt training split
#
set -euo pipefail
cd "$(dirname "$0")/.."

EMBODIED_ROOT="${EMBODIED_ROOT:-data/embodied}"
BENCH_DIR="${EMBODIED_ROOT}/roborefit"
TRAIN_DIR="${EMBODIED_ROOT}/train/roborefit"
PY="${PYTHON:-python}"

BENCHMARK_ONLY=0
CHECK_ONLY=0
for arg in "$@"; do
  case "${arg}" in
    --benchmark-only) BENCHMARK_ONLY=1 ;;
    --check) CHECK_ONLY=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 1 ;;
  esac
done

# ---------------------------------------------------------------------------
# Step 1. RoboRefIt 2K test split (benchmark)
# ---------------------------------------------------------------------------
if [[ "${CHECK_ONLY}" == 0 ]]; then
  echo "== Step 1/3: download the RoboRefIt 2K test split -> ${BENCH_DIR}"
  "${PY}" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download(
    "IffYuan/Roborefit",
    repo_type="dataset",
    local_dir="${BENCH_DIR}",
    allow_patterns=["data/test-*.parquet"],
)
EOF
fi

# ---------------------------------------------------------------------------
# Step 2. RoboRefIt training split (35K), from the Embodied-R1 data release
# ---------------------------------------------------------------------------
if [[ "${CHECK_ONLY}" == 0 && "${BENCHMARK_ONLY}" == 0 ]]; then
  echo "== Step 2/3: download the 35K RoboRefIt training split -> ${TRAIN_DIR}"
  "${PY}" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download(
    "IffYuan/Embodied-R1-Dataset",
    repo_type="dataset",
    local_dir="${TRAIN_DIR}",
    allow_patterns=["roborefit_rft_point_rec_train_35000_test_1000_0502/train.parquet"],
)
EOF
fi

# ---------------------------------------------------------------------------
# Step 3. Verify
# ---------------------------------------------------------------------------
echo "== Step 3/3: verify"
"${PY}" - "${BENCH_DIR}" "${TRAIN_DIR}" <<'EOF'
import os
import sys

import pyarrow.parquet as pq

bench_dir, train_dir = sys.argv[1], sys.argv[2]
ok = True

def check(path, expected_rows, label):
    global ok
    if not os.path.exists(path):
        print(f"  [MISSING] {label}: {path}")
        ok = False
        return
    rows = pq.ParquetFile(path).metadata.num_rows
    good = rows == expected_rows
    ok &= good
    print(f"  [{'ok' if good else 'WRONG ROWS'}] {label}: {rows} rows ({path})")

print("RoboRefIt 2K test split (benchmark)")
check(os.path.join(bench_dir, "data", "test-00000-of-00002.parquet"), 1000, "shard 0")
check(os.path.join(bench_dir, "data", "test-00001-of-00002.parquet"), 1000, "shard 1")
check(os.path.join(train_dir, "roborefit_rft_point_rec_train_35000_test_1000_0502", "train.parquet"),
      35000, "RoboRefIt training split (35K)")

if not ok:
    print("\nLayout is incomplete, see the entries above.")
    sys.exit(1)

print(f"""
Layout is ready. Export the training-data location:

  export EMBODIED_DATA={os.path.abspath(train_dir)}/..

Then:

  # 1) warm start the head (VLM frozen)
  bash scripts/train_embodied_stage1.sh
  # 2) joint SFT (Gaussian target: this is the released IntentLoc-Embodied-3B recipe)
  STAGE1_CKPT=checkpoints/intentloc_embodied_3b_stage1/checkpoint-2188 \\
    bash scripts/train_embodied_stage2.sh

Evaluate on RoboRefIt:

  bash scripts/eval_roborefit.sh <checkpoint> {os.path.abspath(bench_dir)}
""")
EOF
