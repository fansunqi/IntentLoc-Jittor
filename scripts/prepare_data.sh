#!/usr/bin/env bash
# Prepare the two training data sources for IntentLoc, step by step.
#
#   bash scripts/prepare_data.sh                 # full download -> extract -> convert -> check
#   bash scripts/prepare_data.sh --skip-download # reuse what is already on disk
#   bash scripts/prepare_data.sh --check         # only verify the layout, download nothing
#
# Resulting layout (DATA_ROOT defaults to ./data):
#
#   data/gui_actor/                     GUI-Actor-Data (bbox JSON + extracted images)
#   data/intentloc_grounding_raw/       IntentLoc-Grounding-Data parquet shards
#   data/intentloc_grounding/           images/ + intentloc_grounding_data.json
#
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:-data}"
GUI_ACTOR_DIR="${DATA_ROOT}/gui_actor"
INTENTLOC_RAW_DIR="${DATA_ROOT}/intentloc_grounding_raw"
INTENTLOC_DIR="${DATA_ROOT}/intentloc_grounding"
PY="${PYTHON:-python}"

SKIP_DOWNLOAD=0
SKIP_EXTRACT=0
CHECK_ONLY=0
LIMIT=""
for arg in "$@"; do
  case "${arg}" in
    --skip-download) SKIP_DOWNLOAD=1 ;;
    --skip-extract) SKIP_EXTRACT=1 ;;
    --check) CHECK_ONLY=1 ;;
    --limit=*) LIMIT="${arg#--limit=}" ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 1 ;;
  esac
done

mkdir -p "${DATA_ROOT}"

# ---------------------------------------------------------------------------
# Step 1. GUI-Actor-Data (public, ~1.25M samples; large image archives)
# ---------------------------------------------------------------------------
if [[ "${CHECK_ONLY}" == 0 && "${SKIP_DOWNLOAD}" == 0 ]]; then
  echo "== Step 1/5: download GUI-Actor-Data -> ${GUI_ACTOR_DIR}"
  "${PY}" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("cckevinn/GUI-Actor-Data", repo_type="dataset", local_dir="${GUI_ACTOR_DIR}")
EOF
fi

# ---------------------------------------------------------------------------
# Step 2. Extract the image archives
# ---------------------------------------------------------------------------
extract_zip() {  # extract_zip <zip> <marker-dir>
  local zip="$1" marker="$2"
  if [[ -d "${marker}" ]] && [[ -n "$(ls -A "${marker}" 2>/dev/null)" ]]; then
    echo "   skip (already extracted): ${marker}"
    return
  fi
  echo "   unzip ${zip}"
  unzip -q -o "${zip}" -d "${GUI_ACTOR_DIR}"
}

if [[ "${CHECK_ONLY}" == 0 && "${SKIP_EXTRACT}" == 0 ]]; then
  echo "== Step 2/5: extract image archives"
  # UGround ships as one zip split over six files; AMEX as three parts.
  if [[ ! -f "${GUI_ACTOR_DIR}/Uground_images.zip" ]] && ls "${GUI_ACTOR_DIR}"/Uground_images_split.* >/dev/null 2>&1; then
    echo "   merge Uground_images_split.* -> Uground_images.zip"
    cat "${GUI_ACTOR_DIR}"/Uground_images_split.z* "${GUI_ACTOR_DIR}"/Uground_images_split.zip > "${GUI_ACTOR_DIR}/Uground_images.zip"
  fi
  if [[ ! -f "${GUI_ACTOR_DIR}/amex_images.zip" ]] && ls "${GUI_ACTOR_DIR}"/amex_images_part_* >/dev/null 2>&1; then
    echo "   merge amex_images_part_* -> amex_images.zip"
    cat "${GUI_ACTOR_DIR}"/amex_images_part_* > "${GUI_ACTOR_DIR}/amex_images.zip"
  fi
  extract_zip "${GUI_ACTOR_DIR}/Uground_images.zip"      "${GUI_ACTOR_DIR}/Uground_images/Uground/images"
  extract_zip "${GUI_ACTOR_DIR}/amex_images.zip"         "${GUI_ACTOR_DIR}/amex_images/screenshots"
  extract_zip "${GUI_ACTOR_DIR}/GUIEnv_images.zip"       "${GUI_ACTOR_DIR}/guienvs/images"
  extract_zip "${GUI_ACTOR_DIR}/GUIAct_images.zip"       "${GUI_ACTOR_DIR}/GUIAct/web_imgs"
  extract_zip "${GUI_ACTOR_DIR}/AndroidControl_images.zip" "${GUI_ACTOR_DIR}/AndroidControl/tfrecord/images"
  extract_zip "${GUI_ACTOR_DIR}/Wave-UI_images.zip"      "${GUI_ACTOR_DIR}/Wave-UI/images_fixed"
fi

# ---------------------------------------------------------------------------
# Step 3. IntentLoc-Grounding-Data (parquet, screenshots embedded)
# ---------------------------------------------------------------------------
if [[ "${CHECK_ONLY}" == 0 && "${SKIP_DOWNLOAD}" == 0 ]]; then
  echo "== Step 3/5: download IntentLoc-Grounding-Data -> ${INTENTLOC_RAW_DIR}"
  "${PY}" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download(
    "fansunqi/IntentLoc-Grounding-Data",
    repo_type="dataset",
    local_dir="${INTENTLOC_RAW_DIR}",
    allow_patterns=["*.parquet"],
)
EOF
fi

# ---------------------------------------------------------------------------
# Step 4. Convert the parquet shards into images + GUI-Actor-format JSON
# ---------------------------------------------------------------------------
if [[ "${CHECK_ONLY}" == 0 ]]; then
  echo "== Step 4/5: convert -> ${INTENTLOC_DIR}"
  LIMIT_ARG=""
  [[ -n "${LIMIT}" ]] && LIMIT_ARG="--limit ${LIMIT}"
  "${PY}" scripts/to_gui_actor_format.py \
    --parquet-dir "${INTENTLOC_RAW_DIR}" \
    --output-dir "${INTENTLOC_DIR}" \
    ${LIMIT_ARG}
fi

# ---------------------------------------------------------------------------
# Step 5. Verify the layout
# ---------------------------------------------------------------------------
echo "== Step 5/5: verify"
"${PY}" - "${GUI_ACTOR_DIR}" "${INTENTLOC_DIR}" <<'EOF'
import json
import os
import sys

gui_actor, intentloc = sys.argv[1], sys.argv[2]
ok = True

def need(path, what):
    global ok
    exists = os.path.exists(path)
    print(f"  [{'ok' if exists else 'MISSING'}] {what}: {path}")
    ok &= exists

def count(path):
    return len(os.listdir(path)) if os.path.isdir(path) else 0

print("GUI-Actor-Data")
for name in ("uground", "guienv", "guiact", "amex", "androidcontrol", "wave_ui"):
    need(os.path.join(gui_actor, f"{name}_bbox.json"), f"{name} annotations")
for sub, label in (
    (("Uground_images", "Uground", "images"), "Uground images"),
    (("guienvs", "images"), "GUIEnv images"),
    (("GUIAct", "web_imgs"), "GUIAct images"),
    (("amex_images", "screenshots"), "AMEX images"),
    (("AndroidControl", "tfrecord", "images"), "AndroidControl images"),
    (("Wave-UI", "images_fixed"), "Wave-UI images"),
):
    path = os.path.join(gui_actor, *sub)
    need(path, f"{label} ({count(path)} entries)")

print("IntentLoc-Grounding-Data")
json_path = os.path.join(intentloc, "intentloc_grounding_data.json")
need(json_path, "converted annotations")
need(os.path.join(intentloc, "images"), f"images ({count(os.path.join(intentloc, 'images'))} entries)")
if os.path.exists(json_path):
    samples = json.load(open(json_path))
    missing = sum(not os.path.exists(os.path.join(intentloc, "images", s["image"])) for s in samples[:1000])
    print(f"  [{'ok' if missing == 0 else 'MISSING'}] first 1000 samples resolve their images ({missing} missing)")
    print(f"  samples: {len(samples)}")
    ok &= missing == 0

print("\nLayout is ready. Training commands:" if ok else "\nLayout is incomplete, see the MISSING entries above.")
if ok:
    print(f"""  export GUI_ACTOR_DATA={os.path.abspath(gui_actor)}
  export INTENTLOC_EXTRA_DATA={os.path.abspath(intentloc)}
  bash scripts/train_stage1_warmup.sh            # stage 1
  bash scripts/train_stage2_sft.sh               # stage 2, after stage 1""")
sys.exit(0 if ok else 1)
EOF
