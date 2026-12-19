#!/usr/bin/env sh
# gen4 counterpart of run_map_degradation.sh: run the pretrained gen4 hybrid
# detector (gen4_mAP29.ckpt) on clean + every (corruption, severity), against
# the merged gen4 preprocessed test set (gen4/preprocessed/merged/test/).
# Results land in gen4/outputs/merged/results/neftci_map_degradation.csv,
# kept separate from gen1's file of the same name via a distinct output_dir.
set -eu

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
UV_BIN="${UV_BIN:-uv}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"

RUN_ANALYSIS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --test|--test-dir|--gen4|--data) GEN4_DATASET_DIR="$2"; shift 2 ;;
    --output|--output-dir|--out)     OUTPUT_DIR="$2"; shift 2 ;;
    --ckpt|--checkpoint)             CHECKPOINT="$2"; shift 2 ;;
    --gpu)                           GPU_ID="$2"; shift 2 ;;
    --smoke)                         SMOKE=1; shift ;;
    -h|--help)
      echo "Usage: sh run_map_degradation_gen4.sh [--test <dir>] [--output <dir>] [--smoke]"
      exit 0 ;;
    *) echo "[run_map_degradation_gen4] ignoring unknown arg: $1" >&2; shift ;;
  esac
done

DATA_DIR="${GEN4_DATASET_DIR:-${ROOT_DIR}/../gen4/preprocessed/merged}"
CHECKPOINT="${CHECKPOINT:-${ROOT_DIR}/gen4_mAP29.ckpt}"
EXPERIMENT_CFG="${EXPERIMENT_CFG:-no_lstm}"
GPU_ID="${GPU_ID:-0}"
BATCH_SIZE_EVAL="${BATCH_SIZE_EVAL:-16}"
EVAL_WORKERS="${EVAL_WORKERS:-0}"   # 0 = no DataLoader workers; avoids Windows torch "Couldn't open shared event" worker crash
USE_TEST_SET="${USE_TEST_SET:-true}"
CHECKPOINT_STRICT="${CHECKPOINT_STRICT:-false}"
CORRUPTIONS="${CORRUPTIONS:-hot_pixel event_flood temporal_jitter event_rate_shift polarity_flip spatial_dropout}"
SEVERITIES="${SEVERITIES:-1 2 3 4 5}"
RESULTS_OUT="${OUTPUT_DIR:-${ROOT_DIR}/../gen4/outputs/merged/results}"

CHECKPOINT_HYDRA="$(printf '%s' "$CHECKPOINT" | sed 's/=/\\=/g')"

run_one() {
  corruption="$1"; severity="$2"
  set -- \
    "dataset=gen4" \
    "+experiment/gen4=${EXPERIMENT_CFG}.yaml" \
    "dataset.path=${DATA_DIR}" \
    "checkpoint=${CHECKPOINT_HYDRA}" \
    "checkpoint_load_strict=${CHECKPOINT_STRICT}" \
    "use_test_set=${USE_TEST_SET}" \
    "hardware.gpus=${GPU_ID}" \
    "batch_size.eval=${BATCH_SIZE_EVAL}" \
    "hardware.num_workers.eval=${EVAL_WORKERS}" \
    "+corruption=${corruption}" \
    "+severity=${severity}"
  set -- "$@" "+output_dir=${RESULTS_OUT}"
  if [ "${SMOKE:-0}" = "1" ]; then
    if [ "${USE_TEST_SET}" = "true" ]; then
      set -- "$@" "+limit_test_batches=4"
    else
      set -- "$@" "+limit_val_batches=4"
    fi
  fi
  echo ">>> ${corruption} sev${severity}"
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "$UV_BIN run python validation_corrupt.py $*"; return 0
  fi
  ( cd "$ROOT_DIR" && "$UV_BIN" run python validation_corrupt.py "$@" )
}

run_one clean 0 || true
for c in $CORRUPTIONS; do
  for s in $SEVERITIES; do
    run_one "$c" "$s" || echo "!!! ${c} sev${s} failed, continuing"
  done
done

echo "Done -> ${RESULTS_OUT}/neftci_map_degradation.csv"
