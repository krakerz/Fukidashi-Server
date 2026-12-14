#!/usr/bin/env bash
# End-to-end training & ONNX export runner for FukidashiServer region classifier.
# Examples:
#   ./tools/region-classifier/train.sh --smoke
#   ./tools/region-classifier/train.sh --base-url http://192.168.1.3:1234/v1 --model qwen2.5-vl-7b
#   ./tools/region-classifier/train.sh --skip-dump --skip-label --epochs 20 --fp16
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${DIR}/.venv"; DATA="${DIR}/dataset"; OUT="${DIR}/out/region-classifier.onnx"
CACHE="${HOME}/.cache/fukidashi-server"; URL="${VLM_BASE_URL:-http://127.0.0.1:1234/v1}"; MODEL="${VLM_MODEL:-}"; API_KEY="${VLM_API_KEY:-${LM_API_TOKEN:-${OPENAI_API_KEY:-}}}"; API_KEY_FILE=""
CONC=4; LIMIT=5000; BACKBONE="mobilenet_v3_small"; EPOCHS=15; BS=64; LR="3e-4"; MIN_CONF="0.7"; MAX_TOKENS=2048
FP16=0; SMOKE=0; SKIP_DUMP=0; SKIP_LABEL=0; TORCH="cpu"; PYVER="3.12"
RAW_DIR=""; RAW_PAGES=0; SERVER_URL=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --skip-dump) SKIP_DUMP=1; shift ;;
    --skip-label) SKIP_LABEL=1; shift ;;
    --fp16) FP16=1; shift ;;
    --cache-dir) CACHE="$2"; shift 2 ;;
    --dataset-dir) DATA="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --base-url) URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --api-key-file) API_KEY_FILE="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --concurrency) CONC="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --backbone) BACKBONE="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --batch-size) BS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --min-conf) MIN_CONF="$2"; shift 2 ;;
    --torch-backend) TORCH="$2"; shift 2 ;;
    --python) PYVER="$2"; shift 2 ;;
    --raw-dir) RAW_DIR="$2"; shift 2 ;;
    --raw-pages) RAW_PAGES="$2"; shift 2 ;;
    --server) SERVER_URL="$2"; shift 2 ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "error: unknown flag: $1" >&2; exit 2 ;;
  esac
done

if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "==> Creating venv at ${VENV}"
  command -v uv >/dev/null 2>&1 && uv venv --python "${PYVER}" "${VENV}" || python3 -m venv "${VENV}"
fi
PY="${VENV}/bin/python"; NEED=0
"${PY}" -c "import PIL, torch, torchvision, onnx, onnxscript, onnxruntime" >/dev/null 2>&1 || NEED=1
[[ "${FP16}" -eq 1 ]] && ! "${PY}" -c "import onnxconverter_common" >/dev/null 2>&1 && NEED=1
if [[ "${NEED}" -eq 1 ]]; then
  echo "==> Installing dependencies (torch=${TORCH})"
  IDX=(); [[ "${TORCH}" == "cpu" ]] && IDX=(--index-url https://download.pytorch.org/whl/cpu)
  [[ "${TORCH}" == "rocm" ]] && IDX=(--index-url https://download.pytorch.org/whl/rocm6.2)
  EXTRA=(); [[ "${FP16}" -eq 1 ]] && EXTRA=("onnxconverter-common>=1.14.0")
  if command -v uv >/dev/null 2>&1; then
    [[ "${#IDX[@]}" -gt 0 ]] && uv pip install --python "${PY}" "${IDX[@]}" torch torchvision
    uv pip install --python "${PY}" -r "${DIR}/requirements.txt" "${EXTRA[@]}"
  else
    [[ "${#IDX[@]}" -gt 0 ]] && "${PY}" -m pip install "${IDX[@]}" torch torchvision
    "${PY}" -m pip install -r "${DIR}/requirements.txt" "${EXTRA[@]}"
  fi
fi

mkdir -p "$(dirname "${OUT}")"
TFLAGS=(--out "${OUT}" --backbone "${BACKBONE}")
[[ "${FP16}" -eq 1 ]] && TFLAGS+=(--fp16-weights)
if [[ "${SMOKE}" -eq 1 ]]; then
  exec "${PY}" "${DIR}/train_export.py" "${TFLAGS[@]}" --export-untrained-smoke
fi

mkdir -p "${DATA}"
if [[ "${SKIP_DUMP}" -eq 0 ]]; then
  DFLAGS=(--cache-dir "${CACHE}" --out-dir "${DATA}" --limit "${LIMIT}")
  [[ -n "${RAW_DIR}" ]] && DFLAGS+=(--raw-dir "${RAW_DIR}" --raw-pages "${RAW_PAGES}")
  [[ -n "${SERVER_URL}" ]] && DFLAGS+=(--server "${SERVER_URL}")
  "${PY}" "${DIR}/dump_crops.py" "${DFLAGS[@]}"
fi
if [[ "${SKIP_LABEL}" -eq 0 ]]; then
  [[ -z "${MODEL}" ]] && { echo "error: --model (or VLM_MODEL) required unless --skip-label" >&2; exit 2; }
  LFLAGS=(--manifest "${DATA}/manifest.jsonl" --out "${DATA}/labels.jsonl" --base-url "${URL}" --model "${MODEL}" --concurrency "${CONC}" --max-tokens "${MAX_TOKENS}")
  [[ -n "${API_KEY_FILE}" ]] && LFLAGS+=(--api-key-file "${API_KEY_FILE}")
  VLM_API_KEY="${API_KEY}" "${PY}" "${DIR}/label_vlm.py" "${LFLAGS[@]}"
fi
"${PY}" "${DIR}/train_export.py" "${TFLAGS[@]}" --labels "${DATA}/labels.jsonl" --epochs "${EPOCHS}" --batch-size "${BS}" --lr "${LR}" --min-conf "${MIN_CONF}"
echo "==> Ready: fukidashi-server --classifier-model ${OUT}"
