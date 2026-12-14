#!/usr/bin/env bash
# Convert a manga/manhwa directory (.cbz/.zip/images) or cache into 1.5x region crops for the classifier dataset.
# Examples:
#   ./tools/region-classifier/dump_crops.sh --raw-dir ../docker-storage/FukidashiServer/raw-manga
#   ./tools/region-classifier/dump_crops.sh --raw-dir ~/manga --raw-pages 200 --out-dir tools/region-classifier/dataset
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${DIR}/.venv"
PY="${VENV}/bin/python"

if [[ ! -x "${PY}" ]]; then
  echo "error: venv not found at ${VENV}; run ./tools/region-classifier/train.sh --smoke first" >&2
  exit 1
fi

HAS_OUT=0
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --source)
      ARGS+=("--raw-dir" "$2")
      shift 2
      ;;
    --out-dir)
      HAS_OUT=1
      ARGS+=("$1" "$2")
      shift 2
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "${HAS_OUT}" -eq 0 ]]; then
  ARGS+=("--out-dir" "${DIR}/dataset")
fi

exec "${PY}" "${DIR}/dump_crops.py" "${ARGS[@]}"
