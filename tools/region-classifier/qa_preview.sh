#!/usr/bin/env bash
# Render side-by-side raw vs OCR + 4-head classifier previews for manga pages.
# Examples:
#   ./tools/region-classifier/qa_preview.sh --source ~/Projects/docker-storage/FukidashiServer/raw-manga --count 30 --order random
#   ./tools/region-classifier/qa_preview.sh --source ~/Projects/docker-storage/FukidashiServer/raw-manga --count 20 --order sequential
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${DIR}/.venv"
PY="${VENV}/bin/python"

if [[ ! -x "${PY}" ]]; then
  echo "error: venv not found at ${VENV}; run ./tools/region-classifier/train.sh --smoke first" >&2
  exit 1
fi

exec "${PY}" "${DIR}/qa_preview.py" "$@"
