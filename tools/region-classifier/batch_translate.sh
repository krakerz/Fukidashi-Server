#!/usr/bin/env bash
# Batch-translate manga/manhwa pages or .cbz/.zip archives and save only the translated images.
# Examples:
#   ./tools/region-classifier/batch_translate.sh --source ~/manga/Chapter1.cbz --out-dir ./translated
#   ./tools/region-classifier/batch_translate.sh --source ~/manga --out-dir ./translated --server http://localhost:8790
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${DIR}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="$(command -v python3)"
fi

exec "${PY}" "${DIR}/batch_translate.py" "$@"
