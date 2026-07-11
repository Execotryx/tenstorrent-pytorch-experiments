#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/run_tracy.sh examples/tt_xla/resnet50_cifar100.py --batch-size 1

PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "${TT_RUNTIME_TRACE_ENABLED:-0}" == "1" ]]; then
  echo "Refusing to combine TT runtime trace with Tracy event synchronization." >&2
  echo "Disable TT runtime trace before invoking python -m tracy." >&2
  exit 2
fi

"${PYTHON_BIN}" -m tracy -p -r --sync-host-device "$@"
