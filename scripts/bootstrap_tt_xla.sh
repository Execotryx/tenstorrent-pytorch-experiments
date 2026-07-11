#!/usr/bin/env bash
set -euo pipefail

# No chmod or sudo is required by this wrapper itself:
#   bash scripts/bootstrap_tt_xla.sh

PYTHON_BIN="${PYTHON_BIN:-python3.12}"
VENV_DIR="${TT_VENV_DIR:-.venv}"
TT_INDEX_URL="${TT_FORGE_INDEX_URL:-https://pypi.eng.aws.tenstorrent.com/}"

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/python" -m pip install --upgrade pip
"${VENV_DIR}/bin/python" -m pip install pjrt-plugin-tt --extra-index-url "${TT_INDEX_URL}"

if [[ "${TT_SKIP_FORGE_INSTALL:-0}" != "1" ]]; then
  "${VENV_DIR}/bin/tt-forge-install"
fi

cat <<EOF
Environment created at ${VENV_DIR}

Activate it with:
  source ${VENV_DIR}/bin/activate

Then verify:
  tt-smi
  python -c "import jax; print(jax.devices('tt'))"
EOF
