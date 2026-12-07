#!/usr/bin/env bash
# Create the conda environment for the Jittor implementation (no PyTorch involved).
#
#   bash scripts/setup_env.sh          # creates/updates the env "intentloc_jt"
#   conda activate intentloc_jt
#
# Environment variables:
#   ENV_NAME   conda environment name          (default: intentloc_jt)
#   PYTHON     python version                  (default: 3.10)
#   NO_MPI=1   skip openmpi (single-GPU only)
#
# See the "Installation" section of README.md for what each step does and for troubleshooting.
set -euo pipefail
cd "$(dirname "$0")/.."

ENV_NAME="${ENV_NAME:-intentloc_jt}"
PYTHON="${PYTHON:-3.10}"
# Jittor builds its wheel through pip's cache; fall back to a writable location if the configured
# one is not usable (a read-only PIP_CACHE_DIR makes the build fail with a confusing error).
if [ -n "${PIP_CACHE_DIR:-}" ] && ! mkdir -p "${PIP_CACHE_DIR}" 2>/dev/null; then
  echo "[setup] PIP_CACHE_DIR=${PIP_CACHE_DIR} is not writable, using /tmp/pipcache instead"
  export PIP_CACHE_DIR=/tmp/pipcache
fi

# 1. conda environment. openmpi must be present *before* jittor is first imported: jittor decides
#    whether to build its MPI backend by looking for mpicc on PATH. unzip is only for
#    scripts/prepare_data.sh. --override-channels avoids the terms-of-service prompt of the
#    Anaconda default channels.
EXTRA_PKGS=()
[ "${NO_MPI:-0}" = "1" ] || EXTRA_PKGS+=(openmpi)
echo "[setup] creating conda env ${ENV_NAME} (python ${PYTHON})"
conda create -y -n "${ENV_NAME}" --override-channels -c conda-forge \
  "python=${PYTHON}" unzip "${EXTRA_PKGS[@]+"${EXTRA_PKGS[@]}"}" || true
PY="$(conda run -n "${ENV_NAME}" python -c 'import sys; print(sys.executable)')"

# 2.-4. jittor (built from source, needs g++) and the rest of the dependencies.
echo "[setup] installing python packages"
"${PY}" -m pip install -U pip
"${PY}" -m pip install -r requirements.txt pytest
"${PY}" -m pip install -e .

# 3. jittor needs a development CUDA + cuDNN to compile its kernels; fetch its own bundle if the
#    system one is missing or too old (this also works when only the driver is installed).
if ! "${PY}" -c "import jittor" >/dev/null 2>&1; then
  echo "[setup] first jittor import failed; downloading jittor's CUDA + cuDNN bundle"
  "${PY}" -m jittor_utils.install_cuda
fi

# 5. check
"${PY}" -c "
import jittor as jt, transformers, intentloc_jt
jt.flags.use_cuda = 1 if jt.has_cuda else 0
print('jittor', jt.__version__, '| cuda', bool(jt.has_cuda),
      '| transformers', transformers.__version__, '| intentloc_jt', intentloc_jt.__version__,
      '| gpu check', (jt.ones(3) * 2).sum().item())
"
echo "[setup] done -> conda activate ${ENV_NAME}"
