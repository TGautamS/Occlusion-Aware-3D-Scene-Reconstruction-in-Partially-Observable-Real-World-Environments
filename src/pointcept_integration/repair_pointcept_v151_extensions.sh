#!/usr/bin/env bash
set -euo pipefail

# Repair/install the compiled dependencies needed merely to import all models in
# Pointcept v1.5.1. Run only inside the pointcept-v151 conda environment.

POINTCEPT_ROOT="${POINTCEPT_ROOT:-/home/lodestargpu/Gautam/occ3d/Pointcept-v1.5.1}"
MAX_JOBS="${MAX_JOBS:-8}"

python -m pip install --upgrade pip
python -m pip install numpy==1.26.4 setuptools==69.5.1 wheel packaging ninja

TORCH_VERSION="$(python - <<'PY'
import torch
print(torch.__version__.split('+')[0])
PY
)"
CUDA_TAG="$(python - <<'PY'
import torch
if torch.version.cuda is None:
    raise SystemExit('PyTorch is CPU-only; install a CUDA PyTorch build first.')
print('cu' + torch.version.cuda.replace('.', ''))
PY
)"
CUDA_ARCH="$(python - <<'PY'
import torch
major, minor = torch.cuda.get_device_capability(0)
print(f'{major}.{minor}')
PY
)"

printf 'Detected torch=%s, CUDA tag=%s, GPU arch=%s\n' "$TORCH_VERSION" "$CUDA_TAG" "$CUDA_ARCH"

# Pointcept imports torch_geometric / torch_scatter from modules imported by
# pointcept.models.__init__, even when the selected checkpoint is PTv3.
PYG_WHEEL_URL="https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_TAG}.html"
python -m pip install \
  pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
  -f "$PYG_WHEEL_URL"
python -m pip install torch-geometric==2.4.0

# Pointcept also imports the SpConv SparseUNet module during model registration.
case "$CUDA_TAG" in
  cu118)
    python -m pip install spconv-cu118
    ;;
  cu117)
    python -m pip install spconv-cu117
    ;;
  cu116)
    python -m pip install spconv-cu116
    ;;
  cu113)
    python -m pip install spconv-cu113
    ;;
  cu120|cu121)
    # PyPI commonly publishes the CUDA 12 build as spconv-cu120. It generally
    # works with CUDA-12 PyTorch wheels. If import fails, use the cu118 stack.
    python -m pip install spconv-cu120
    ;;
  *)
    echo "Unsupported/untested CUDA tag for automatic SpConv install: $CUDA_TAG" >&2
    echo "Install the matching spconv package manually, or use torch 2.1.0+cu118." >&2
    exit 2
    ;;
esac

# Pointcept v1.5.1 imports PTv1 modules unconditionally, and those import pointops.
# The setup.py is under libs/pointops, not the Pointcept repository root.
cd "$POINTCEPT_ROOT/libs/pointops"
rm -rf build dist *.egg-info
MAX_JOBS="$MAX_JOBS" TORCH_CUDA_ARCH_LIST="$CUDA_ARCH" python setup.py install
cd "$POINTCEPT_ROOT"

python - <<'PY'
import numpy
import torch
import torch_geometric
import torch_scatter
import torch_sparse
import torch_cluster
import spconv.pytorch as spconv
import pointops

print('NumPy:', numpy.__version__)
print('Torch:', torch.__version__)
print('Torch CUDA:', torch.version.cuda)
print('torch_geometric:', torch_geometric.__version__)
print('spconv:', spconv.__version__ if hasattr(spconv, '__version__') else 'import OK')
print('pointops: import OK')
print('All Pointcept extension imports: OK')
PY
