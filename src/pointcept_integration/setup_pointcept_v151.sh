#!/usr/bin/env bash
set -euo pipefail

# Clone the Pointcept code version matching the released PTv3+PPT checkpoint and
# prepare a separate conda environment. This script intentionally does not install
# PyTorch automatically because the correct wheel depends on the machine's CUDA
# driver/toolkit. Run the printed CUDA checks, then install the matching PyTorch.

BASE_DIR="${BASE_DIR:-/home/lodestargpu/Gautam/occ3d}"
POINTCEPT_ROOT="${POINTCEPT_ROOT:-$BASE_DIR/Pointcept-v1.5.1-clean}"
ENV_NAME="${ENV_NAME:-pointcept-v151}"

printf '\n=== GPU / CUDA information ===\n'
nvidia-smi || true
nvcc --version || true

if [[ ! -d "$POINTCEPT_ROOT/.git" ]]; then
  git clone --branch v1.5.1 --depth 1 https://github.com/Pointcept/Pointcept.git "$POINTCEPT_ROOT"
else
  echo "Pointcept already exists at $POINTCEPT_ROOT"
  git -C "$POINTCEPT_ROOT" fetch --tags
  git -C "$POINTCEPT_ROOT" checkout v1.5.1
fi

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -n "$ENV_NAME" python=3.10 -y
fi

cat <<EOF

Pointcept v1.5.1 is ready at:
  $POINTCEPT_ROOT

Next, activate the separate environment:
  conda activate $ENV_NAME

Install build/runtime compatibility packages BEFORE importing PyTorch extensions:
  python -m pip install --upgrade pip
  python -m pip install numpy==1.26.4 setuptools==69.5.1 wheel packaging ninja

Why these pins:
  - PyTorch 2.1.x wheels are not compatible with NumPy 2.x (_ARRAY_API error).
  - Pointcept v1.5.1 / torch cpp_extension imports pkg_resources, supplied by
    setuptools 69.5.1. Very new setuptools releases may not expose it.
  - Pointcept v1.5.1 calls yapf.yapflib.yapf_api.FormatCode(..., verify=True).
    YAPF 0.40.2 removed the public verify parameter, so use YAPF 0.40.1.

Then install a PyTorch build compatible with YOUR CUDA/driver. Examples only:

  # CUDA 11.8 wheel
  pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

  # CUDA 12.1 wheel
  pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121

Verify before continuing:
  python - <<'PY'
  import numpy, setuptools, torch
  import pkg_resources
  print('numpy:', numpy.__version__)
  print('setuptools:', setuptools.__version__)
  print('torch:', torch.__version__)
  print('torch CUDA:', torch.version.cuda)
  print('CUDA available:', torch.cuda.is_available())
  if torch.cuda.is_available():
      print('GPU:', torch.cuda.get_device_name(0))
  print('pkg_resources: OK')
  PY

Install Pointcept runtime dependencies without upgrading NumPy:
  pip install h5py pyyaml sharedarray tensorboard tensorboardx yapf==0.40.1 addict einops scipy plyfile termcolor timm ftfy regex tqdm huggingface_hub
  pip install git+https://github.com/openai/CLIP.git
  pip install numpy==1.26.4 setuptools==69.5.1 yapf==0.40.1

Install FlashAttention only when your CUDA/PyTorch combination supports it:
  pip install flash-attn --no-build-isolation

If FlashAttention installation fails, do not block the experiment. The inference
runner supports PTV3_DISABLE_FLASH=1 and will use standard attention instead.

Pointops note:
  PTv3 does not require pointops for its backbone. Pointcept documents pointops for
  PTv1/PTv2 and some precise-evaluation paths. Skip pointops for the first PTv3
  smoke test. Install it only if inference later reports a missing pointops operator.

Optional pointops installation, only if required:
  cd $POINTCEPT_ROOT/libs/pointops
  python setup.py install
  cd $POINTCEPT_ROOT

Download the released PTv3+PPT ScanNet checkpoint:
  mkdir -p $POINTCEPT_ROOT/pretrained
  hf download Pointcept/PointTransformerV3 \
    scannet-semseg-pt-v3m1-1-ppt-extreme/model/model_best.pth \
    --local-dir $POINTCEPT_ROOT/pretrained

Expected checkpoint:
  $POINTCEPT_ROOT/pretrained/scannet-semseg-pt-v3m1-1-ppt-extreme/model/model_best.pth
EOF
