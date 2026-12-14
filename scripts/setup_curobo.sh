#!/usr/bin/env bash
# Install the cuRobo revision used by Isaac Lab 3 into the existing CUDA 13 environment.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/lab3_env.sh"
CUROBO_REV=ebb71702f3f70e767f40fd8e050674af0288abe8
CUROBO_DIR="$SIMRL_ROOT/third_party/curobo"
UV_BIN="$(command -v uv || true)"
[[ -n "$UV_BIN" ]] || UV_BIN="$HOME/.local/bin/uv"
[[ -x "$UV_BIN" ]] || { echo "uv is required; run scripts/setup_lab3.sh first." >&2; exit 1; }

"$SIMRL_PYTHON" - <<'PY'
import sys, torch
assert sys.version_info[:2] == (3, 12), "This installer targets the project's Python 3.12 environment"
assert torch.version.cuda and torch.version.cuda.startswith("13.0"), "Expected the existing CUDA 13.0 PyTorch build"
assert torch.cuda.is_available(), "A working CUDA GPU is required"
print(f"Installing cuRobo into {sys.executable}; torch {torch.__version__}")
PY

# Preserve installed versions while adding the missing build/runtime dependencies.
constraints="$(mktemp)"
trap 'rm -f "$constraints"' EXIT
"$SIMRL_PYTHON" - "$constraints" <<'PY'
import importlib.metadata as m
from pathlib import Path
import sys
Path(sys.argv[1]).write_text("".join(
    f"{d.metadata['Name']}=={d.version}\n" for d in m.distributions()
))
PY
"$UV_BIN" pip install --python "$SIMRL_PYTHON" --constraint "$constraints" \
    'nvidia-cuda-nvcc==13.0.88' 'nvidia-cuda-crt==13.0.88' \
    'nvidia-nvvm==13.0.88' 'nvidia-cuda-cccl==13.0.85' \
    'setuptools-scm>=6.2' ninja wheel pybind11 numpy-quaternion yourdfpy scikit-image tomli 'coal==3.0.2'

if [[ ! -d "$CUROBO_DIR/.git" ]]; then
    [[ ! -e "$CUROBO_DIR" ]] || { echo "$CUROBO_DIR already exists without Git metadata" >&2; exit 1; }
    git init "$CUROBO_DIR"
    git -C "$CUROBO_DIR" remote add origin https://github.com/NVlabs/curobo.git
    git -C "$CUROBO_DIR" fetch --depth 100 origin "$CUROBO_REV"
    git -C "$CUROBO_DIR" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$CUROBO_DIR" rev-parse HEAD)" == "$CUROBO_REV" ]] || {
    echo "Existing cuRobo checkout differs from the Isaac Lab pin; leaving it unchanged." >&2
    exit 1
}
git -C "$CUROBO_DIR" fetch --depth 1 origin tag v0.7.7

# Warp 1.13+ moved the PyTorch helpers to its public top-level namespace.
"$SIMRL_PYTHON" - "$CUROBO_DIR" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1]) / "src/curobo/geom/sdf/world_mesh.py"
old = "wp.torch.device_from_torch(self.tensor_args.device)"
new = "wp.device_from_torch(self.tensor_args.device)"
source = path.read_text()
if old in source:
    path.write_text(source.replace(old, new))
elif new not in source:
    raise RuntimeError(f"Unexpected Warp interface in {path}")
PY

# The CUDA 13 wheel supplies nvcc/headers next to the existing runtime.
# Keep the system CUDA 12.6 installation and global shell configuration intact.
export CUDA_HOME
CUDA_HOME="$("$SIMRL_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13")')"
export PATH="$(dirname "$SIMRL_PYTHON"):$CUDA_HOME/bin:$PATH"
if [[ ! -e "$CUDA_HOME/lib/libcudart.so" ]]; then
    ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
fi
export TORCH_CUDA_ARCH_LIST
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$("$SIMRL_PYTHON" -c 'import torch; print(".".join(map(str, torch.cuda.get_device_capability())))')}"
export MAX_JOBS="${MAX_JOBS:-4}"
"$UV_BIN" pip install --python "$SIMRL_PYTHON" --no-deps --no-build-isolation -e "$CUROBO_DIR"
"$SIMRL_PYTHON" "$SCRIPT_DIR/check_curobo.py"
