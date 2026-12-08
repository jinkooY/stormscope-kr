#!/usr/bin/env bash
# Bootstrap StormScope-KR on an AMD Cloud MI300X (192GB HBM3, gfx942) ROCm instance.
# Recommended base image: rocm/pytorch:rocm6.4_ubuntu22.04_py3.10_pytorch_release_2.6.0 (or newer ROCm 6.4+/7.x)
set -euo pipefail

REPO_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORK_ROOT="${WORK_ROOT:-/workspace/stormscope_kr}"

echo "=== [1/4] Checking AMD ROCm GPU & PyTorch runtime ==="
rocm-smi --showproductname --showmeminfo vram || true
python3 - <<'PY'
import torch
print("torch:", torch.__version__)
print("hip:", getattr(torch.version, "hip", None))
print("cuda_available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "ROCm GPU not visible to PyTorch!"
props = torch.cuda.get_device_properties(0)
print(f"gpu: {props.name} ({props.total_memory / (1024**3):.1f} GiB), arch={getattr(props, 'gcnArchName', 'unknown')}")
PY

echo "=== [2/4] Installing StormScope-KR Python dependencies (keeping ROCm PyTorch untouched) ==="
# Versions validated on the A6000 training server. Unpinned installs could pull an untested
# release, and an unmet requirement could make pip swap the ROCm torch for a CUDA wheel from PyPI.
EARTH2STUDIO_VERSION="${EARTH2STUDIO_VERSION:-0.20.0}"
PHYSICSNEMO_VERSION="${PHYSICSNEMO_VERSION:-2.2.2}"
PIP=(python3 -m pip)
# Disposable cloud image: allow installing into the image's interpreter if it is PEP 668 "externally managed".
export PIP_BREAK_SYSTEM_PACKAGES="${PIP_BREAK_SYSTEM_PACKAGES:-1}"

# Freeze the image's ROCm torch stack (torch, torchvision, torchaudio, triton / pytorch-triton-rocm) as pip
# constraints so no dependency resolution can replace it.
TORCH_CONSTRAINTS="$(mktemp /tmp/rocm_torch_constraints.XXXXXX.txt)"
python3 - "${TORCH_CONSTRAINTS}" <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version
names = ["torch", "torchvision", "torchaudio", "triton", "pytorch-triton-rocm"]
lines = []
for n in names:
    try:
        lines.append(f"{n}=={version(n)}")
    except PackageNotFoundError:
        pass
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
print("pinned ROCm torch stack:", ", ".join(lines))
PY
TORCH_BEFORE="$(python3 -c 'import torch; print(torch.__version__, torch.version.hip)')"

"${PIP[@]}" install --no-deps --upgrade-strategy only-if-needed \
    "zstandard>=0.22" "pyyaml>=6.0" "scipy>=1.11" "scikit-image>=0.22" \
    "einops>=0.7" "timm>=1.0" "netCDF4>=1.6" "h5py>=3.10" "pyproj>=3.6" "xarray>=2024.1"
"${PIP[@]}" install --no-build-isolation -c "${TORCH_CONSTRAINTS}" \
    "earth2studio==${EARTH2STUDIO_VERSION}" "nvidia-physicsnemo==${PHYSICSNEMO_VERSION}" || \
    "${PIP[@]}" install --no-deps "earth2studio==${EARTH2STUDIO_VERSION}" "nvidia-physicsnemo==${PHYSICSNEMO_VERSION}"
"${PIP[@]}" install -e "${REPO_DIR}" --no-deps

TORCH_AFTER="$(python3 -c 'import torch; print(torch.__version__, torch.version.hip)')"
if [[ "${TORCH_AFTER}" != "${TORCH_BEFORE}" ]]; then
    echo "FATAL: pip changed the ROCm PyTorch (${TORCH_BEFORE} -> ${TORCH_AFTER}). Stop and fix before Phase 0." >&2
    exit 4
fi
python3 - <<'PY'
import torch
assert torch.version.hip, "torch is no longer a ROCm build"
assert torch.cuda.is_available(), "ROCm GPU not visible to PyTorch after dependency install!"
import earth2studio, physicsnemo  # noqa: F401  (import check only)
print("ROCm torch intact:", torch.__version__, "hip", torch.version.hip)
PY

echo "=== [3/4] Checking NATTEN / ROCm fallback backend ==="
python3 - <<'PY'
import json
from stormscope_kr.model.rocm_compat import configure_natten_backend
info = configure_natten_backend("auto")
print(json.dumps(info, indent=2))
PY

echo "=== [4/4] Preparing workspace directories under ${WORK_ROOT} ==="
mkdir -p "${WORK_ROOT}"/{hf_goes_mrms,repacked,checkpoints,evals,shards_tier_s,shards_tier_m}
echo "Setup complete. Next steps:"
echo "  1. Sync data:   bash scripts/amd_cloud_sync.sh pull-tier-s <USER>@<NAS_HOST>"
echo "  2. Phase 0:     python3 scripts/run_amd_mi300x.py --mode phase0 --work-root ${WORK_ROOT}"
echo "  3. Session 1:   tmux new -s s1 'python3 scripts/run_amd_mi300x.py --mode session1 --work-root ${WORK_ROOT} --max-hours 14'"
