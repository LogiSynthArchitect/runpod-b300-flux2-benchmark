#!/usr/bin/env bash
set -euo pipefail
# ==============================================================================
# RunPod B300 (Blackwell Ultra) / H100 FLUX.2 Benchmark Setup
# Pre-flight: verifies CUDA 12.8+ & PyTorch Blackwell support, installs/updates
# ComfyUI onto /workspace, downloads FLUX.2 FP8 weights once onto the Network
# Volume, and launches headless ComfyUI on 127.0.0.1:8188.
# ==============================================================================

LOG="/workspace/b300-setup.log"
COMFY_DIR="/workspace/ComfyUI"
MODELS_DIR="/workspace/models"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== B300 / H100 FLUX.2 SETUP START ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$LOG"

python3 - <<'PY' | tee -a "$LOG"
import torch
print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | Available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA not available")
cap = torch.cuda.get_device_capability(0)
print(f"Device: {torch.cuda.get_device_name(0)} | Capability: {cap}")
PY

# Blackwell Ultra (sm_103) requires PyTorch built with CUDA 13.0+ for native FP8/FP4/mxfp8 ops
NEED_CU130=$(python3 - <<'PY'
import torch
cap = torch.cuda.get_device_capability(0)
cuda_ver = tuple(int(x) for x in (torch.version.cuda or "0.0").split(".")[:2])
print("yes" if (cap >= (10, 3) and cuda_ver < (13, 0)) else "no")
PY
)

if [ "$NEED_CU130" = "yes" ]; then
  log "Blackwell Ultra (sm_103) detected on CUDA < 13.0 — upgrading PyTorch to cu130 for native FP8/FP4/mxfp8 ops..."
  pip install -q --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130 | tee -a "$LOG"
fi

python3 - <<'PY' | tee -a "$LOG"
import torch
print(f"Verified PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | Capability: {torch.cuda.get_device_capability(0)}")
x = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
_ = x @ x
torch.cuda.synchronize()
print("CUDA matmul smoke test: PASS")
PY

if [ ! -d "$COMFY_DIR/.git" ]; then
  log "Cloning ComfyUI into $COMFY_DIR..."
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFY_DIR" 2>&1 | tail -n 5 | tee -a "$LOG"
else
  log "ComfyUI already present at $COMFY_DIR"
fi

export CUDA_CACHE_PATH="/workspace/.cuda_cache"
export TORCH_CUDA_ARCH_LIST="10.0;10.3"
mkdir -p "$CUDA_CACHE_PATH"

log "Installing ComfyUI requirements (pinning container PyTorch/CUDA via constraints)..."
CONSTRAINTS="/tmp/torch-constraints.txt"
python3 - <<'PY' > "$CONSTRAINTS"
import importlib.metadata as m
for pkg in ("torch", "torchvision", "torchaudio"):
    try:
        print(f"{pkg}=={m.version(pkg)}")
    except m.PackageNotFoundError:
        pass
PY
pip install -q -c "$CONSTRAINTS" -r <(grep -vE '^(torch|torchvision|torchaudio)\b' "$COMFY_DIR/requirements.txt" || true) 2>&1 | tail -n 5 | tee -a "$LOG"
pip install -q -c "$CONSTRAINTS" huggingface_hub requests 2>&1 | tail -n 5 | tee -a "$LOG"

mkdir -p "$MODELS_DIR/diffusion_models" "$MODELS_DIR/clip" "$MODELS_DIR/flux"

log "Checking/downloading FLUX.2 FP8 models (~51.3 GB total; skips existing)..."
python3 - <<'PY' | tee -a "$LOG"
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

targets = [
    ("Comfy-Org/flux2-dev", "split_files/diffusion_models/flux2_dev_fp8mixed.safetensors", "/workspace/models/diffusion_models/flux2_dev_fp8mixed.safetensors"),
    ("Comfy-Org/flux2-dev", "split_files/text_encoders/mistral_3_small_flux2_fp8.safetensors", "/workspace/models/clip/mistral_3_small_flux2_fp8.safetensors"),
    ("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors", "/workspace/models/flux/flux2-vae.safetensors"),
]

for repo, filename, dest in targets:
    dest_p = Path(dest)
    if dest_p.exists() and dest_p.stat().st_size > 100_000_000:
        print(f"SKIP (exists): {dest} ({dest_p.stat().st_size / 1e9:.2f} GB)", flush=True)
        continue
    print(f"DOWNLOADING: {filename} -> {dest}", flush=True)
    tmp_dir = str(dest_p.parent / "_hf_tmp")
    downloaded = hf_hub_download(repo_id=repo, filename=filename, local_dir=tmp_dir)
    os.replace(downloaded, dest)
    os.system(f"rm -rf '{tmp_dir}'")
    print(f"OK: {dest} ({dest_p.stat().st_size / 1e9:.2f} GB)", flush=True)
PY

mkdir -p "$COMFY_DIR/models/diffusion_models" "$COMFY_DIR/models/checkpoints" "$COMFY_DIR/models/text_encoders" "$COMFY_DIR/models/clip" "$COMFY_DIR/models/vae"
ln -sf "$MODELS_DIR/diffusion_models/flux2_dev_fp8mixed.safetensors" "$COMFY_DIR/models/diffusion_models/flux2_dev_fp8mixed.safetensors"
ln -sf "$MODELS_DIR/diffusion_models/flux2_dev_fp8mixed.safetensors" "$COMFY_DIR/models/checkpoints/flux2_dev_fp8mixed.safetensors"
ln -sf "$MODELS_DIR/clip/mistral_3_small_flux2_fp8.safetensors" "$COMFY_DIR/models/text_encoders/mistral_3_small_flux2_fp8.safetensors"
ln -sf "$MODELS_DIR/clip/mistral_3_small_flux2_fp8.safetensors" "$COMFY_DIR/models/clip/mistral_3_small_flux2_fp8.safetensors"
ln -sf "$MODELS_DIR/flux/flux2-vae.safetensors" "$COMFY_DIR/models/vae/flux2-vae.safetensors"

if ! curl -sf http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
  log "Starting ComfyUI on 127.0.0.1:8188..."
  nohup python3 "$COMFY_DIR/main.py" --listen 127.0.0.1 --port 8188 --highvram > /workspace/comfyui.log 2>&1 &
  for i in $(seq 1 60); do
    if curl -sf http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
      log "ComfyUI ready!"
      break
    fi
    sleep 2
  done
else
  log "ComfyUI already running on 127.0.0.1:8188"
fi

curl -sf http://127.0.0.1:8188/system_stats | head -c 300
echo ""
log "=== SETUP COMPLETE ==="
