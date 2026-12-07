# NVIDIA B300 (Blackwell Ultra) vs. H100 SXM — Reproducible FLUX.2 Dev FP8 Benchmark

[![Deploy B300 on RunPod](https://img.shields.io/badge/Deploy_NVIDIA_B300_on_RunPod-7C3AED?style=for-the-badge&logo=nvidia&logoColor=white)](https://console.runpod.io/deploy?gpu=B300&utm_source=abel-dossa&utm_medium=paid-creator&utm_campaign=b300-supply-dec2026&utm_content=flux2-benchmark)

> **Launch a B300 Pod and reproduce this benchmark yourself:**
> **[Deploy NVIDIA B300 (288 GB HBM3e) on RunPod](https://console.runpod.io/deploy?gpu=B300&utm_source=abel-dossa&utm_medium=paid-creator&utm_campaign=b300-supply-dec2026&utm_content=flux2-benchmark)**

A fully reproducible, MLPerf-aligned head-to-head benchmark of **FLUX.2 Dev FP8** (`28 steps`, `Euler`, `1024×1024` batch `1→32` and `2048×2048` 4MP batch `1→4`) comparing **NVIDIA H100 SXM (80 GB HBM3, `$4.39/hr`)** against **NVIDIA B300 SXM (288 GB HBM3e, `sm_103`, `$9.29/hr`)** on RunPod Secure Cloud (`EUR-IS-1`).

Every raw JSON telemetry log, CSV table, ComfyUI workflow preset, setup script, and `seed=42` output PNG is committed unfiltered in this repository.

---

## Key Engineering Findings

1. **The `cu128 → cu130` Blackwell Ultra Gotcha (Important for Production):**
   RunPod's stock `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` image triggers ComfyUI's `WARNING: PYTORCH CUDA VERSION BELOW 13.0` on Blackwell Ultra (`sm_103`) and emulates `mxfp8`. Upgrading PyTorch to **`cu130`** (`PyTorch 2.14.1+cu130`) unlocked 100% native Blackwell Ultra ops (`float8_e4m3fn`, `nvfp4`, `mxfp8`). Our [`b300-setup.sh`](b300-setup.sh) handles this upgrade automatically.
2. **4MP Batch-4 Knockout (`2048_b4`):**
   At `2048×2048 batch=4`, the 80 GB H100 hits a VRAM offload/thrash cliff (`113.1 s/img`, `$138.49 / 1,000 images`). The B300 stays flat at **`45.8 s/img`** — making B300 **2.47× faster AND 14.5% cheaper per 1,000 images** even at `$9.29/hr`.
3. **True `batch=32` Unlock (`1024_b32`):**
   B300 generated **32 simultaneous `1024×1024` FLUX.2 images** at **`84.0 GB` peak VRAM** (still only **31.3%** of its 268.6 GB usable HBM3e), leaving over 184 GB free. Physically impossible on an 80 GB H100.
4. **Honest Economics (When to Pick H100 vs. B300):**
   - **Pick H100 SXM (`$4.39/hr`)** if you only run small `1024×1024` batches (`b1–b4`) and do not have strict `p95` tail-latency SLAs (`$17.55` vs `$20.26` per 1k images at `b4`).
   - **Pick B300 SXM (`$9.29/hr`)** if you need predictable `p95` SLAs (`2.3×–7.8×` faster tail latency), massive batching (`b16–b32`), or native **4MP (`2048×2048`)** rendering where B300 wins on both speed and `$/1k`.

---

## Verified Head-to-Head Results

*Software stack: ComfyUI `237920dcce5b`, NVIDIA Driver `595.112.07`, identical model SHA-256 weights (`flux2_dev_fp8mixed.safetensors`: `f0b100bef2410f71...`, `mistral_3_small_flux2_fp8.safetensors`: `439ee95764d325eb...`, `flux2-vae.safetensors`: `6f5bb2bf1af19fe5...`). Cold warmup excluded; steady-state `N ≥ 3` runs per sweep.*

| Sweep | H100 p50 | B300 p50 | p50 Speedup | H100 p95 | B300 p95 | H100 `$/1k` | B300 `$/1k` | Peak VRAM (H100 vs B300) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024_b1` | 14.67s | **9.11s** | **1.61×** | 262.68s | **9.45s** | **$17.88** | $23.52 | 53.3 GB (67%) vs **52.0 GB (19%)** |
| `1024_b2` | 28.94s | **21.42s** | **1.35×** | 48.70s | **21.50s** | **$17.64** | $27.63 | 53.3 GB (67%) vs **53.2 GB (20%)** |
| `1024_b4` | 57.57s | **31.41s** | **1.83×** | 76.67s | **31.96s** | **$17.55** | $20.26 | 55.4 GB (70%) vs **55.1 GB (21%)** |
| `1024_b8` | 115.36s | **60.83s** | **1.90×** | 145.66s | **61.58s** | **$17.60** | $19.62 | 50.8 GB (64%) vs **59.3 GB (22%)** |
| `1024_b16` | 234.11s | **121.58s** | **1.93×** | 490.58s | **122.01s** | **$17.85** | $19.61 | 52.9 GB (66%) vs **67.1 GB (25%)** |
| `1024_b32` | *OOM (>80 GB)* | **258.85s** | **B300-only** | — | **259.94s** | — | **$20.88** | — vs **84.0 GB (31%)** |
| `2048_b1` (4MP) | 75.25s | **45.99s** | **1.64×** | 366.25s | **46.73s** | **$91.65** | $118.95 | 61.0 GB (77%) vs **69.2 GB (26%)** |
| `2048_b2` (4MP) | 158.88s | **90.90s** | **1.75×** | 459.89s | **91.08s** | **$96.70** | $117.30 | 51.5 GB (65%) vs **58.4 GB (22%)** |
| `2048_b4` (4MP) | 452.39s | **183.18s** | **2.47×** | 583.39s | **183.68s** | $138.49 | **$118.34** | 50.6 GB (64%) vs **66.4 GB (25%)** |

---

## Charts & Visual Fidelity Parity

### Throughput Scaling (`1024×1024` & `2048×2048` 4MP)
![Throughput Comparison](results/charts/throughput_comparison.png)

### Honest Economics (`$/1,000 Images`)
![Cost per 1,000 Images](results/charts/cost_per_1k_images.png)

### Production SLA Predictability (`p95` Tail Latency)
![p95 Tail Latency](results/charts/tail_latency_p95.png)

### HBM Headroom (80 GB H100 vs. 288 GB B300)
![VRAM Headroom](results/charts/vram_headroom.png)

### Visual Fidelity Parity (`2048×2048` 4MP · `seed=42`)
![Visual Fidelity Parity](results/charts/visual_parity_seed42.png)

---

## Reproduce on RunPod in 3 Commands

1. **[Deploy a B300 SXM Pod on RunPod](https://console.runpod.io/deploy?gpu=B300&utm_source=abel-dossa&utm_medium=paid-creator&utm_campaign=b300-supply-dec2026&utm_content=flux2-benchmark)** (attach a 120 GB Network Volume at `/workspace` so the 51.3 GB FLUX.2 FP8 weights download once).
2. SSH into your pod and run:

```bash
git clone https://github.com/LogiSynthArchitect/runpod-b300-flux2-benchmark.git
cd runpod-b300-flux2-benchmark

# 1. Auto-upgrades PyTorch to cu130 on sm_103, installs ComfyUI, downloads FLUX.2 FP8 weights, starts server
bash b300-setup.sh

# 2. Runs full Protocol v1.0 sweep (cold warmup excluded, N=3 steady-state, 0.25s nvidia-smi telemetry)
python3 b300-bench.py --preset flux2-batch-preset.json --out results-my-b300 --hourly-rate 9.29
```

Full methodology and rules are documented in [`BENCHMARK-PROTOCOL.md`](BENCHMARK-PROTOCOL.md).

---

## Repository Structure

```text
├── BENCHMARK-PROTOCOL.md        # Canonical MLPerf-aligned GPU benchmark protocol
├── b300-setup.sh                # Automated setup + sm_103 cu130 PyTorch upgrade + ComfyUI launcher
├── b300-bench.py                # Reproducible benchmark harness (p50/p95, $/1k, VRAM/util/power telemetry)
├── flux2-batch-preset.json      # 9-sweep FLUX.2 Dev FP8 ComfyUI workflow preset
├── generate_charts.py           # Reproduces all 5 publication charts from results/comparison.csv
└── results/
    ├── comparison.csv           # Side-by-side H100 vs B300 summary table
    ├── results-h100.{json,csv}  # Raw H100 telemetry & per-run timings
    ├── results-b300.{json,csv}  # Raw B300 telemetry & per-run timings
    ├── h100-runner.log          # Full unfiltered H100 execution log
    ├── b300-gpuonly-runner.log  # Full unfiltered B300 execution log
    ├── charts/                  # All 5 high-resolution benchmark charts
    └── samples/                 # Raw seed=42 1024x1024 & 2048x2048 PNG outputs from both GPUs
```

---

*Disclosure: Paid technical benchmark collaboration with RunPod. All hardware testing, methodology, raw logs, and trade-off analysis were executed independently under [BENCHMARK-PROTOCOL.md](BENCHMARK-PROTOCOL.md).*
