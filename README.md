# NVIDIA B300 vs. H100 SXM: FLUX.2 Dev FP8 Benchmark on RunPod

[![Deploy NVIDIA B300 on RunPod](https://img.shields.io/badge/Deploy_NVIDIA_B300_on_RunPod-7C3AED?style=for-the-badge&logo=nvidia&logoColor=white)](https://console.runpod.io/deploy?gpu=B300&utm_source=abel-dossa&utm_medium=paid-creator&utm_campaign=b300-supply-dec2026&utm_content=flux2-benchmark)

Launch a B300 pod and run the exact same sweep yourself:
[Deploy NVIDIA B300 (288 GB HBM3e) on RunPod](https://console.runpod.io/deploy?gpu=B300&utm_source=abel-dossa&utm_medium=paid-creator&utm_campaign=b300-supply-dec2026&utm_content=flux2-benchmark)

This repository contains a head-to-head FLUX.2 Dev FP8 benchmark comparing an NVIDIA H100 SXM (80 GB HBM3, $4.39/hr) against an NVIDIA B300 SXM (288 GB HBM3e, `sm_103`, $9.29/hr) on RunPod Secure Cloud (`EUR-IS-1`).

Both GPUs ran the same ComfyUI commit (`237920dcce5b`), the same NVIDIA driver (`595.112.07`), and identical model weights verified by SHA-256. Every raw JSON telemetry file, CSV table, execution log, workflow preset, and `seed=42` output image is committed here without filtering.

## What Happened on Live Hardware

### 1. Stock CUDA 12.8 falls back to emulated mxfp8 on B300 (`sm_103`)

On the first boot of the B300 pod, RunPod's stock `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` image triggered a ComfyUI warning (`PYTORCH CUDA VERSION BELOW 13.0`) and fell back to emulated `mxfp8` kernels.

Upgrading PyTorch in place to `2.14.1+cu130` enabled native `float8_e4m3fn`, `nvfp4`, and `mxfp8` execution on `sm_103`. The included [`b300-setup.sh`](b300-setup.sh) script checks compute capability and CUDA version at startup and runs this upgrade automatically.

### 2. Batch-32 runs comfortably inside 288 GB HBM3e

At `1024x1024`, the B300 scales from 1.61x faster than the H100 at `batch=1` (`9.11s` vs `14.67s` p50) to 1.93x faster at `batch=16` (`121.58s` vs `234.11s` p50).

At `batch=32`, the H100 cannot fit the job inside its 79.6 GB usable VRAM. The B300 completed `batch=32` in `258.85s` p50 at `84.0 GB` peak VRAM, which is 31.3% of its 268.6 GB usable memory.

### 3. At 4MP (`2048x2048`) batch 4, B300 is faster and cheaper per 1,000 images

At `2048x2048` with `batch=4`, the 80 GB H100 hits a memory pressure cliff. Per-image latency jumps from `75.25s` at `batch=1` to `113.10s` at `batch=4`, pushing cost up to `$138.49` per 1,000 images.

The B300 stays flat across batch sizes (`45.99s/img` at `batch=1`, `45.79s/img` at `batch=4`) at 24.7% VRAM utilization. Even though the B300 costs `$9.29/hr` versus `$4.39/hr` for the H100, its `2.47x` speed advantage at `2048_b4` brings cost down to `$118.34` per 1,000 images, 14.5% less than the H100.

### 4. Where each GPU makes sense

If your workload is small `1024x1024` batches (`b1` through `b4`) and you do not have strict `p95` tail-latency targets, the H100 SXM at `$4.39/hr` still produces cheaper images (`$17.55` vs `$20.26` per 1,000 images at `b4`).

If you need predictable `p95` latency (the B300 stayed within ~1% of `p50` across every sweep, running 2.3x to 7.8x faster than the H100 at `p95`), large batch throughput (`b16` and `b32`), or native 4MP (`2048x2048`) rendering, the B300 is the better choice.

## Measured Results

All sweeps used FLUX.2 Dev FP8, 28 steps, Euler sampler, and fixed seeds. Cold warmup runs were recorded separately and excluded from steady-state numbers (`N >= 3` measured runs per sweep).

Model SHA-256 checksums:
- `flux2_dev_fp8mixed.safetensors`: `f0b100bef2410f71...`
- `mistral_3_small_flux2_fp8.safetensors`: `439ee95764d325eb...`
- `flux2-vae.safetensors`: `6f5bb2bf1af19fe5...`

| Sweep | H100 p50 | B300 p50 | p50 Speedup | H100 p95 | B300 p95 | H100 $/1k | B300 $/1k | Peak VRAM (H100 vs B300) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024_b1` | 14.67s | 9.11s | 1.61x | 262.68s | 9.45s | $17.88 | $23.52 | 53.3 GB (67%) vs 52.0 GB (19%) |
| `1024_b2` | 28.94s | 21.42s | 1.35x | 48.70s | 21.50s | $17.64 | $27.63 | 53.3 GB (67%) vs 53.2 GB (20%) |
| `1024_b4` | 57.57s | 31.41s | 1.83x | 76.67s | 31.96s | $17.55 | $20.26 | 55.4 GB (70%) vs 55.1 GB (21%) |
| `1024_b8` | 115.36s | 60.83s | 1.90x | 145.66s | 61.58s | $17.60 | $19.62 | 50.8 GB (64%) vs 59.3 GB (22%) |
| `1024_b16` | 234.11s | 121.58s | 1.93x | 490.58s | 122.01s | $17.85 | $19.61 | 52.9 GB (66%) vs 67.1 GB (25%) |
| `1024_b32` | OOM (>80 GB) | 258.85s | B300 only | N/A | 259.94s | N/A | $20.88 | N/A vs 84.0 GB (31%) |
| `2048_b1` | 75.25s | 45.99s | 1.64x | 366.25s | 46.73s | $91.65 | $118.95 | 61.0 GB (77%) vs 69.2 GB (26%) |
| `2048_b2` | 158.88s | 90.90s | 1.75x | 459.89s | 91.08s | $96.70 | $117.30 | 51.5 GB (65%) vs 58.4 GB (22%) |
| `2048_b4` | 452.39s | 183.18s | 2.47x | 583.39s | 183.68s | $138.49 | $118.34 | 50.6 GB (64%) vs 66.4 GB (25%) |

## Charts and Visual Parity

### Throughput scaling (`1024x1024` and `2048x2048`)
![Throughput Comparison](results/charts/throughput_comparison.png)

### Cost per 1,000 images (USD)
![Cost per 1,000 Images](results/charts/cost_per_1k_images.png)

### Tail latency (`p95`)
![p95 Tail Latency](results/charts/tail_latency_p95.png)

### Peak VRAM utilization
![VRAM Headroom](results/charts/vram_headroom.png)

### Visual fidelity check (`2048x2048`, `seed=42`)
![Visual Fidelity Parity](results/charts/visual_parity_seed42.png)

## How to Reproduce on RunPod

1. [Deploy a B300 SXM pod on RunPod](https://console.runpod.io/deploy?gpu=B300&utm_source=abel-dossa&utm_medium=paid-creator&utm_campaign=b300-supply-dec2026&utm_content=flux2-benchmark) with a 120 GB Network Volume mounted at `/workspace` so the 51.3 GB of FLUX.2 FP8 weights only download once.
2. SSH into the pod and run:

```bash
git clone https://github.com/LogiSynthArchitect/runpod-b300-flux2-benchmark.git
cd runpod-b300-flux2-benchmark

# Upgrades PyTorch to cu130 on sm_103, installs ComfyUI, downloads weights, starts server
bash b300-setup.sh

# Runs the full sweep (cold warmup excluded, N=3 steady-state, 0.25s nvidia-smi polling)
python3 b300-bench.py --preset flux2-batch-preset.json --out results-my-b300 --hourly-rate 9.29
```

Methodology details and formulas are documented in [`BENCHMARK-PROTOCOL.md`](BENCHMARK-PROTOCOL.md).

## Repository Layout

```text
├── BENCHMARK-PROTOCOL.md        Benchmark methodology and economic formulas
├── b300-setup.sh                Pod bootstrap, sm_103 cu130 upgrade, ComfyUI launcher
├── b300-bench.py                Benchmark runner (p50/p95, $/1k, nvidia-smi telemetry)
├── flux2-batch-preset.json      9-sweep FLUX.2 Dev FP8 ComfyUI workflow preset
├── generate_charts.py           Rebuilds all 5 charts from results/comparison.csv
└── results/
    ├── comparison.csv           Side-by-side H100 vs B300 summary table
    ├── results-h100.{json,csv}  Raw H100 timings and hardware telemetry
    ├── results-b300.{json,csv}  Raw B300 timings and hardware telemetry
    ├── h100-runner.log          Unfiltered H100 execution log
    ├── b300-gpuonly-runner.log  Unfiltered B300 execution log
    ├── charts/                  High-resolution charts and seed=42 comparison plate
    └── samples/                 Raw seed=42 PNG outputs from both GPUs
```

---

*Disclosure: Paid technical benchmark collaboration with RunPod. All hardware testing, raw logs, and trade-off notes are published unfiltered.*
