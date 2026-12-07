# GPU Inference Benchmark Protocol (v1.0)

This document defines the measurement rules used for the FLUX.2 Dev FP8 comparison between NVIDIA H100 SXM and NVIDIA B300 SXM on RunPod Secure Cloud. The structure follows MLPerf Inference principles: separate cold warmup, repeated steady-state sampling (`p50` and `p95`), hardware telemetry logging, and unit-economics reporting.

## 1. Core Rules

1. **No single-run cherry-picking.** Every configuration executes a discarded cold warmup followed by `N >= 3` steady-state runs (`p50`, `p95`, `mean`, `min`, `max`).
2. **Strict parity across GPUs.** Both GPUs run identical model weights verified by SHA-256, the same ComfyUI commit SHA, the same sampler, scheduler, step count, guidance scale, prompt, and fixed seeds (`42`, `43`, `44`).
3. **Visible memory behavior.** The runner polls `nvidia-smi` every `0.25s` to record peak VRAM (GB and %), GPU utilization (%), and power draw (W). Out-of-memory failures are recorded as `OOM` rather than masked by silent offloading or reduced steps.
4. **Unit economics on every sweep.** Throughput is paired with USD cost per 1,000 images using exact, date-stamped cloud hourly pricing.
5. **Explicit trade-offs.** The report states both where the cheaper H100 wins on unit cost and where the B300 wins on throughput, tail latency, batch capacity, and 4MP unit cost.

## 2. Environment Provenance

Before measured runs begin, `b300-bench.py` records the hardware and software state into `results-<tag>.json`:

| Field | Recorded Value |
| :--- | :--- |
| GPU and driver | `nvidia-smi --query-gpu=name,memory.total,driver_version` |
| Compute stack | `torch.__version__`, `torch.version.cuda`, `TORCH_CUDA_ARCH_LIST` (`10.0;10.3` for B300 `sm_103`) |
| ComfyUI revision | `git rev-parse HEAD` inside `/workspace/ComfyUI` |
| Model checksums | Filenames and SHA-256 hashes for `flux2_dev_fp8mixed.safetensors`, `mistral_3_small_flux2_fp8.safetensors`, and `flux2-vae.safetensors` |
| Pricing lock | RunPod Secure Cloud hourly rate (`$9.29/hr` B300 SXM 288 GB vs `$4.39/hr` H100 SXM 80 GB) and UTC timestamp |

## 3. Execution Sequence

1. **Pre-flight node check.** Query ComfyUI `/object_info/{node}` for all required FLUX.2 nodes (`UNETLoader`, `CLIPLoader`, `FluxGuidance`, `BasicGuider`, `RandomNoise`, `EmptyFlux2LatentImage`, `Flux2Scheduler`, `KSamplerSelect`, `SamplerCustomAdvanced`, `VAELoader`, `VAEDecode`, `SaveImage`). Abort if any node is missing.
2. **Cold warmup (excluded from steady-state).** Run one `1024x1024`, `batch=1` pass using a distinct warmup seed (`seed=1`) so ComfyUI does not return a cached output on Run 1. Record `cold_start_s` separately.
3. **Steady-state sweeps (`flux2-batch-preset.json`).**
   - Track A (`1024x1024`): `batch = 1, 2, 4, 8, 16` (`N = 3` repeats each) on both GPUs, plus `batch = 32` on B300.
   - Track B (`2048x2048`, 4MP): `batch = 1, 2, 4` (`N = 3` repeats each) on both GPUs.
4. **OOM recovery.** If a sweep raises `OutOfMemoryError` or `CUDA out of memory`, log `status = "OOM"` with `peak_vram_gb`, call `POST /free` (`unload_models: true, free_memory: true`), wait `2.0s`, and proceed to the next sweep.

## 4. Metrics and Formulas

Each sweep logs `p50_batch_s` (median), `p95_batch_s`, `mean_batch_s`, `min_batch_s`, `max_batch_s`, and `sec_per_image = p50_batch_s / batch_size`.

- Throughput: `images_per_sec = batch_size / p50_batch_s`, `images_per_hr = images_per_sec * 3600`
- Cost per 1,000 images: `cost_per_1k_usd = (hourly_rate_usd / images_per_hr) * 1000`
- Telemetry (`0.25s` interval): `peak_vram_gb`, `peak_vram_pct`, `avg_gpu_util_pct`, `peak_gpu_util_pct`, `avg_power_w`, `peak_power_w`

## 5. Visual Fidelity Verification

Run 0 on `1024_b1` and `2048_b1` uses fixed `seed=42` with the exact same prompt on both GPUs. All four output PNGs are committed under `results/samples/` so readers can inspect parity directly.
