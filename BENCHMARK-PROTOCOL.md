# Sovereign Forge — Canonical GPU Inference Benchmark Protocol (v1.0)

> **Status:** PERMANENT STUDIO LAW (Supersedes all prior ad-hoc GPU benchmarking notes)
> **Owner:** Abel Dossa / Sovereign Forge
> **Reference Standard:** Aligned with **MLPerf Inference** (Warmup → Steady-State → `p50`/`p95`), **NVIDIA GenAI-Perf**, and **RunPod Engineering Standards**
> **Active Deal:** RunPod Paid B300 vs. H100 FLUX.2 Benchmark (`BR-20261206-001` superseded)

---

## 1. Purpose & Non-Negotiable Principles

Every public or client-paid GPU benchmark published by Sovereign Forge must survive scrutiny from senior ML infrastructure engineers. A benchmark is **invalid** if it violates any of these 5 laws:

1. **Zero Cherry-Picking:** Never report a single lucky run. Every configuration reports `N >= 3` steady-state runs (`p50`, `p95`, `mean`, `min`, `max`) after a separate, discarded cold warmup.
2. **Strict Apples-to-Apples Parity:** Identical model weights (verified by SHA-256), identical ComfyUI commit SHA, identical sampler/scheduler/steps/guidance, identical prompts, and fixed seeds (`42, 43, 44`).
3. **Zero Hidden Offloading:** Always log **Peak VRAM (GB & %)**, **GPU Utilization (%)**, and **Power Draw (W)**. If a GPU hits OOM or triggers CPU offloading, record it honestly as `OOM` or `OFFLOAD` — never silently degrade quality or drop steps.
4. **Transparent Economics:** Every throughput figure is paired with **Cost per 1,000 Images (`$/1k`)** using exact, date-stamped cloud hourly pricing.
5. **Honest Trade-Offs:** Explicitly state **where the cheaper GPU (H100) is still optimal** (e.g., low-concurrency `batch=1`) AND **where the flagship GPU (B300, 288 GB HBM3e) dominates** (high-batch throughput & 4MP high-res generation). Honesty earns enterprise trust and repeat contracts.

---

## 2. Environment & Provenance Lock (Logged Automatically)

Before running a single measured pass, `b300-bench.py` records and exports the full hardware/software fingerprint into `results-<tag>.json`:

| Field | Required Proof |
|---|---|
| **GPU & Driver** | `nvidia-smi --query-gpu=name,memory.total,driver_version` |
| **Compute Stack** | `torch.__version__`, `torch.version.cuda`, `TORCH_CUDA_ARCH_LIST` (`10.0;10.3` for B300 `sm_103`) |
| **Engine Commit** | `git rev-parse HEAD` inside `/workspace/ComfyUI` |
| **Model Provenance** | Exact filenames + **SHA-256 hashes** of diffusion model (`flux2_dev_fp8mixed.safetensors`), text encoder (`mistral_3_small_flux2_fp8.safetensors`), and VAE (`flux2-vae.safetensors`) |
| **Pricing Lock** | Exact RunPod Secure Cloud hourly rate (`$9.29/hr` B300 SXM6 288 GB vs. `$4.39/hr` H100 SXM 80 GB) + UTC date |

---

## 3. Execution Phases (MLPerf-Aligned)

1. **Pre-Flight Node Verification:** Query ComfyUI `/object_info/{node}` for all 13 required FLUX.2 nodes (`UNETLoader`, `CLIPLoader`, `FluxGuidance`, `BasicGuider`, `RandomNoise`, `EmptyFlux2LatentImage`, `Flux2Scheduler`, `KSamplerSelect`, `SamplerCustomAdvanced`, `VAELoader`, `VAEDecode`, `SaveImage`). Abort immediately if any node is missing.
2. **Phase 1 — Cold Warmup (Recorded Separately, Excluded From Steady-State):**
   - Execute 1 full `1024×1024, batch=1, seed=42` pass.
   - Records `cold_start_s` (checkpoint load, CUDA context init, kernel JIT). Never mixed into steady-state averages.
3. **Phase 2 — Cache Hygiene Between Sweeps:**
   - Call `POST /free` (`{"unload_models": false, "free_memory": true}`) + `1.5s` settle before each sweep point so prior batch allocations do not skew VRAM peaks.
4. **Phase 3 — Steady-State Measured Sweeps (`flux2-batch-preset.json`):**
   - **Track A — `1024×1024` Batch Scaling:** `batch = 1, 2, 4, 8, 16` (`N = 3` repeats each, seeds `42, 43, 44`) on **both** H100 and B300, plus `batch = 32` (`N = 2`) to prove B300 288 GB headroom.
   - **Track B — `2048×2048` (4MP) VRAM Cliff Stress Test:** `batch = 1, 2` (`N = 3`) and `batch = 4` (`N = 2`) on **both** H100 and B300 to demonstrate where 80 GB HBM3 hits OOM while 288 GB HBM3e scales cleanly.
5. **Phase 4 — Clean OOM Handling:**
   - If a sweep point triggers `OutOfMemoryError` / `CUDA out of memory`, record `status = "OOM"` with exact `peak_vram_gb`, call `POST /free` (`unload_models: true, free_memory: true`), pause `2.0s`, and continue cleanly without crashing the runner.

---

## 4. Mandatory Metrics & Economic Formulas

Every sweep point logs:
- **Latency (Batch & Per-Image):** `p50_batch_s` (median), `p95_batch_s`, `mean_batch_s`, `min_batch_s`, `max_batch_s`, and `sec_per_image = p50_batch_s / batch_size`.
- **Throughput:**
  $$\text{Images/sec} = \frac{\text{batch\_size}}{\text{p50\_batch\_s}}, \qquad \text{Images/hr} = \text{Images/sec} \times 3600$$
- **Cost per 1,000 Images (Using `p50` Steady-State Throughput):**
  $$\text{Cost per 1,000 Images} = \left( \frac{\text{Hourly Rate (USD)}}{\text{Images/hr}} \right) \times 1000$$
- **Hardware Telemetry (`0.25s` polling via `nvidia-smi`):** `peak_vram_gb`, `peak_vram_pct`, `avg_gpu_util_pct`, `peak_gpu_util_pct`, `avg_power_w`, `peak_power_w`.

---

## 5. Visual Fidelity Parity Verification

- On every GPU, **Run 0 uses fixed `seed = 42`** with the exact same prompt (`flux2-batch-preset.json`).
- Save `b300_single_1024_b1_seed42.png` and `h100_single_1024_b1_seed42.png` (plus 4MP `seed=42` outputs) into the public GitHub repo under `samples/` so any reader can verify identical visual quality side-by-side.

---

## 6. Reproducible Deliverable Checklist (Before Publishing)

- [ ] `BENCHMARK-PROTOCOL.md` committed to public GitHub repo
- [ ] `b300-setup.sh`, `b300-bench.py`, and `flux2-batch-preset.json` committed
- [ ] Raw `results-b300.json`, `results-b300.csv`, `results-h100.json`, `results-h100.csv` committed
- [ ] Side-by-side `seed=42` output PNGs (`samples/`) committed
- [ ] Clean benchmark charts (`throughput`, `peak VRAM`, `$/1,000 images`) generated from raw JSON
- [ ] Tracked RunPod Deploy button embedded at the top of `README.md` and in LinkedIn First Comment
- [ ] Both RunPod pods **terminated immediately** after pulling artifacts (`0` lingering spend)
- [ ] RunPod API key rotated post-benchmark (`OPSEC` rule from `BR-20261206-001`)
