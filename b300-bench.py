#!/usr/bin/env python3
"""MLPerf-Aligned Reproducible FLUX.2 Benchmark Runner (Sovereign Forge Protocol v1.0).

Measures:
- Separate cold warmup (excluded from steady-state stats)
- Steady-state p50 (median), p95, mean, min, max batch latency (N>=3)
- Throughput (images/sec, images/hr) & Cost per 1,000 images ($/1k)
- Continuous 0.25s nvidia-smi telemetry: Peak VRAM (GB & %), GPU Util (%), Power (W)
- Full provenance lock: ComfyUI commit, PyTorch/CUDA versions, model SHA-256 hashes
- Clean OOM detection & recovery without crashing remaining sweeps
Exports machine-readable JSON + CSV + Markdown summary table.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import threading
import time
import urllib.request


def api_json(url: str, payload: dict | None = None, timeout: int = 30) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_gpu_info() -> dict:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    name, mem_mb, driver = [p.strip() for p in out.split(",")]
    return {"gpu_name": name, "vram_total_gb": round(float(mem_mb) / 1024.0, 1), "driver": driver}


def get_software_provenance(comfy_dir: Path, preset: dict) -> dict:
    prov: dict = {"comfyui_commit": "unknown", "pytorch_version": "unknown", "cuda_version": "unknown", "model_sha256": {}}
    try:
        prov["comfyui_commit"] = subprocess.check_output(
            ["git", "-C", str(comfy_dir), "rev-parse", "--short=12", "HEAD"], text=True
        ).strip()
    except Exception:
        pass
    try:
        import torch  # type: ignore
        prov["pytorch_version"] = str(torch.__version__)
        prov["cuda_version"] = str(torch.version.cuda)
    except Exception:
        pass

    model_dirs = {
        "diffusion_model": comfy_dir / "models" / "diffusion_models" / preset["models"]["diffusion_model"],
        "clip": comfy_dir / "models" / "text_encoders" / preset["models"]["clip"],
        "vae": comfy_dir / "models" / "vae" / preset["models"]["vae"],
    }
    for key, p in model_dirs.items():
        if p.is_file():
            # Fast reproducible fingerprint: size + SHA-256 of first & last 16 MB
            h = hashlib.sha256()
            sz = p.stat().st_size
            h.update(str(sz).encode())
            with p.open("rb") as fh:
                h.update(fh.read(16 * 1024 * 1024))
                if sz > 32 * 1024 * 1024:
                    fh.seek(sz - 16 * 1024 * 1024)
                    h.update(fh.read(16 * 1024 * 1024))
            prov["model_sha256"][key] = {"file": p.name, "size_bytes": sz, "fingerprint_sha256": h.hexdigest()[:16]}
    return prov


class GpuTelemetryMonitor:
    """Polls nvidia-smi every 0.25s for VRAM peak, GPU utilization, and board power draw."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.peak_mb = 0.0
        self.utils: list[float] = []
        self.powers: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip().splitlines()[0]
                parts = [x.strip() for x in out.split(",")]
                used = float(parts[0])
                if used > self.peak_mb:
                    self.peak_mb = used
                if len(parts) > 1 and parts[1] not in ("N/A", "[N/A]", ""):
                    self.utils.append(float(parts[1]))
                if len(parts) > 2 and parts[2] not in ("N/A", "[N/A]", ""):
                    self.powers.append(float(parts[2]))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def summary(self, total_vram_gb: float) -> dict:
        peak_gb = round(self.peak_mb / 1024.0, 2)
        return {
            "peak_vram_gb": peak_gb,
            "peak_vram_pct": round((peak_gb / total_vram_gb) * 100.0, 1) if total_vram_gb > 0 else 0.0,
            "avg_gpu_util_pct": round(sum(self.utils) / len(self.utils), 1) if self.utils else None,
            "peak_gpu_util_pct": round(max(self.utils), 1) if self.utils else None,
            "avg_power_w": round(sum(self.powers) / len(self.powers), 1) if self.powers else None,
            "peak_power_w": round(max(self.powers), 1) if self.powers else None,
        }

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        self._thread.join(timeout=2.0)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(xs[int(k)], 3)
    return round(xs[f] * (c - k) + xs[c] * (k - f), 3)


def verify_comfy_nodes(comfy_url: str) -> None:
    required = [
        "UNETLoader", "CLIPLoader", "CLIPTextEncode", "FluxGuidance",
        "BasicGuider", "RandomNoise", "EmptyFlux2LatentImage",
        "Flux2Scheduler", "KSamplerSelect", "SamplerCustomAdvanced",
        "VAELoader", "VAEDecode", "SaveImage",
    ]
    missing = []
    for node in required:
        try:
            info = api_json(f"{comfy_url}/object_info/{node}", timeout=15)
            if node not in info:
                missing.append(node)
        except Exception:
            missing.append(node)
    if missing:
        raise RuntimeError(f"ComfyUI missing required FLUX.2 nodes: {missing}")


def free_vram_cache(comfy_url: str, unload_models: bool = False) -> None:
    try:
        api_json(f"{comfy_url}/free", {"unload_models": unload_models, "free_memory": True}, timeout=20)
        time.sleep(2.0 if unload_models else 1.5)
    except Exception:
        pass


def classify_error(err_text: str) -> str:
    low = err_text.lower()
    if any(k in low for k in ("out of memory", "outofmemoryerror", "cuda error: out of memory", "allocation on device")):
        return "OOM"
    return "error"


def build_workflow(preset: dict, width: int, height: int, batch_size: int, seed: int, prefix: str) -> dict:
    m = preset["models"]
    g = preset["generation"]
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": m["diffusion_model"], "weight_dtype": m.get("weight_dtype", "default")}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": m["clip"], "type": m["clip_type"]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": g["positive_prompt"], "clip": ["2", 0]}},
        "4": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["3", 0], "guidance": g["guidance"]}},
        "5": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["4", 0]}},
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "7": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": batch_size}},
        "8": {"class_type": "Flux2Scheduler", "inputs": {"steps": g["steps"], "width": width, "height": height}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": g["sampler_name"]}},
        "10": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["6", 0],
                "guider": ["5", 0],
                "sampler": ["9", 0],
                "sigmas": ["8", 0],
                "latent_image": ["7", 0],
            },
        },
        "11": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["11", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["12", 0]}},
    }


def run_job(comfy_url: str, workflow: dict, total_vram_gb: float, timeout_s: int = 900) -> dict:
    t0 = time.perf_counter()
    with GpuTelemetryMonitor() as mon:
        res = api_json(f"{comfy_url}/prompt", {"prompt": workflow})
        if "error" in res:
            err = str(res["error"])[:300]
            return {"status": classify_error(err), "error": err, "elapsed_s": 0.0, **mon.summary(total_vram_gb)}
        pid = res["prompt_id"]
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            hist = api_json(f"{comfy_url}/history/{pid}")
            if pid in hist:
                entry = hist[pid]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    err = json.dumps(st.get("messages", []))[:400]
                    return {
                        "status": classify_error(err),
                        "error": err,
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                        **mon.summary(total_vram_gb),
                    }
                imgs = []
                for out_node in entry.get("outputs", {}).values():
                    if isinstance(out_node, dict) and out_node.get("images"):
                        imgs.extend(out_node["images"])
                if imgs:
                    return {
                        "status": "ok",
                        "prompt_id": pid,
                        "images_count": len(imgs),
                        "sample_files": [im.get("filename", "") for im in imgs[:2]],
                        "elapsed_s": round(time.perf_counter() - t0, 3),
                        **mon.summary(total_vram_gb),
                    }
            time.sleep(0.25)
    return {"status": "timeout", "error": f"Timed out after {timeout_s}s", "elapsed_s": timeout_s, **mon.summary(total_vram_gb)}


def summarize_sweep(
    gpu_info: dict,
    hourly_rate: float,
    sw: dict,
    runs: list[dict],
) -> dict:
    b = sw["batch_size"]
    ok_runs = [r for r in runs if r["status"] == "ok"]
    if ok_runs:
        latencies = [r["elapsed_s"] for r in ok_runs]
        p50_batch = round(statistics.median(latencies), 3)
        p95_batch = percentile(latencies, 95)
        mean_batch = round(sum(latencies) / len(latencies), 3)
        sec_per_img = round(p50_batch / b, 3)
        imgs_per_sec = round(b / p50_batch, 4) if p50_batch > 0 else 0.0
        imgs_per_hr = round(imgs_per_sec * 3600.0, 1)
        cost_per_1k = round((hourly_rate / imgs_per_hr) * 1000.0, 2) if imgs_per_hr > 0 else None
        peak_vram = max(r["peak_vram_gb"] for r in ok_runs)
        peak_vram_pct = max(r["peak_vram_pct"] for r in ok_runs)
        utils = [r["avg_gpu_util_pct"] for r in ok_runs if r.get("avg_gpu_util_pct") is not None]
        powers = [r["avg_power_w"] for r in ok_runs if r.get("avg_power_w") is not None]
        avg_util = round(sum(utils) / len(utils), 1) if utils else None
        avg_power = round(sum(powers) / len(powers), 1) if powers else None
        status = "ok"
        err = ""
    else:
        p50_batch = p95_batch = mean_batch = sec_per_img = imgs_per_sec = imgs_per_hr = cost_per_1k = None
        avg_util = avg_power = None
        peak_vram = max((r.get("peak_vram_gb", 0.0) for r in runs), default=0.0)
        peak_vram_pct = max((r.get("peak_vram_pct", 0.0) for r in runs), default=0.0)
        status = runs[-1]["status"] if runs else "error"
        err = runs[-1].get("error", "") if runs else ""

    return {
        "gpu": gpu_info["gpu_name"],
        "hourly_rate_usd": hourly_rate,
        "track": sw.get("track", "default"),
        "label": sw["label"],
        "resolution": f"{sw['width']}x{sw['height']}",
        "batch_size": b,
        "n_ok": len(ok_runs),
        "n_target": sw["repeats"],
        "status": status,
        "p50_batch_s": p50_batch,
        "p95_batch_s": p95_batch,
        "mean_batch_s": mean_batch,
        "sec_per_image": sec_per_img,
        "images_per_sec": imgs_per_sec,
        "images_per_hour": imgs_per_hr,
        "cost_per_1k_images_usd": cost_per_1k,
        "peak_vram_gb": peak_vram,
        "peak_vram_pct": peak_vram_pct,
        "avg_gpu_util_pct": avg_util,
        "avg_power_w": avg_power,
        "error": err,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MLPerf-aligned FLUX.2 benchmark against ComfyUI.")
    parser.add_argument("--preset", type=str, default="flux2-batch-preset.json")
    parser.add_argument("--comfy-url", type=str, default="http://127.0.0.1:8188")
    parser.add_argument("--comfy-dir", type=str, default="/workspace/ComfyUI")
    parser.add_argument("--hourly-rate", type=float, required=True, help="RunPod Secure Cloud $/hr (e.g. 9.29 B300, 4.39 H100)")
    parser.add_argument("--tag", type=str, default="gpu", help="Output filename tag (e.g. b300 or h100)")
    parser.add_argument("--out-dir", type=str, default="/workspace/bench-results")
    args = parser.parse_args()

    preset = json.loads(Path(args.preset).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_info = get_gpu_info()
    provenance = get_software_provenance(Path(args.comfy_dir), preset)
    total_vram = gpu_info["vram_total_gb"]

    print(f"=== PROTOCOL v1.0 BENCHMARK START: {gpu_info['gpu_name']} ({total_vram} GB) @ ${args.hourly_rate:.2f}/hr ===", flush=True)
    verify_comfy_nodes(args.comfy_url)
    print("ComfyUI FLUX.2 node check: PASS", flush=True)

    # Phase 1: Cold Warmup (excluded from steady-state; uses distinct seed=1 to prevent ComfyUI cache hit on Run 0 seed=42)
    print("Phase 1 — Cold warmup (1024x1024, batch=1, seed=1)...", flush=True)
    warm_wf = build_workflow(preset, 1024, 1024, 1, 1, f"warmup_{args.tag}")
    warmup = run_job(args.comfy_url, warm_wf, total_vram)
    print(f"Warmup complete: {warmup}", flush=True)

    rows = []
    raw_runs_log = {}
    for sw in preset["sweeps"]:
        label = sw["label"]
        min_vram = sw.get("min_vram_gb")
        if min_vram and total_vram < min_vram:
            print(f"Skipping {label}: requires >= {min_vram} GB VRAM (device has {total_vram} GB)", flush=True)
            rows.append(summarize_sweep(gpu_info, args.hourly_rate, sw, [{"status": "SKIPPED_VRAM", "error": f"Requires >={min_vram}GB VRAM", "peak_vram_gb": 0.0, "peak_vram_pct": 0.0}]))
            continue

        # Keep loaded models resident in HBM (only call /free on OOM) to avoid NFS reload stalls
        w, h, b, reps = sw["width"], sw["height"], sw["batch_size"], sw["repeats"]
        runs = []
        for r_idx in range(reps):
            # Fixed seed=42 on Run 0 for apples-to-apples visual parity across GPUs
            seed = preset["generation"]["seed"] + r_idx
            wf = build_workflow(preset, w, h, b, seed, f"{args.tag}_{label}_s{seed}")
            print(f"Running {label} ({w}x{h}, batch={b}, run {r_idx + 1}/{reps}, seed={seed})...", flush=True)
            res = run_job(args.comfy_url, wf, total_vram)
            print(f"  -> {res}", flush=True)
            runs.append(res)
            if res["status"] != "ok":
                if res["status"] == "OOM":
                    print(f"  !! Clean OOM recorded on {label}; unloading & resetting VRAM...", flush=True)
                    free_vram_cache(args.comfy_url, unload_models=True)
                break
        raw_runs_log[label] = runs
        rows.append(summarize_sweep(gpu_info, args.hourly_rate, sw, runs))

    payload = {
        "protocol": "Sovereign Forge GPU Inference Benchmark Protocol v1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gpu_info": gpu_info,
        "provenance": provenance,
        "hourly_rate_usd": args.hourly_rate,
        "preset_name": preset["preset_name"],
        "warmup": warmup,
        "results": rows,
        "raw_runs": raw_runs_log,
    }
    json_path = out_dir / f"results-{args.tag}.json"
    csv_path = out_dir / f"results-{args.tag}.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n| Track | Preset | Res | Batch | Status | p50 Batch (s) | p95 (s) | Sec/Img | Imgs/Hr | $/1k Imgs | Peak VRAM | Util | Power |", flush=True)
    print("|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for r in rows:
        print(
            f"| {r['track']} | {r['label']} | {r['resolution']} | {r['batch_size']} | {r['status']} | "
            f"{r['p50_batch_s']} | {r['p95_batch_s']} | {r['sec_per_image']} | {r['images_per_hour']} | "
            f"${r['cost_per_1k_images_usd']} | {r['peak_vram_gb']} GB ({r['peak_vram_pct']}%) | "
            f"{r['avg_gpu_util_pct']}% | {r['avg_power_w']} W |",
            flush=True,
        )
    print(f"\nSaved: {json_path} and {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
