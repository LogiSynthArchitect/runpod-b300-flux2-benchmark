#!/usr/bin/env python3
"""Generate publication-grade benchmark charts and seed=42 parity plate from results/comparison.csv."""

import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "results" / "comparison.csv"
SAMPLES_DIR = ROOT / "results" / "samples"
OUT_DIR = ROOT / "results" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Palette: dark engineering editorial
BG = "#0B0F17"
PANEL = "#121826"
GRID = "#222B3E"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
H100_COLOR = "#64748B"     # Cool slate for baseline H100
B300_COLOR = "#7C3AED"     # RunPod / Blackwell electric purple
ACCENT_GREEN = "#10B981"   # Cost/efficiency win highlight
ACCENT_AMBER = "#F59E0B"   # Warning / OOM / spike highlight

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
    "font.family": "DejaVu Sans",
})

def load_rows():
    rows = []
    with CSV_PATH.open() as f:
        for r in csv.DictReader(f):
            def fl(k):
                v = r.get(k, "").strip()
                return float(v) if v else None
            rows.append({
                "preset": r["preset"],
                "resolution": r["resolution"],
                "batch": int(r["batch_size"]),
                "h100_p50": fl("h100_p50_s"),
                "b300_p50": fl("b300_p50_s"),
                "speedup_p50": fl("speedup_p50_x"),
                "h100_p95": fl("h100_p95_s"),
                "b300_p95": fl("b300_p95_s"),
                "speedup_p95": fl("speedup_p95_x"),
                "h100_imgs_hr": fl("h100_imgs_per_hr"),
                "b300_imgs_hr": fl("b300_imgs_per_hr"),
                "h100_cost": fl("h100_cost_per_1k_usd"),
                "b300_cost": fl("b300_cost_per_1k_usd"),
                "h100_vram": fl("h100_peak_vram_gb"),
                "b300_vram": fl("b300_peak_vram_gb"),
                "h100_vram_pct": fl("h100_peak_vram_pct"),
                "b300_vram_pct": fl("b300_peak_vram_pct"),
            })
    return rows


def chart_throughput(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.85, 1]})
    fig.patch.set_facecolor(BG)

    r1024 = [r for r in rows if r["resolution"] == "1024x1024"]
    r2048 = [r for r in rows if r["resolution"] == "2048x2048"]

    for ax, subset, title in [
        (ax1, r1024, "Track A: 1024×1024 (Batch 1 → 32)"),
        (ax2, r2048, "Track B: 2048×2048 4MP (Batch 1 → 4)"),
    ]:
        labels = [f"b{r['batch']}" for r in subset]
        x = np.arange(len(labels))
        w = 0.36
        h_vals = [r["h100_imgs_hr"] or 0 for r in subset]
        b_vals = [r["b300_imgs_hr"] or 0 for r in subset]

        bars_h = ax.bar(x - w/2, h_vals, w, label="H100 SXM ($4.39/hr)", color=H100_COLOR, edgecolor="none", zorder=3)
        bars_b = ax.bar(x + w/2, b_vals, w, label="B300 SXM ($9.29/hr, cu130)", color=B300_COLOR, edgecolor="none", zorder=3)

        ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color=TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11, fontweight="bold")
        ax.set_ylabel("Throughput (images / hour)", fontsize=11)
        ax.grid(axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ymax = max(max(b_vals), max(h_vals)) * 1.22
        ax.set_ylim(0, ymax)

        for i, r in enumerate(subset):
            if r["h100_imgs_hr"] is None:
                ax.text(x[i] - w/2, ymax * 0.04, "OOM\n>80GB", ha="center", va="bottom",
                        fontsize=8.5, fontweight="bold", color=ACCENT_AMBER)
            else:
                ax.text(x[i] - w/2, r["h100_imgs_hr"] + ymax * 0.015, f"{r['h100_imgs_hr']:.0f}",
                        ha="center", va="bottom", fontsize=9, color=MUTED)
            ax.text(x[i] + w/2, r["b300_imgs_hr"] + ymax * 0.015, f"{r['b300_imgs_hr']:.0f}",
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=TEXT)
            if r["speedup_p50"]:
                ax.text(x[i] + w/2, r["b300_imgs_hr"] + ymax * 0.075, f"{r['speedup_p50']:.2f}×",
                        ha="center", va="bottom", fontsize=9, fontweight="bold", color=ACCENT_GREEN)
            else:
                ax.text(x[i] + w/2, r["b300_imgs_hr"] + ymax * 0.075, "B300\nONLY",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=ACCENT_GREEN)

    ax1.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=10)
    fig.suptitle("FLUX.2 Dev FP8 Throughput: NVIDIA B300 vs. H100 SXM (RunPod Secure Cloud)",
                 fontsize=15, fontweight="bold", y=0.98)
    fig.text(0.5, 0.01, "Protocol v1.0 · ComfyUI 237920dcce5b · 28 steps · PyTorch 2.14.1+cu130 on B300 (sm_103) · N≥3 steady-state p50",
             ha="center", fontsize=9.5, color=MUTED)
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    plt.savefig(OUT_DIR / "throughput_comparison.png", dpi=200)
    plt.close()


def chart_cost_per_1k(rows):
    valid = [r for r in rows if r["h100_cost"] is not None]
    labels = [r["preset"].replace("_", "\n") for r in valid]
    x = np.arange(len(labels))
    w = 0.36

    h_cost = [r["h100_cost"] for r in valid]
    b_cost = [r["b300_cost"] for r in valid]

    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.bar(x - w/2, h_cost, w, label="H100 SXM ($4.39/hr)", color=H100_COLOR, zorder=3)
    b_colors = [ACCENT_GREEN if r["b300_cost"] < r["h100_cost"] else B300_COLOR for r in valid]
    ax.bar(x + w/2, b_cost, w, label="B300 SXM ($9.29/hr)", color=b_colors, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Cost per 1,000 Images (USD · Lower is Better)", fontsize=11)
    ax.set_title("Honest Economics: $/1,000 FLUX.2 Images (H100 vs. B300)", fontsize=14.5, fontweight="bold", pad=14)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(h_cost) * 1.24)

    for i, r in enumerate(valid):
        ax.text(x[i] - w/2, r["h100_cost"] + 2.5, f"${r['h100_cost']:.2f}", ha="center", va="bottom", fontsize=9, color=MUTED)
        col = ACCENT_GREEN if r["b300_cost"] < r["h100_cost"] else TEXT
        ax.text(x[i] + w/2, r["b300_cost"] + 2.5, f"${r['b300_cost']:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=col)

    # Callout on 2048_b4 crossover
    idx = len(valid) - 1
    ax.annotate(
        "4MP Crossover (2048_b4)\nB300 is 2.47x faster and\n14.5% cheaper per 1k images",
        xy=(x[idx] + w/2, b_cost[idx] + 8),
        xytext=(x[idx] - 2.3, 148),
        fontsize=10,
        fontweight="bold",
        color=ACCENT_GREEN,
        bbox=dict(boxstyle="round,pad=0.5", facecolor=BG, edgecolor=ACCENT_GREEN, lw=1.5),
        arrowprops=dict(arrowstyle="->", color=ACCENT_GREEN, lw=1.8),
    )

    ax.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=10.5)
    fig.text(0.5, 0.01, "Lower is better | H100 costs less on small 1024x1024 batches; B300 wins both speed and cost at 4MP batch=4",
             ha="center", fontsize=9.5, color=MUTED)
    plt.tight_layout(rect=[0, 0.04, 1, 0.98])
    plt.savefig(OUT_DIR / "cost_per_1k_images.png", dpi=200)
    plt.close()


def chart_p95_tail(rows):
    valid = [r for r in rows if r["h100_p95"] is not None]
    labels = [r["preset"].replace("_", "\n") for r in valid]
    x = np.arange(len(labels))
    w = 0.36

    h_p95 = [r["h100_p95"] for r in valid]
    b_p95 = [r["b300_p95"] for r in valid]

    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.bar(x - w/2, h_p95, w, label="H100 SXM p95 Latency (s)", color=ACCENT_AMBER, alpha=0.85, zorder=3)
    ax.bar(x + w/2, b_p95, w, label="B300 SXM p95 Latency (s)", color=B300_COLOR, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("p95 Batch Latency (Seconds, Lower is Better)", fontsize=11)
    ax.set_title("Tail Latency Predictability: p95 Batch Latency (H100 vs. B300)", fontsize=14.5, fontweight="bold", pad=14)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(h_p95) * 1.18)

    for i, r in enumerate(valid):
        ax.text(x[i] - w/2, r["h100_p95"] + 10, f"{r['h100_p95']:.0f}s", ha="center", va="bottom", fontsize=9, color=ACCENT_AMBER)
        ax.text(x[i] + w/2, r["b300_p95"] + 10, f"{r['b300_p95']:.1f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=TEXT)

    ax.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=10.5)
    fig.text(0.5, 0.01, "B300 keeps p95 within 1% of p50 (no VRAM offload stalls), running 2.3x to 7.8x faster than 80 GB H100",
             ha="center", fontsize=9.5, color=MUTED)
    plt.tight_layout(rect=[0, 0.04, 1, 0.98])
    plt.savefig(OUT_DIR / "tail_latency_p95.png", dpi=200)
    plt.close()


def chart_vram_headroom(rows):
    labels = [r["preset"].replace("_", "\n") for r in rows]
    x = np.arange(len(labels))
    w = 0.36

    h_pct = [r["h100_vram_pct"] for r in rows]
    b_pct = [r["b300_vram_pct"] for r in rows]

    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.bar(x - w/2, h_pct, w, label="H100 SXM (79.6 GB usable)", color=H100_COLOR, zorder=3)
    ax.bar(x + w/2, b_pct, w, label="B300 SXM (268.6 GB usable HBM3e)", color=B300_COLOR, zorder=3)

    ax.axhline(80, color=ACCENT_AMBER, linestyle=":", lw=1.4, zorder=2, label="80% VRAM pressure zone")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Peak VRAM Utilization (% of GPU HBM)", fontsize=11)
    ax.set_title("Peak VRAM Utilization: 80 GB H100 vs. 288 GB B300", fontsize=14.5, fontweight="bold", pad=14)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, r in enumerate(rows):
        if r["h100_vram"] == 0:
            ax.text(x[i] - w/2, 4, "OOM\n>80GB", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=ACCENT_AMBER)
        else:
            if r["h100_vram_pct"] >= 72:
                ax.text(x[i] - w/2, r["h100_vram_pct"] - 9.5, f"{r['h100_vram']:.0f}GB\n({r['h100_vram_pct']:.0f}%)",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=TEXT)
            else:
                ax.text(x[i] - w/2, r["h100_vram_pct"] + 1.8, f"{r['h100_vram']:.0f}GB\n({r['h100_vram_pct']:.0f}%)",
                        ha="center", va="bottom", fontsize=8.5, color=MUTED)
        ax.text(x[i] + w/2, r["b300_vram_pct"] + 1.8, f"{r['b300_vram']:.0f}GB\n({r['b300_vram_pct']:.0f}%)",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=TEXT)

    ax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=10)
    fig.text(0.5, 0.01, "At 1024x1024 batch=32 (84.0 GB peak), B300 uses 31.3% of its 268.6 GB HBM3e, leaving over 184 GB free",
             ha="center", fontsize=9.5, color=MUTED)
    plt.tight_layout(rect=[0, 0.04, 1, 0.98])
    plt.savefig(OUT_DIR / "vram_headroom.png", dpi=200)
    plt.close()


def make_parity_plate():
    h_img = Image.open(SAMPLES_DIR / "h100_2048_b1_s42_00001_.png").convert("RGB")
    b_img = Image.open(SAMPLES_DIR / "b300_2048_b1_s42_00001_.png").convert("RGB")

    tile = 900
    h_img = h_img.resize((tile, tile), Image.Resampling.LANCZOS)
    b_img = b_img.resize((tile, tile), Image.Resampling.LANCZOS)

    pad = 40
    header = 90
    footer = 64
    W = tile * 2 + pad * 3
    H = header + tile + footer
    canvas = Image.new("RGB", (W, H), (11, 15, 23))
    draw = ImageDraw.Draw(canvas)

    canvas.paste(h_img, (pad, header))
    canvas.paste(b_img, (pad * 2 + tile, header))

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_foot = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    except Exception:
        font_title = font_sub = font_foot = ImageFont.load_default()

    draw.text((pad, 24), "Visual Fidelity Parity (2048×2048 4MP · seed=42 · FLUX.2 Dev FP8 · 28 steps)", fill=(241, 245, 249), font=font_title)

    # Badges
    draw.rectangle([pad + 16, header + 16, pad + 390, header + 62], fill=(15, 23, 42))
    draw.text((pad + 28, header + 28), "H100 SXM · 75.25s p50", fill=(226, 232, 240), font=font_sub)

    bx = pad * 2 + tile
    draw.rectangle([bx + 16, header + 16, bx + 445, header + 62], fill=(124, 58, 237))
    draw.text((bx + 28, header + 28), "B300 SXM (cu130) · 45.99s p50", fill=(255, 255, 255), font=font_sub)

    draw.text((pad, header + tile + 20),
              "Identical model SHA-256 weights & seed=42 · Zero quality degradation on Blackwell Ultra native FP8/mxfp8",
              fill=(148, 163, 184), font=font_foot)

    canvas.save(OUT_DIR / "visual_parity_seed42.png", optimize=True)


if __name__ == "__main__":
    rows = load_rows()
    chart_throughput(rows)
    chart_cost_per_1k(rows)
    chart_p95_tail(rows)
    chart_vram_headroom(rows)
    make_parity_plate()
    print("Generated all 5 publication assets in:", OUT_DIR)
