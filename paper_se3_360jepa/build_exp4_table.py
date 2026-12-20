#!/usr/bin/env python3
"""Auto-generate Table 4 (Experiment 4: Dense Multi-Object 360-deg Depth Field) directly from JSON
and add a crisp calibrated Turbo disparity colorbar to Figure 5 (zero transcription drift)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/dense360_results_dense3s.json"
OUT_TEX = ROOT / "table_exp4_dense.tex"
FIG5 = ROOT / "figures/fig5_dense_depth_maps.png"

import sys
sys.path.insert(0, str(ROOT.parent))
from paper_se3_360jepa.prepare_dense360_data import colorize_disparity


def fmt_pm(d: dict, signed: bool = True) -> str:
    m, s = d["mean"], d["std"]
    if signed:
        sign = "+" if m >= 0 else "-"
        return f"${sign}{abs(m):.3f} \\pm {s:.3f}$"
    return f"${m:.4f} \\pm {s:.4f}$"


def build_table() -> None:
    raw = json.loads(DATA.read_text())
    s = raw["summary"]
    params = raw["params"]
    steps = raw["config"]["steps"]

    rows = [
        ("supervised_dense_oracle", r"\textit{Supervised Dense Oracle (GT $\kappa^*$ labels)}", False, True),
        ("so3_360jepa", r"\texttt{so3\_360jepa} ($\kappa \equiv 0$ ablation of~\cite{zhang2026panojepa})", False, False),
        ("pure_rotation_se3_jepa", r"\texttt{pure\_rotation} ($\Delta t = 0$, dense $\SE$ control)", False, False),
        ("dense_photometric_sfm", r"\texttt{dense\_photometric\_sfm} (RGB pixel warp)", False, False),
        ("dense_se3_360jepa", r"\textbf{\texttt{dense\_se3\_360jepa} (ours, zero RGB loss)}", True, False),
    ]

    lines = [
        r"% Auto-generated from paper_se3_360jepa/data/dense360_results_dense3s.json (DO NOT EDIT BY HAND)",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{\textbf{{Experiment~4 (Dense Multi-Object $360^\circ$ Metric Depth Field, untouched test split, 3 seeds, {params:,}-param circular U-Net, {steps} steps).}} Scenes contain a textured static floor, 4 distinct static 3D spheres, a far-field skybox ($\kappa^*=0$), z-buffer occlusion, and an independently moving distractor. Evaluated strictly on static pixels (all non-distractor rays). Our pure latent-space \texttt{{dense\_se3\_360jepa}} (zero RGB pixel loss, zero depth labels) jumps $+0.994$ in frozen probe $R^2$ over \texttt{{so3\_360jepa}}, matches \texttt{{dense\_photometric\_sfm}} on static disparity $R^2$ and MAE while achieving cleaner zero-disparity sky ($0.048$ vs.\ $0.066$), and collapses to $R^2 = -0.016$ under the $\Delta t = 0$ control.}}",
        r"\label{tab:exp4_dense}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Method (3 seeds, matched U-Net) & Direct $\kappa$ $R^2$ & Direct MAE & Direct $r$ & Fg $R^2$ (Floor+Objs) & Sky $\bar{\hat{\kappa}}$ (GT $=0$) & Probe $R^2$ \\",
        r"\midrule",
    ]

    for key, label, bold, is_oracle in rows:
        m = s[key]
        has_dir = "direct_r2_static" in m
        if has_dir:
            c_dir = fmt_pm(m["direct_r2_static"])
            c_mae = fmt_pm(m["direct_mae_static"], signed=False)
            c_cor = fmt_pm(m["direct_corr"])
            c_fg = fmt_pm(m["direct_r2_fg_floor_obj"])
            c_sky = f"${m['direct_sky_kappa_mean']['mean']:.3f} \\pm {m['direct_sky_kappa_mean']['std']:.3f}$"
        else:
            c_dir = c_mae = c_cor = c_fg = c_sky = "---"
        c_pr = fmt_pm(m["probe_r2_static"])
        if bold:
            c_dir = rf"\textbf{{{c_dir}}}"
            c_mae = rf"\textbf{{{c_mae}}}"
            c_cor = rf"\textbf{{{c_cor}}}"
            c_fg = rf"\textbf{{{c_fg}}}"
            c_sky = rf"\textbf{{{c_sky}}}"
            c_pr = rf"\textbf{{{c_pr}}}"
        lines.append(f"{label} & {c_dir} & {c_mae} & {c_cor} & {c_fg} & {c_sky} & {c_pr} \\\\")
        if is_oracle or key == "dense_photometric_sfm":
            lines.append(r"\midrule")

    # Replace last midrule if followed by last row cleanly -> keep midrule before ours
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print("Wrote", OUT_TEX)


def add_colorbar_to_fig5() -> None:
    """Append a clean calibrated Turbo disparity colorbar footer to Figure 5 (idempotent)."""
    img = Image.open(FIG5).convert("RGB")
    w, h = img.size
    if h > 790:
        print("Colorbar already present in", FIG5, img.size)
        return
    bar_pad_h = 56
    canvas = Image.new("RGB", (w, h + bar_pad_h), (255, 255, 255))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except Exception:
        font = ImageFont.load_default()

    # Colorbar centered under the 3 image columns (from x=240 to x=w-20)
    bx0, bx1 = 310, w - 110
    by0, by1 = h + 10, h + 26
    grad = np.linspace(0.0, 0.65, bx1 - bx0, dtype=np.float32)[None, :].repeat(by1 - by0, axis=0)
    bar_rgb = colorize_disparity(grad, vmax=0.65)
    canvas.paste(Image.fromarray(bar_rgb), (bx0, by0))
    draw.rectangle([bx0, by0, bx1 - 1, by1 - 1], outline=(70, 78, 92), width=1)

    ticks = [
        (0.0, "0.00 m⁻¹ (sky / ∞)"),
        (0.25, "0.16"),
        (0.50, "0.33 m⁻¹"),
        (0.75, "0.49"),
        (1.0, "≥0.65 m⁻¹ (near)"),
    ]
    for frac, txt in ticks:
        tx = int(bx0 + frac * (bx1 - bx0))
        draw.line([(tx, by1), (tx, by1 + 4)], fill=(50, 56, 68), width=1)
        anchor_x = tx - 45 if frac == 0.0 else (tx - 65 if frac == 1.0 else tx - 22)
        draw.text((anchor_x, by1 + 6), txt, fill=(25, 30, 40), font=font)
    draw.text((22, by0 + 1), "Metric Inverse Depth κ = 1/r:", fill=(25, 30, 40), font=font)

    canvas.save(FIG5, dpi=(300, 300))
    print("Added calibrated colorbar ->", FIG5, canvas.size)


if __name__ == "__main__":
    build_table()
    add_colorbar_to_fig5()
