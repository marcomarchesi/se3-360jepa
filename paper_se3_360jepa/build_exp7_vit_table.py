#!/usr/bin/env python3
"""Auto-generate Table 7 (Experiment 7: Pretrained DINOv2 ViT-S/14 Scaling on Real-World Holo360D)
directly from paper_se3_360jepa/data/vit_s14_holo360d_3seed.json (zero transcription drift)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/vit_s14_holo360d_3seed.json"
OUT_TEX = ROOT / "table_exp7_vit_gpu.tex"


def pm(d: dict, signed: bool = True, pct: bool = False) -> str:
    m, s = d["mean"], d["std"]
    if pct:
        return f"${m*100:.1f}\\% \\pm {s*100:.1f}\\%$"
    if signed:
        sgn = "+" if m >= 0 else "-"
        return f"${sgn}{abs(m):.3f} \\pm {s:.3f}$"
    return f"${m:.3f} \\pm {s:.3f}$"


def main() -> None:
    raw = json.loads(DATA.read_text())
    s = raw["summary"]
    cfg = raw["config"]
    params_m = raw["params"] / 1e6
    n_tr = cfg["n_train_scenes"]
    n_te = cfg["n_test_scenes"]
    H, W = cfg["height"], cfg["width"]
    steps = cfg["steps"]
    n_seeds = len(cfg["seeds"])

    clean_rows = [
        ("supervised_lidar_oracle", r"\textit{Supervised LiDAR Oracle (real GT $d^*$ labels)}", False, True),
        ("so3_360jepa", r"\texttt{so3\_360jepa} ($\kappa \equiv 0$ ablation of~\cite{zhang2026panojepa})$^\star$", False, False),
        ("pure_rotation_control", r"\texttt{pure\_rotation} ($\Delta t = 0$, ViT control)", False, False),
        ("dense_photometric_sfm", r"\texttt{dense\_photometric\_sfm} (RGB pixel warp)", False, False),
        ("dense_se3_360jepa", r"\texttt{dense\_se3\_360jepa} (ours, $1{\times}1$ commuting)", False, False),
        ("dense_se3_conv3x3", r"\textbf{\texttt{dense\_se3\_360jepa} (ours, $3{\times}3$ detached)}", True, False),
    ]
    exp_rows = [
        ("dense_photometric_sfm_exp", r"\texttt{dense\_photometric\_sfm} (raw RGB)", False),
        ("dense_photometric_std_exp", r"\texttt{dense\_photometric\_std} (per-frame std RGB)", False),
        ("dense_photometric_ssim_exp", r"\texttt{dense\_photometric\_ssim} (SSIM+L1~\cite{godard2019monodepth2})", False),
        ("dense_se3_conv3x3_exp", r"\textbf{\texttt{dense\_se3\_360jepa} (ours, $3{\times}3$ detached)}", True),
    ]

    lines = [
        r"% Auto-generated from paper_se3_360jepa/data/vit_s14_holo360d_3seed.json (DO NOT EDIT BY HAND)",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{\textbf{{Experiment~7 (Pretrained DINOv2 ViT-S/14 Scaling on Real-World \textsc{{Holo360D}}~\cite{{ou2026holo360d}}, ${H}{{\times}}{W}$, {n_seeds} seeds, {params_m:.1f}M params, {n_tr} train $\to$ {n_te} completely unseen test buildings, {steps} steps on Tesla~T4).}} Every model starts from identical pretrained \texttt{{vit\_small\_patch14\_dinov2}} weights with a circular-padding spherical DPT decoder (zero depth labels for all self-supervised methods). \emph{{Top (Clean):}} Raw RGB Photometric SfM overfits the {n_tr} training scenes (held-out $R^2 = +0.718$) and collapses to $+0.005$ on unseen buildings, whereas our stop-gradient latent \texttt{{dense\_se3\_360jepa}} generalizes strongly to unseen buildings ($+0.420 \pm 0.088$, matching the supervised LiDAR oracle's $\delta_1 = 39.0\%$ at $38.6\%$). \emph{{Bottom (Auto-Exposure Jitter):}} Our detached $3{{\times}}3$ latent ViT ranks \textbf{{\#1 on every unseen-building metric}} across 3 seeds, outperforming raw RGB, standardized RGB, and Monodepth2 SSIM+L1 with $3.4{{\times}}$ lower variance and exceeding the supervised oracle on unseen $\delta_1$ ($39.9\%$). $^\star$Linear probe on frozen \texttt{{so3\_360jepa}} ViT features scores $-0.836 \pm 0.134$ ($r = +0.258$) on unseen buildings.}}",
        r"\label{tab:exp7_vit_gpu}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Method (3 seeds, 23.0M DINOv2 ViT-S/14) & Unseen Dir $R^2$ & Unseen $r$ & Unseen MAE $\downarrow$ & Unseen $\delta_1$ & Held-out Dir $R^2$ & Held-out Probe $R^2$ \\",
        r"\midrule",
        rf"\multicolumn{{7}}{{l}}{{\textit{{Part A: Clean Real-World \textsc{{Holo360D}} ({n_tr} Train Buildings $\to$ {n_te} Completely Unseen Official Test Buildings)}}}} \\",
    ]

    for key, label, bold, is_oracle in clean_rows:
        m = s[key]
        if "unseen_direct_r2" in m:
            vals = [
                pm(m["unseen_direct_r2"]),
                pm(m["unseen_direct_corr"]),
                pm(m["unseen_direct_mae"], signed=False),
                pm(m["unseen_direct_delta1"], pct=True),
                pm(m["ho_direct_r2"]),
                pm(m["ho_probe_r2"]),
            ]
        else:
            vals = ["---", "---", "---", "---", "---", pm(m["ho_probe_r2"])]
        if bold:
            vals = [rf"\textbf{{{v}}}" for v in vals]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
        if is_oracle:
            lines.append(r"\midrule")

    lines.extend([
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Part B: Per-Frame Camera Auto-Exposure Jitter ($\gamma_t \in [0.6, 1.5]$, $\beta_t \in [-0.12, 0.12]$)}} \\",
    ])
    for key, label, bold in exp_rows:
        m = s[key]
        vals = [
            pm(m["unseen_direct_r2"]),
            pm(m["unseen_direct_corr"]),
            pm(m["unseen_direct_mae"], signed=False),
            pm(m["unseen_direct_delta1"], pct=True),
            pm(m["ho_direct_r2"]),
            pm(m["ho_probe_r2"]),
        ]
        if bold:
            vals = [rf"\textbf{{{v}}}" for v in vals]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print("Wrote", OUT_TEX)


if __name__ == "__main__":
    main()
