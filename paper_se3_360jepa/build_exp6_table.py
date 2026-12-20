#!/usr/bin/env python3
"""Auto-generate Table 6 (Experiment 6: Real-World Holo360D Multi-Scene Indoor+Outdoor Benchmark)
directly from paper_se3_360jepa/data/holo360d_results_holo3s_final.json and
paper_se3_360jepa/data/holo360d_results_holo3s_p1_fair.json (zero transcription drift)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_CORE = ROOT / "data/holo360d_results_holo3s_final.json"
DATA_FAIR = ROOT / "data/holo360d_results_holo3s_p1_fair.json"
OUT_TEX = ROOT / "table_exp6_holo360d.tex"


def pm(d: dict, signed: bool = True, pct: bool = False) -> str:
    m, s = d["mean"], d["std"]
    if pct:
        return f"${m*100:.1f}\\% \\pm {s*100:.1f}\\%$"
    if signed:
        sgn = "+" if m >= 0 else "-"
        return f"${sgn}{abs(m):.3f} \\pm {s:.3f}$"
    return f"${m:.3f} \\pm {s:.3f}$"


def main() -> None:
    raw = json.loads(DATA_CORE.read_text())
    raw_fair = json.loads(DATA_FAIR.read_text())
    s = {**raw["summary"], **raw_fair["summary"]}
    params = raw["params"]
    steps = raw["config"]["steps"]
    n_seeds = len(raw["config"]["seeds"])

    core_rows = [
        ("supervised_lidar_oracle", r"\textit{Supervised LiDAR Oracle (real GT $d^*$ labels)}", False, True),
        ("so3_360jepa", r"\texttt{so3\_360jepa} ($\kappa \equiv 0$ ablation of~\cite{zhang2026panojepa})", False, False),
        ("pure_rotation_control", r"\texttt{pure\_rotation} ($\Delta t = 0$, real $\SE$ control)", False, False),
        ("dense_photometric_sfm", r"\texttt{dense\_photometric\_sfm} (RGB pixel warp)", False, False),
        ("dense_se3_360jepa", r"\textbf{\texttt{dense\_se3\_360jepa} (ours, $1{\times}1$ latent)}", True, False),
    ]
    exp_rows = [
        ("dense_photometric_sfm_exp", r"\texttt{dense\_photometric\_sfm} (raw RGB)", False),
        ("dense_photometric_std_exp", r"\texttt{dense\_photometric\_std} (per-frame std RGB)", False),
        ("dense_photometric_ssim_exp", r"\texttt{dense\_photometric\_ssim} (SSIM+L1~\cite{godard2019monodepth2})$^\dagger$", False),
        ("dense_se3_360jepa_exp", r"\texttt{dense\_se3\_360jepa} (ours, $1{\times}1$ commuting)", False),
        ("dense_se3_conv3x3_exp", r"\textbf{\texttt{dense\_se3\_360jepa} (ours, $3{\times}3$ detached)}", True),
    ]

    lines = [
        r"% Auto-generated from holo360d_results_holo3s_final.json + holo360d_results_holo3s_p1_fair.json (DO NOT EDIT BY HAND)",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{\textbf{{Experiment~6 (Real-World \textsc{{Holo360D}}~\cite{{ou2026holo360d}} Multi-Scene Indoor+Outdoor $360^\circ$ Benchmark, $64{{\times}}128$, {n_seeds} seeds, {params:,}-param circular U-Net, {steps} steps).}} Trained strictly from scratch on 6 real scenes (4 Indoor + 2 Outdoor, frames $0\text{{--}}79$, zero depth labels for all self-supervised methods) and evaluated against real LiDAR \texttt{{mesh\_depth}} on (i)~held-out future viewpoints ($t \ge 80$) and (ii)~3 completely unseen official \textsc{{Holo360D}} test buildings (\texttt{{Indoor\_001}}, \texttt{{Indoor\_016}}, \texttt{{Outdoor\_004}}). \emph{{Top:}} Clean real video. \emph{{Bottom:}} Per-frame camera auto-exposure jitter ($\gamma_t \in [0.6, 1.5]$, $\beta_t \in [-0.12, 0.12]$), including controlled per-frame standardized RGB (\texttt{{dense\_photometric\_std}}) and Monodepth2 SSIM+L1 (\texttt{{dense\_photometric\_ssim}}) baselines alongside our detached $1{{\times}}1$ and $3{{\times}}3$ latent tokenizers. $^\dagger$SSIM+L1 suffers catastrophic collapse on 1/3 seeds (seed~0 held-out $R^2 = -0.710$, $r = -0.162$, unseen $R^2 = -0.415$).}}",
        r"\label{tab:exp6_holo360d}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Method (3 seeds, matched U-Net) & Held-out Dir $R^2$ & Held-out $r$ & Held-out $\delta_1$ & Held-out Probe $R^2$ & Unseen Dir $R^2$ & Unseen $r$ \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Part A: Standard Real-World \textsc{Holo360D} (6 Train Scenes $\to$ Held-Out Viewpoints \& 3 Unseen Test Buildings)}} \\",
    ]

    for key, label, bold, is_oracle in core_rows:
        m = s[key]
        has_dir = "ho_direct_r2" in m
        if has_dir:
            c1 = pm(m["ho_direct_r2"])
            c2 = pm(m["ho_direct_corr"])
            c3 = pm(m["ho_direct_delta1"], pct=True)
            c5 = pm(m["unseen_direct_r2"])
            c6 = pm(m["unseen_direct_corr"])
        else:
            c1 = c2 = c3 = c5 = c6 = "---"
        c4 = pm(m["ho_probe_r2"])
        vals = [c1, c2, c3, c4, c5, c6]
        if bold:
            vals = [rf"\textbf{{{v}}}" for v in vals]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
        if is_oracle:
            lines.append(r"\midrule")

    lines.extend([
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Part B: Real-World Per-Frame Auto-Exposure Jitter ($\gamma_t \in [0.6, 1.5]$, $\beta_t \in [-0.12, 0.12]$)}} \\",
    ])
    for key, label, bold in exp_rows:
        m = s[key]
        vals = [
            pm(m["ho_direct_r2"]),
            pm(m["ho_direct_corr"]),
            pm(m["ho_direct_delta1"], pct=True),
            pm(m["ho_probe_r2"]),
            pm(m["unseen_direct_r2"]),
            pm(m["unseen_direct_corr"]),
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
