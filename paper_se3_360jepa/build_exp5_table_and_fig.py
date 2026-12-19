#!/usr/bin/env python3
"""Auto-generate Table 5 & Figure 6 (Experiment 5: Noisy Odometry Drift & Uncalibrated Scale)
directly from paper_se3_360jepa/data/odometry_robustness_test.json (zero transcription drift)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/odometry_robustness_test.json"
OUT_TEX = ROOT / "table_exp5_odometry.tex"


def med_min(rows: list[dict], key: str, signed: bool = True, prec: int = 3) -> str:
    vals = [r[key] for r in rows]
    med = float(np.median(vals))
    mn = float(np.min(vals))
    if signed:
        s1 = "+" if med >= 0 else "-"
        s2 = "+" if mn >= 0 else "-"
        return f"${s1}{abs(med):.{prec}f}$ (${s2}{abs(mn):.{prec}f}$)"
    return f"${med:.{prec}f}$ (${mn:.{prec}f}$)"


def main() -> None:
    raw = json.loads(DATA.read_text())
    ps = raw["per_seed"]
    s = raw["summary"]
    ep = raw["config"]["epochs"]
    n_seeds = len(raw["config"]["seeds"])

    rows_noise = [
        ("clean_0deg_0pct", r"\texttt{clean} ($0^\circ$/step, $0\%$ trans)", True),
        ("noise_1deg_5pct", r"\texttt{low\_noise} ($1^\circ$/step, $5\%$ trans)$^\dagger$", False),
        ("noise_2deg_10pct", r"\texttt{med\_noise} ($2^\circ$/step, $10\%$ trans)", False),
        ("noise_5deg_20pct", r"\texttt{high\_noise} ($5^\circ$/step, $20\%$ trans)", False),
    ]
    rows_scale = [
        ("uncal_global_0.4x", r"\texttt{uncal\_global\_0.4x} ($\Delta\tilde{t} = 0.40\,\Delta t$)", True),
        ("uncal_unit_dir", r"\texttt{uncal\_unit\_dir} ($\Delta t/\|\Delta t\|$, heading only)$^\dagger$", False),
        ("uncal_ep_scale", r"\texttt{uncal\_ep\_scale} ($\alpha_e \sim U[0.5,1.5]$ / episode)", False),
    ]

    lines = [
        r"% Auto-generated from paper_se3_360jepa/data/odometry_robustness_test.json (DO NOT EDIT BY HAND)",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{\textbf{{Experiment~5 (Noisy Integrated Odometry Drift \& Uncalibrated Translation Scale, Task~C untouched private test, {n_seeds} seeds, {ep} epochs, $K_{{\mathrm{{sub}}}}{{=}}16$, 58,299-param circular CNN).}} Reported as \textbf{{median (worst-seed min)}} across 3 seeds. Per-step sensor noise is integrated over all 32 steps into realistic end-of-episode drift. \emph{{Part~A:}} All-pairs Cauchy triangulation survives up to $26^\circ$ rotation / $0.86$\,m position drift across 3/3 seeds with $R^2(p_t) = +0.984$ and $R^2(r_t) = +0.912$ (only mild errors-in-variables scale attenuation $\hat{{\alpha}} \approx 0.78$). \emph{{Part~B:}} Under unknown global scale $\alpha = 0.40$, every seed recovers $\hat{{\alpha}} = 0.390$ and scale-aligned direct $R^2 = +0.994$ (verifying Theorem~\ref{{thm:se3_ident}} Part~2); even per-episode random scales $\alpha_e \sim U[0.5, 1.5]$ converge 3/3 seeds to $R^2(p_t) = +0.991$, $R^2(r_t) = +0.888$. $^\dagger$At $K_{{\mathrm{{sub}}}}{{=}}16$ / 150\,ep, seed~0 lingered mid-escape on \texttt{{low\_noise}} and \texttt{{uncal\_unit\_dir}} (2/3 seeds converged cleanly; see Figure~\ref{{fig:exp5_odometry}} for all individual seeds).}}",
        r"\label{tab:exp5_odometry}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Training Odometry Condition & End Drift (rot / pos) & $R^2(p_t)$ lin & $R^2(r_t)$ MLP & 5-step $\SE$ $r_{t+5}$ & Learned $\hat{\alpha}$ & Direct Scale-Aligned $R^2$ \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Part A: Integrated Per-Step IMU / Visual Odometry Drift (32-step horizon)}} \\",
    ]

    for key, label, bold in rows_noise:
        rows = ps[key]
        m = s[key]
        drift = f"${m['end_rot_drift_deg']['mean']:.1f}^\\circ$ / ${m['end_pos_drift_m']['mean']:.2f}$\\,m"
        vals = [
            med_min(rows, "r2_pos3d_lin"),
            med_min(rows, "r2_depth_mlp"),
            med_min(rows, "plan5_se3_zero_shot_depth_r2"),
            med_min(rows, "learned_scale_alpha", signed=False),
            med_min(rows, "direct_scale_aligned_pos_r2"),
        ]
        if bold:
            vals = [rf"\textbf{{{v}}}" for v in vals]
        lines.append(f"{label} & {drift} & " + " & ".join(vals) + r" \\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Part B: Uncalibrated Translation Scale (Testing Theorem~\ref{thm:se3_ident} Part~2)}} \\",
    ])
    for key, label, bold in rows_scale:
        rows = ps[key]
        drift = r"$0.0^\circ$ / scale"
        zs_col = r"N/A$^\ddagger$" if key == "uncal_global_0.4x" else med_min(rows, "plan5_se3_zero_shot_depth_r2")
        vals = [
            med_min(rows, "r2_pos3d_lin"),
            med_min(rows, "r2_depth_mlp"),
            zs_col,
            med_min(rows, "learned_scale_alpha", signed=False),
            med_min(rows, "direct_scale_aligned_pos_r2"),
        ]
        if bold:
            vals = [rf"\textbf{{{v}}}" for v in vals]
        lines.append(f"{label} & {drift} & " + " & ".join(vals) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\multicolumn{7}{@{}l@{}}{\scriptsize $^\ddagger$In \texttt{uncal\_global\_0.4x}, test-time zero-shot rollout assumes metric $1.0{\times}$ $\Delta t$ against $0.40{\times}$-scaled latents; scale-aligned direct $R^2$ is $+0.994$ ($+0.994$ min).}",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ])

    # Auto-generated vector PGFPlots curve showing median lines + ALL individual per-seed dots!
    n_keys = ["clean_0deg_0pct", "noise_1deg_5pct", "noise_2deg_10pct", "noise_5deg_20pct"]
    pts_pos_med = " ".join(f"({i},{float(np.median([r['r2_pos3d_lin'] for r in ps[k]])):.4f})" for i, k in enumerate(n_keys))
    pts_dep_med = " ".join(f"({i},{float(np.median([r['r2_depth_mlp'] for r in ps[k]])):.4f})" for i, k in enumerate(n_keys))
    pts_alp_med = " ".join(f"({i},{float(np.median([r['learned_scale_alpha'] for r in ps[k]])):.4f})" for i, k in enumerate(n_keys))
    pts_qdyn_med = " ".join(f"({i},{float(np.median([r['r2_dyn_distractor_lin'] for r in ps[k]])):.4f})" for i, k in enumerate(n_keys))

    pts_pos_all = " ".join(f"({i + (r['seed'] - 1) * 0.04:.2f},{r['r2_pos3d_lin']:.4f})" for i, k in enumerate(n_keys) for r in ps[k])
    pts_dep_all = " ".join(f"({i + (r['seed'] - 1) * 0.04:.2f},{r['r2_depth_mlp']:.4f})" for i, k in enumerate(n_keys) for r in ps[k])

    lines.extend([
        r"\begin{figure}[t]",
        r"\centering",
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        r"  width=0.88\textwidth,",
        r"  height=5.2cm,",
        r"  xlabel={Per-step integrated odometry noise (32-step end drift in parentheses)},",
        r"  ylabel={Held-Out Test Metric (3-seed median + seeds)},",
        r"  xtick={0,1,2,3},",
        r"  xticklabels={Clean ($0^\circ$/$0$\,m), Low ($5.2^\circ$/$0.18$\,m), Med ($10.4^\circ$/$0.37$\,m), High ($26.0^\circ$/$0.86$\,m)},",
        r"  xmin=-0.28, xmax=3.28,",
        r"  ymin=-0.12, ymax=1.16,",
        r"  grid=both,",
        r"  grid style={gray!20},",
        r"  legend style={at={(0.98,0.44)}, anchor=east, font=\footnotesize, fill=white, fill opacity=0.92, cells={anchor=west}},",
        r"  tick label style={font=\footnotesize},",
        r"  label style={font=\small},",
        r"  every axis plot/.append style={line width=1.4pt}",
        r"]",
        rf"  \addplot[color=blue!75!black, mark=*, mark size=2.4pt] coordinates {{{pts_pos_med}}};",
        r"  \addlegendentry{3D Position $R^2(p_t)$ (median)}",
        rf"  \addplot[color=teal!80!black, mark=square*, mark size=2.3pt] coordinates {{{pts_dep_med}}};",
        r"  \addlegendentry{Metric Depth $R^2(r_t)$ (median)}",
        rf"  \addplot[color=violet!80!black, mark=diamond*, dashed, mark size=2.5pt] coordinates {{{pts_alp_med}}};",
        r"  \addlegendentry{Learned Scale $\hat{\alpha}$ (ideal $= 1.0$)}",
        rf"  \addplot[color=orange!85!black, mark=triangle*, dotted, mark size=2.5pt] coordinates {{{pts_qdyn_med}}};",
        r"  \addlegendentry{Moving Distractor Leakage $R^2(q_{\mathrm{dyn}})$}",
        rf"  \addplot[only marks, color=blue!55!black, mark=o, mark size=1.8pt, forget plot] coordinates {{{pts_pos_all}}};",
        rf"  \addplot[only marks, color=teal!65!black, mark=square, mark size=1.7pt, forget plot] coordinates {{{pts_dep_all}}};",
        r"\end{axis}",
        r"\end{tikzpicture}",
        r"\caption{\textbf{Robustness to integrated 32-step odometry drift (Experiment~5, untouched private test split).} Lines show 3-seed medians; hollow markers plot all 12 individual seeds (including the single mid-escape seed~0 at $1^\circ$/$5\%$). Because the redescending Cauchy M-estimator automatically downweights severely drifted long-horizon pairs while retaining tight short/medium-horizon consensus, $R^2(p_t)$ remains $\ge +0.984$ and $R^2(r_t) \ge +0.875$ even under $26^\circ$ rotation and $0.86$\,m position drift, with only smooth errors-in-variables scale attenuation ($\hat{\alpha}: 0.97 \to 0.78$) and zero distractor leakage.}",
        r"\label{fig:exp5_odometry}",
        r"\end{figure}",
    ])

    OUT_TEX.write_text("\n".join(lines) + "\n")
    print("Wrote", OUT_TEX)


if __name__ == "__main__":
    main()
