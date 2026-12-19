#!/usr/bin/env python3
"""Auto-generate zero-drift LaTeX Table 3 + Figure 3 directly from taskC_5seed_paper_test.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fmt_pm(stat: dict) -> str:
    return f"${stat['mean']:+.3f} \\pm {stat['std']:.3f}$"


def fmt_min(stat: dict) -> str:
    return f"${stat['mean']:+.3f}$ (${stat['min']:+.3f}$)"


def main():
    d = json.loads((ROOT / "paper_se3_360jepa/data/taskC_5seed_paper_test.json").read_text())
    tp = d["summary"]["translation_parallax"]
    pr = d["summary"]["pure_rotation"]

    rows = [
        ("translation_parallax", "ego_fwd_jepa", r"\texttt{ego\_fwd\_jepa} (matched 160 ep)", False),
        ("translation_parallax", "so3_equiv_jepa", r"\texttt{so3\_equiv\_jepa}~\cite{zhang2026panojepa} (160 ep)", False),
        ("translation_parallax", "se3_mse_world_nosym", r"\texttt{se3\_mse\_world\_nosym} (ablation)", False),
        ("translation_parallax", "se3_cauchy_world_sym", r"\textbf{\texttt{se3\_cauchy\_world\_sym} (ours)}", True),
    ]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Experiment~3 (Occluded $360^\circ$ RGB Panoramas + Moving Foreground Distractor, untouched private test, 5 seeds, strictly equal 160-epoch single-pass budget, zero restarts).} Auto-generated directly from \texttt{taskC\_5seed\_paper\_test.json} (zero transcription drift). Mean (worst-seed min) across all 5 seeds ($0\text{--}4$).}",
        r"\label{tab:exp3_occluded}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Method (5 seeds, 160 ep, 58,299 params) & $R^2(p_t)$ lin (min) & $R^2(r_t)$ MLP (min) & 5-step $r_{t+5}$ & Zero-shot $\SE$ $r_{t+5}$ & $q_{\mathrm{dyn}}$ $R^2$ & Skybox $R^2$ \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Condition 1: $\SE$ \texttt{translation\_parallax} ($\Delta t \neq 0$, occluded + moving distractor)}} \\",
    ]
    for reg, key, label, bold in rows:
        v = tp[key]
        p = fmt_min(v["r2_pos3d_lin"])
        r = fmt_min(v["r2_depth_mlp"])
        p5 = f"${v['plan5_depth_mlp_r2']['mean']:+.3f}$"
        zs = f"${v['plan5_se3_zero_shot_depth_r2']['mean']:+.3f}$"
        qd = f"${v['r2_dyn_distractor_lin']['mean']:+.3f}$"
        sk = f"${v['r2_skybox_rot_lin']['mean']:+.3f}$"
        if bold:
            p = r"\textbf{" + p + "}"
            r = r"\textbf{" + r + "}"
            p5 = r"\textbf{" + p5 + "}"
            zs = r"\textbf{" + zs + "}"
        lines.append(f"{label} & {p} & {r} & {p5} & {zs} & {qd} & {sk} \\\\")

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{7}{l}{\textit{Condition 2: $\SO$ \texttt{pure\_rotation} ($\Delta t = 0$, identical architecture \& symmetry)}} \\")
    vpr = pr["se3_cauchy_world_sym"]
    lines.append(
        f"\\texttt{{se3\\_cauchy\\_world\\_sym}} ($\\Delta t=0$) & {fmt_min(vpr['r2_pos3d_lin'])} & "
        f"{fmt_min(vpr['r2_depth_mlp'])} & --- & --- & ${vpr['r2_dyn_distractor_lin']['mean']:+.3f}$ & "
        f"${vpr['r2_skybox_rot_lin']['mean']:+.3f}$ \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""])

    # Also append Figure 3: vector PGFPlots bar chart comparing depth R^2 across Exp 3 methods!
    b_fwd = tp["ego_fwd_jepa"]["r2_depth_mlp"]["mean"]
    b_so3 = tp["so3_equiv_jepa"]["r2_depth_mlp"]["mean"]
    b_abl = tp["se3_mse_world_nosym"]["r2_depth_mlp"]["mean"]
    b_ours = tp["se3_cauchy_world_sym"]["r2_depth_mlp"]["mean"]
    b_ours_min = tp["se3_cauchy_world_sym"]["r2_depth_mlp"]["min"]
    b_pr = vpr["r2_depth_mlp"]["mean"]

    p_fwd = tp["ego_fwd_jepa"]["r2_pos3d_lin"]["mean"]
    p_so3 = tp["so3_equiv_jepa"]["r2_pos3d_lin"]["mean"]
    p_abl = tp["se3_mse_world_nosym"]["r2_pos3d_lin"]["mean"]
    p_ours = tp["se3_cauchy_world_sym"]["r2_pos3d_lin"]["mean"]
    p_pr = vpr["r2_pos3d_lin"]["mean"]

    lines.extend(
        [
            r"\begin{figure}[t]",
            r"\centering",
            r"\begin{tikzpicture}",
            r"\begin{axis}[",
            r"  ybar,",
            r"  width=0.90\textwidth,",
            r"  height=5.0cm,",
            r"  bar width=11pt,",
            r"  ylabel={Untouched Private Test $R^2$ (5-seed mean)},",
            r"  symbolic x coords={ego\_fwd, so3\_equiv, se3\_mse\_nosym, se3\_cauchy\_sym, pure\_rot\_dt0},",
            r"  xtick=data,",
            r"  xticklabels={\texttt{ego\_fwd\_jepa}, \texttt{so3\_equiv\_jepa}, \texttt{se3\_mse\_nosym}, \textbf{\texttt{se3\_cauchy\_sym}}, \texttt{pure\_rot} ($\Delta t{=}0$)},",
            r"  xticklabel style={font=\footnotesize},",
            r"  ymin=-0.28, ymax=1.24,",
            r"  grid=major,",
            r"  grid style={gray!20},",
            r"  legend pos=north west,",
            r"  legend style={font=\footnotesize, fill=white, fill opacity=0.9},",
            r"  nodes near coords,",
            r"  nodes near coords style={font=\tiny, rotate=90, anchor=west},",
            r"  every node near coord/.append style={/pgf/number format/fixed, /pgf/number format/precision=2}",
            r"]",
            f"  \\addplot[fill=blue!65!black] coordinates {{(ego\\_fwd,{p_fwd:.3f}) (so3\\_equiv,{p_so3:.3f}) (se3\\_mse\\_nosym,{p_abl:.3f}) (se3\\_cauchy\\_sym,{p_ours:.3f}) (pure\\_rot\\_dt0,{p_pr:.3f})}};",
            r"  \addlegendentry{3D Position $R^2(p_t)$ (lin)}",
            f"  \\addplot[fill=teal!75!black] coordinates {{(ego\\_fwd,{b_fwd:.3f}) (so3\\_equiv,{b_so3:.3f}) (se3\\_mse\\_nosym,{b_abl:.3f}) (se3\\_cauchy\\_sym,{b_ours:.3f}) (pure\\_rot\\_dt0,{b_pr:.3f})}};",
            r"  \addlegendentry{Metric Depth $R^2(r_t)$ (MLP)}",
            r"\end{axis}",
            r"\end{tikzpicture}",
            f"\\caption{{\\textbf{{Experiment~3 (5-seed equal-budget occluded benchmark on untouched private test).}} All-pairs world-frame Cauchy triangulation with exact $192$-fold $\\Otwo_{{48}} \\times \\mathbb{{Z}}_2$ symmetry (\\texttt{{se3\\_cauchy\\_world\\_sym}}) achieves 5/5 clean single-pass convergence (worst-seed depth $R^2 = {b_ours_min:+.3f}$) while \\texttt{{ego\\_fwd\\_jepa}}, \\texttt{{so3\\_equiv\\_jepa}}, and the $\\Delta t = 0$ control fail metric depth.}}",
            r"\label{fig:exp3_bars}",
            r"\end{figure}",
            "",
        ]
    )

    out_path = ROOT / "paper_se3_360jepa/table_exp3_5seed.tex"
    out_path.write_text("\n".join(lines))
    print("Generated:", out_path)


if __name__ == "__main__":
    main()
