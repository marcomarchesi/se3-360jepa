# Breaking the SO(3) Depth Blindness of 360°-JEPA

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25417230.svg)](https://doi.org/10.5281/zenodo.25417230)
[![Project Page](https://img.shields.io/badge/Project%20Page-Interactive-0f766e.svg)](https://marcomarchesi.github.io/se3-360jepa/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marcomarchesi/se3-360jepa/blob/main/notebooks/train_holo360d_vit_gpu.ipynb)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v2%2C%2020%20pages)-b31b1b.svg)](paper_se3_360jepa/se3_360jepa.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Breaking the SO(3) Depth Blindness of 360°-JEPA: Exact SE(3)-Equivariant Parallax Identifiability Under Far-Field Shortcuts and Occlusion**
> **Marco Marchesi** (Independent Researcher, December 2026)

---

## Why This Matters (In Plain English)

Recent spherical self-supervised models like **$360^\circ$-JEPA** align features under **pure camera rotations** ($\mathrm{SO}(3)$) because rotational ray flow doesn't depend on scene depth. That convenience hides a fundamental blind spot: **under pure rotation, a distant skybox and a nearby obstacle move identically on the sphere**, so a model trained from scratch without depth labels or pretrained depth priors is **mathematically blind to metric 3D depth**.

This paper proves the blind spot, exposes why standard fixes (forward JEPA, SIGReg, pixel autoencoders, unstructured MLP inverse dynamics, and VICReg variance floors) fail on raw $360^\circ$ pixels, and introduces **$\mathrm{SE}(3)$-Equivariant Parallax JEPA** — both globally (all-pairs world-frame Cauchy triangulation) and densely (per-ray $\mathrm{SE}(3)$ spherical ray warping of stop-gradient standardized local latent tokens).

![Zero-shot unseen-building Holo360D depth recovery with pretrained DINOv2 ViT-S/14](paper_se3_360jepa/figures/fig8_vit_holo360d_unseen.jpg)

---

## Headline Verified Results (7 Held-Out Benchmarks, >300 Trained Encoders)

| Benchmark | Pure $\mathrm{SO}(3)$ Ablation ($\kappa \equiv 0$) | Our $\mathrm{SE}(3)$-Parallax $360^\circ$-JEPA | Key Finding |
| :--- | :---: | :---: | :--- |
| **Exp 1: 12D Spherical Rays** *(5 seeds)* | Depth $R^2 = -0.324$ | **`+0.912`** (5-step rollout `+0.896`) | Forward JEPA collapses onto far-field skybox rays |
| **Exp 2: Raw $24{\times}48$ RGB Panoramas** *(3 seeds)* | Depth $R^2 = -0.001$ | **`+0.899`** (converged), **`1.0`-px cliff** | Unstructured MLP IDM fails on pixels (`-0.058`); sharp phase transition at `1.0 px` parallax |
| **Exp 3: Occluded Dynamic Distractor** *(5 seeds, equal budget)* | Depth $R^2 = -0.074$ | **Pos `+0.992`, Depth `+0.886`, 5-step `+0.877`** | 5/5 single-pass convergence; rejects skybox (`-0.033`), clouds (`-0.033`), and moving occluder (`-0.037`) |
| **Exp 4: Dense Multi-Object $32{\times}64$ Depth** *(3 seeds)* | Probe $R^2 = -0.222$ | **Direct `+0.820`, Probe `+0.771` (`+0.994` gain)** | Zero RGB decoder, zero depth labels; matches RGB Photometric SfM with cleaner sky (`0.048` vs `0.066`) |
| **Exp 5: Odometry Drift & Unknown Scale** *(21 runs)* | N/A ($\Delta t = 0$) | **Pos `+0.984`, Depth `+0.912` at `26° / 0.86 m` drift** | Exact global scale recovery (`0.40x → α̂ = 0.390`), per-episode random scales, and heading-only translation |
| **Exp 6: Real `Holo360D` Scratch CNN** *(64×128, 30 runs)* | Probe $R^2 = +0.109$ | **Clean probe `+0.402` (`+0.293`); Exp `3×3` `r = +0.580`** | Under auto-exposure jitter, beats raw RGB, standardized RGB on **5/6 metrics**, and Monodepth2 `SSIM+L1`'s 1/3-seed collapse |
| **Exp 7: Real `Holo360D` Pretrained ViT-S/14 (23.0M)** *(140×280, 18→6 unseen bldgs, 30 GPU runs)* | Unseen probe `-0.836` (HO `+0.296`) | **Unseen Dir $R^2 = \mathbf{+0.420 \pm 0.088}$, $\delta_1 = \mathbf{38.6\%}$ (clean); Exp `#1` all unseen metrics: $R^2 = \mathbf{+0.365 \pm 0.044}$, $\delta_1 = \mathbf{39.9\%}$** | Clean RGB SfM overfits to **`+0.005` unseen $R^2$**; our latent ViT matches Supervised LiDAR Oracle unseen $\delta_1$ (`39.0%`) with zero depth labels and beats raw RGB, std-RGB, and SSIM+L1 (`3.4×` lower variance) under exposure jitter |

![Dense multi-object synthetic 360° metric depth](paper_se3_360jepa/figures/fig5_dense_depth_maps.png)

---

## Quick Start & Reproducibility

### Install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### GPU Scaling (v2 — Pretrained ViT-S/14 on 18–36+ Real `Holo360D` Scenes)
Click the **Open in Colab** badge above (select **T4 / L4 / A100 GPU**) or run directly on any CUDA GPU:
```bash
pip install timm
python3 paper_se3_360jepa/train_holo360d_vit_gpu.py --backbone vit --height 140 --width 280 --n-train-scenes 24 --n-test-scenes 6 --steps 900
```

### Rebuild all auto-generated LaTeX tables & recompile the 20-page PDF (~5s)
```bash
bash paper_se3_360jepa/reproduce_tables.sh
```

### Re-run benchmarks from scratch
```bash
# Experiment 2: 1.0-pixel angular parallax phase transition curve
python3 scripts/prepare_pixel360_data.py
python3 paper_se3_360jepa/run_parallax_cliff_curve.py

# Experiment 3: 5-seed occluded dynamic-distractor equal-budget benchmark
python3 scripts/prepare_taskC_occluded360_data.py
python3 paper_se3_360jepa/run_taskC_5seed_paper.py

# Experiment 4: Dense multi-object 360° metric depth (3 seeds)
python3 paper_se3_360jepa/prepare_dense360_data.py
python3 paper_se3_360jepa/run_dense360_experiment.py --seeds 0 1 2 --steps 420 --out-tag dense3s

# Experiment 5: Integrated odometry drift & uncalibrated scale suite (21 runs)
python3 paper_se3_360jepa/run_odometry_robustness.py

# Experiment 6: Real-world Holo360D indoor+outdoor benchmark (streams 9 scenes via HTTP Range)
python3 paper_se3_360jepa/prepare_holo360d_data.py
python3 paper_se3_360jepa/run_holo360d_experiment.py --seeds 0 1 2 --steps 420 --batch-size 12 --out-tag holo3s_final
python3 paper_se3_360jepa/run_holo360d_experiment.py --seeds 0 1 2 --steps 420 --batch-size 12 --out-tag holo3s_p1_fair \
  --methods dense_photometric_std_exp dense_photometric_ssim_exp dense_se3_conv3x3_exp
```

---

## Repository Structure

```text
├── paper_se3_360jepa/
│   ├── se3_360jepa.pdf              # 20-page camera-ready manuscript (v2)
│   ├── se3_360jepa.tex              # LaTeX source
│   ├── table_exp{3,4,5,6,7}_*.tex   # Auto-generated LaTeX tables (zero hand-transcription)
│   ├── reproduce_tables.sh          # One-command table rebuild + PDF compile
│   ├── data/*.json                  # Verified multi-seed JSON outputs for Experiments 2–7
│   ├── figures/*.{png,jpg}          # Paper figures (Figs. 1, 5, 7, 8 + Holo360D scene preview)
│   ├── train_holo360d_vit_gpu.py    # GPU ViT-S/14 training & evaluation script (Exp 7)
│   └── *.py                         # Benchmark, data streaming, EXR decoding, and table scripts
├── notebooks/                       # One-click Google Colab GPU training notebook
├── scripts/                         # Shared spherical ray, pixel renderer, and eval harnesses (Exps 1–3, 5)
└── results/                         # Verified JSON summaries for Experiments 1–2
```

> *Note on baselines:* Throughout Experiments 4, 6, and 7, `so3_360jepa` denotes our matched rotation-only ($\kappa \equiv 0$) ablation implementing the pure-$\mathrm{SO}(3)$ ray-alignment objective of Zhang et al. under identical architectures, data, and compute budgets (rather than their released DINOv3 checkpoints). This work directly builds on Section 7 of $360^\circ$-JEPA (*extending ray-aligned latent prediction to $360^\circ$ video with camera translation, depth-dependent parallax, and dynamic scene motion*).

## Citation

```bibtex
@misc{marchesi2026se3360jepa,
  title     = {Breaking the SO(3) Depth Blindness of 360°-JEPA: Exact SE(3)-Equivariant Parallax Identifiability Under Far-Field Shortcuts and Occlusion},
  author    = {Marchesi, Marco},
  year      = {2026},
  month     = {December},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25417230},
  url       = {https://doi.org/10.5281/zenodo.25417230}
}
```
