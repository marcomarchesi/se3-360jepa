# From SO(3) to SE(3): Parallax Identifiability in 360°-JEPA

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25417230.svg)](https://doi.org/10.5281/zenodo.25417230)
[![Project Page](https://img.shields.io/badge/Project%20Page-Interactive-0f766e.svg)](https://marcomarchesi.github.io/se3-360jepa/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marcomarchesi/se3-360jepa/blob/main/notebooks/train_holo360d_vit_gpu.ipynb)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v3%2C%2018%20pages)-b31b1b.svg)](paper_se3_360jepa/se3_360jepa.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **From SO(3) to SE(3): Parallax Identifiability in 360°-JEPA**
> **Marco Marchesi** (Independent Researcher, December 2026)

---

## Overview

Rotating a panoramic camera preserves ray correspondences at every scene depth. That property makes pure-$\mathrm{SO}(3)$ ray-aligned latent prediction in **$360^\circ$-JEPA** (Zhang et al., 2026) clean and occlusion-free, while leaving metric range undetermined by the rotational correspondence alone.

Picking up directly on Section 7 of $360^\circ$-JEPA (*extending ray-aligned latent prediction to $360^\circ$ video with camera translation, depth-dependent parallax, and dynamic scene motion*), this paper characterizes:
1. **Depth-independent shortcuts** under pure rotation ($\mathrm{SO}(3)$) and unconstrained forward latent prediction (Theorem 1),
2. **Connected-component ambiguity and unbiased gauge fixing** under rigid-motion ($\mathrm{SE}(3)$) consistency for a single static landmark (Theorem 2 & Proposition 4),
3. **Unique per-ray inverse depth** for dense prediction under transverse camera motion and unique local feature matches (Proposition 5), and
4. **Seven progressive benchmarks** — from synthetic panoramas with occluding distractors and drifted odometry to real-world **Holo360D** LiDAR trajectories, including a **pre-specified unscreened comparison across all 16 official test scenes (576 panoramas, 17.46M valid pixels)**.

![Zero-shot unseen-building Holo360D depth recovery with pretrained DINOv2 ViT-S/14](paper_se3_360jepa/figures/fig8_vit_holo360d_unseen.jpg)

---

## Summary of Verified Results

| Benchmark | Pure $\mathrm{SO}(3)$ Ablation ($\kappa \equiv 0$) | Our $\mathrm{SE}(3)$ Parallax Method | Key Finding |
| :--- | :---: | :---: | :--- |
| **Exp 1: 12D Spherical Rays** *(5 seeds)* | Depth $R^2 = -0.324$ | **`+0.912`** (5-step rollout `+0.896`) | Forward JEPA collapses onto far-field skybox rays |
| **Exp 2: Raw $24{\times}48$ RGB Panoramas** *(3 seeds)* | Depth $R^2 = -0.001$ | **`+0.899`** (converged), **`1.0`-px cliff** | Unstructured MLP IDM fails on pixels (`-0.058`); sharp transition across `1.0 px` parallax |
| **Exp 3: Occluded Dynamic Distractor** *(5 seeds, equal budget)* | Depth $R^2 = -0.074$ | **Pos `+0.992`, Depth `+0.886`, 5-step `+0.877`** | 5/5 single-pass convergence; rejects skybox (`-0.033`), clouds (`-0.033`), and moving occluder (`-0.037`) |
| **Exp 4: Dense Multi-Object $32{\times}64$ Depth** *(3 seeds)* | Probe $R^2 = -0.222$ | **Direct `+0.820`, Probe `+0.771` (`+0.994` gain)** | Zero RGB decoder, zero depth labels; matches RGB reprojection with cleaner sky (`0.048` vs `0.066`) |
| **Exp 5: Odometry Drift & Unknown Scale** *(21 runs)* | N/A ($\Delta t = 0$) | **Pos `+0.984`, Depth `+0.912` at `26° / 0.86 m` drift** | Exact global scale recovery (`0.40x → α̂ = 0.390`), per-episode random scales, and heading-only translation |
| **Exp 6: Real `Holo360D` Scratch CNN** *(64×128, 30 runs)* | Probe $R^2 = +0.109$ | **Clean probe `+0.402`; Exp `3×3` `r = +0.580`** | Under exposure jitter, `3×3` detached tokenizer beats raw RGB and standardized RGB (5/6 metrics) without SSIM+L1's seed-0 collapse |
| **Exp 7A/B: Real `Holo360D` DINOv2 ViT-S/14** *(6 screened test scenes, 3 seeds)* | Unseen probe `-0.836` (HO `+0.296`) | **Clean unseen $R^2 = +0.420$ ($\delta_1 = 38.6\%$); Exp unseen $R^2 = +0.365$ ($\delta_1 = 39.9\%$)** | On this 6-scene subset, latent warping led RGB reprojection (`+0.005`) and stayed close to SSIM+L1 (`+0.343`) under training exposure jitter |
| **Exp 7C: Unscreened `Holo360D` DINOv2 ViT-S/14** *(all 16 official test scenes, 576 panoramas, 17.46M px, 3 seeds)* | — | **Pooled $R^2 = +0.221$ vs RGB `+0.548`; Scene-mean $R^2 = +0.043$ vs RGB `+0.018`; MAE `0.273` vs `0.231`; $\delta_1$ `37.8%` vs `39.5%`** | **Reversal on full unscreened test set:** RGB reprojection led pooled $R^2$ in all 3 seeds; translation supplies the parallax signal to both RGB and latent warping |

> *Transparent note on Experiment 7C:* The six-scene latent advantage in Table 7 did **not** replicate when both models were retrained without depth-based scene screening and evaluated across all 16 official `Holo360D` test scenes (`paper_se3_360jepa/data/Holo360D_unscreened.json`). Both RGB reprojection and latent warping exploit the same $\mathrm{SE}(3)$ parallax geometry, and the identifiability theory alone does not guarantee one representation beats the other on clean real video.

> *Note on baselines:* Throughout Experiments 4, 6, and 7, `so3_360jepa` denotes our matched rotation-only ($\kappa \equiv 0$) ablation implementing the pure-$\mathrm{SO}(3)$ ray-alignment objective under identical architectures, data, and compute budgets (rather than the released DINOv3 checkpoints of Zhang et al.).

---

## Quick Start & Reproducibility

### Install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### GPU Scaling & Unscreened Replication (Colab / CUDA)
- **Main ViT-S/14 Colab Notebook:** [notebooks/train_holo360d_vit_gpu.ipynb](notebooks/train_holo360d_vit_gpu.ipynb)
- **All-16 Unscreened Replication Notebook:** [notebooks/Holo360D_unscreened.ipynb](notebooks/Holo360D_unscreened.ipynb)
- **Paired Scene-Aware Analysis:** `python3 paper_se3_360jepa/analyze_unscreened.py <run_dir>`

### Rebuild all auto-generated LaTeX tables & recompile the 18-page PDF (~5s)
```bash
bash paper_se3_360jepa/reproduce_tables.sh
```

---

## Repository Structure

```text
├── paper_se3_360jepa/
│   ├── se3_360jepa.pdf              # 18-page camera-ready manuscript (v3, includes Exp 7C)
│   ├── se3_360jepa.tex              # LaTeX source
│   ├── table_exp{3,4,5,6,7}_*.tex   # Auto-generated LaTeX tables (Tables 3–7)
│   ├── reproduce_tables.sh          # One-command table rebuild + PDF compile
│   ├── unscreened_manifest.json     # Fixed 18-train / all-16-test Holo360D manifest (Exp 7C)
│   ├── analyze_unscreened.py        # Paired bootstrap & scene-level analysis script
│   ├── data/*.json                  # Verified multi-seed JSON outputs (Exps 2–7C)
│   ├── figures/*.{png,jpg}          # Paper figures (Figs. 1, 5, 7, 8 + Holo360D scene preview)
│   ├── train_holo360d_vit_gpu.py    # GPU ViT-S/14 training & evaluation script
│   └── *.py                         # Benchmark, data streaming, EXR decoding, and table scripts
├── notebooks/
│   ├── train_holo360d_vit_gpu.ipynb # One-click Google Colab GPU training notebook
│   └── Holo360D_unscreened.ipynb    # Unscreened 18-train / all-16-test replication notebook
├── scripts/                         # Shared spherical ray, pixel renderer, and eval harnesses
└── results/                         # Verified JSON summaries for Experiments 1–2
```

## Citation

```bibtex
@misc{marchesi2026se3360jepa,
  title     = {From SO(3) to SE(3): Parallax Identifiability in 360°-JEPA},
  author    = {Marchesi, Marco},
  year      = {2026},
  month     = {December},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25417230},
  url       = {https://doi.org/10.5281/zenodo.25417230}
}
```
