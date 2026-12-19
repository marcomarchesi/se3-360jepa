#!/usr/bin/env python3
"""Prepare Experiment 4: Dense Multi-Object + Textured Floor + Far-Field Skybox + Moving Distractor 360-deg Benchmark.

Solves the single-landmark limitation by rendering rich 32x64 equirectangular RGB panoramas with:
  1. Rich multi-frequency far-field skybox (r = infinity, true inverse depth kappa = 0)
  2. Textured static 3D ground plane at world z = -1.6 m (continuous smooth metric depth gradient!)
  3. Four distinct textured static 3D landmarks (spheres at independent world positions & depths r in [1.8, 5.5] m)
  4. One independently moving foreground distractor sphere (violates rigid SE(3), tests robustness)
  5. Exact per-pixel z-buffer occlusion and exact per-pixel ground-truth inverse depth map kappa* = 1/r* (32x64)!

Saves:
  - Train/Val split: paper_se3_360jepa/data/dense360_train_val.npz (120 train / 30 val eps x 20 steps)
  - Untouched Test split: paper_se3_360jepa/data/dense360_test.npz (40 unseen eps x 20 steps)
  - Visual contact sheet (RGB + GT disparity): paper_se3_360jepa/figures/dense360_preview.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_pixel360_data import make_sphere_rays, random_so3, rodrigues_batch, sample_unit_vec

H, W = 32, 64
FLOOR_Z = -1.65
N_STATIC = 4
STATIC_RADII = np.array([0.85, 0.78, 0.92, 0.72], dtype=np.float32)
DYN_RADIUS = 0.65


def simulate_dense_episodes(
    rng: np.random.Generator,
    n_eps: int,
    n_steps: int,
    pure_rotation: bool = False,
) -> dict[str, np.ndarray]:
    """Simulate camera moving in SE(3) (or SO(3)) over a static floor + 4 static landmarks + 1 moving distractor."""
    R_all = np.zeros((n_eps, n_steps, 3, 3), dtype=np.float32)
    x_all = np.zeros((n_eps, n_steps, 3), dtype=np.float32)
    dw_all = np.zeros((n_eps, n_steps - 1, 3), dtype=np.float32)
    dt_all = np.zeros((n_eps, n_steps - 1, 3), dtype=np.float32)

    # 4 static landmarks in world coordinates (fixed per episode, well-separated in azimuth & depth)
    X_stat = np.zeros((n_eps, N_STATIC, 3), dtype=np.float32)
    for m in range(N_STATIC):
        az = (2.0 * np.pi * m / N_STATIC) + rng.uniform(-0.42, 0.42, size=(n_eps,))
        rad = rng.uniform(2.9, 5.2, size=(n_eps,))
        zz = rng.uniform(-0.6, 1.5, size=(n_eps,))
        X_stat[:, m, 0] = rad * np.cos(az)
        X_stat[:, m, 1] = rad * np.sin(az)
        X_stat[:, m, 2] = zz

    # Moving distractor in world coordinates (kept clear of camera center)
    X_dyn = np.zeros((n_eps, n_steps, 3), dtype=np.float32)
    q_cur = sample_unit_vec(rng, (n_eps,)) * rng.uniform(2.6, 4.4, size=(n_eps, 1)).astype(np.float32)
    q_cur[:, 2] = np.clip(q_cur[:, 2], -0.5, 1.4)
    q_vel = rng.normal(0.0, 0.28, size=(n_eps, 3)).astype(np.float32)

    # Camera starts near world origin with small z offset above floor
    R_cur = random_so3(rng, n_eps)
    x_cur = np.zeros((n_eps, 3), dtype=np.float32)
    x_cur[:, 2] = rng.uniform(-0.25, 0.35, size=(n_eps,)).astype(np.float32)
    w_vel = rng.normal(0.0, 0.05, size=(n_eps, 3)).astype(np.float32)
    v_w = rng.normal(0.0, 0.22, size=(n_eps, 3)).astype(np.float32)

    for t in range(n_steps):
        R_all[:, t] = R_cur
        x_all[:, t] = x_cur
        X_dyn[:, t] = q_cur
        if t == n_steps - 1:
            break

        w_vel = 0.60 * w_vel + rng.normal(0.0, 0.05, size=(n_eps, 3)).astype(np.float32)
        dw = np.clip(w_vel, -0.18, 0.18)
        dR = rodrigues_batch(dw)

        if pure_rotation:
            dx_w = np.zeros((n_eps, 3), dtype=np.float32)
            dt_cam = np.zeros((n_eps, 3), dtype=np.float32)
        else:
            v_w = 0.55 * v_w + rng.normal(0.0, 0.24, size=(n_eps, 3)).astype(np.float32)
            # Soft confinement so camera stays inside [-1.2, 1.2]^2 x [-0.4, 0.5] and never hits floor/spheres
            pull = np.zeros_like(x_cur)
            pull[:, :2] = -0.25 * np.where(np.abs(x_cur[:, :2]) > 0.85, np.sign(x_cur[:, :2]), 0.0)
            pull[:, 2] = -0.35 * np.where(x_cur[:, 2] > 0.45, 1.0, np.where(x_cur[:, 2] < -0.35, -1.0, 0.0))
            dx_w = np.clip(v_w + pull, -0.45, 0.45)
            # Camera-frame translation: dt_cam = R_cur @ dx_w
            dt_cam = np.einsum("nij,nj->ni", R_cur, dx_w)

        x_next = x_cur + dx_w
        R_next = dR @ R_cur

        # Independent distractor motion (kept at >= 2.2 m from camera so it never clips lens)
        q_vel = 0.70 * q_vel + rng.normal(0.0, 0.22, size=(n_eps, 3)).astype(np.float32)
        q_rel = q_cur - x_cur
        q_dist = np.linalg.norm(q_rel, axis=-1, keepdims=True) + 1e-6
        q_pull = np.where(q_dist > 4.4, -0.30 * q_rel / q_dist, np.where(q_dist < 2.3, 0.35 * q_rel / q_dist, 0.0))
        q_next = q_cur + np.clip(q_vel + q_pull, -0.42, 0.42)
        q_next[:, 2] = np.clip(q_next[:, 2], -0.6, 1.5)

        dw_all[:, t] = dw
        dt_all[:, t] = dt_cam
        R_cur, x_cur, q_cur = R_next, x_next, q_next

    return {
        "R": R_all,
        "x_w": x_all,
        "X_stat": X_stat,
        "X_dyn": X_dyn,
        "dw": dw_all,
        "dt": dt_all,
    }


def render_dense_split(sim: dict[str, np.ndarray], rays: np.ndarray, chunk_size: int = 512):
    """Exact ray-traced 32x64 equirectangular RGB + GT inverse depth kappa* = 1/r* + semantic mask."""
    n_eps, n_steps = sim["R"].shape[:2]
    N = n_eps * n_steps
    h, w, _ = rays.shape
    M = h * w
    d = rays.reshape(M, 3)

    R_f = sim["R"].reshape(N, 3, 3)
    x_f = sim["x_w"].reshape(N, 3)
    X_stat_f = np.repeat(sim["X_stat"], n_steps, axis=0)  # (N, 4, 3)
    X_dyn_f = sim["X_dyn"].reshape(N, 3)

    imgs = np.empty((N, 3, h, w), dtype=np.uint8)
    inv_depth = np.empty((N, h, w), dtype=np.float32)
    sem_mask = np.empty((N, h, w), dtype=np.uint8)  # 0=sky, 1=floor, 2=static_obj, 3=dyn_distractor

    sun_w = np.array([0.65, 0.45, 0.6124], dtype=np.float32)
    neb_w = np.array([-0.70, 0.55, 0.4555], dtype=np.float32)

    # Distinct vivid color pairs for the 4 static spheres
    PALETTE_A = np.array([[0.95, 0.18, 0.14], [0.16, 0.45, 0.95], [0.85, 0.20, 0.82], [0.95, 0.62, 0.12]], dtype=np.float32)
    PALETTE_B = np.array([[0.98, 0.84, 0.18], [0.90, 0.94, 0.98], [0.98, 0.72, 0.25], [0.22, 0.82, 0.35]], dtype=np.float32)

    for s0 in range(0, N, chunk_size):
        s1 = min(N, s0 + chunk_size)
        Rc = R_f[s0:s1]
        xc = x_f[s0:s1]
        Xsc = X_stat_f[s0:s1]
        Xdc = X_dyn_f[s0:s1]
        B = s1 - s0

        # World-frame rays: d_w = R^T d
        dw = np.einsum("bij,mi->bmj", Rc, d)  # (B, M, 3)
        wx, wy, wz = dw[..., 0], dw[..., 1], dw[..., 2]

        # 1. Far-field skybox (r = inf -> z_buf = 1e6, kappa = 0)
        dot_sun = np.clip(dw @ sun_w, 0.0, 1.0)
        dot_neb = np.clip(dw @ neb_w, 0.0, 1.0)
        rgb_r = 0.20 + 0.20 * (0.5 + 0.5 * wz) + 0.12 * np.sin(2.5 * wx + 1.4 * wy) + 0.55 * (dot_sun ** 6) + 0.35 * (dot_neb ** 4)
        rgb_g = 0.28 + 0.24 * np.exp(-3.0 * wz * wz) + 0.10 * np.cos(2.3 * wy - 1.5 * wz) + 0.48 * (dot_sun ** 6) + 0.15 * (dot_neb ** 4)
        rgb_b = 0.52 + 0.22 * (0.5 - 0.5 * wz) + 0.10 * np.sin(2.4 * wz + 1.8 * wx) + 0.20 * (dot_sun ** 6) + 0.45 * (dot_neb ** 4)
        z_buf = np.full((B, M), 1e6, dtype=np.float32)
        sem = np.zeros((B, M), dtype=np.uint8)

        # 2. Textured static floor plane z_world = FLOOR_Z
        # x_z + s * wz = FLOOR_Z => s = (FLOOR_Z - x_z) / wz  (valid when wz < -0.02 and s in (0, 22))
        s_fl = (FLOOR_Z - xc[:, 2:3]) / np.where(wz < -0.02, wz, -1.0)
        hit_fl = (wz < -0.02) & (s_fl > 0.1) & (s_fl < 22.0)
        hx = xc[:, 0:1] + s_fl * wx
        hy = xc[:, 1:2] + s_fl * wy
        # Crisp multi-scale floor tile + sinusoidal wood/stone texture so parallax has rich local gradient everywhere!
        tile = (((np.floor(hx * 1.4) + np.floor(hy * 1.4)) % 2.0) == 0).astype(np.float32)
        wave = 0.5 + 0.5 * np.sin(4.2 * hx) * np.cos(4.2 * hy)
        fog = np.exp(-0.085 * np.clip(s_fl, 0.0, 25.0))
        fl_r = (0.34 + 0.32 * tile + 0.14 * wave) * fog + (1.0 - fog) * rgb_r
        fl_g = (0.32 + 0.26 * tile + 0.16 * (1.0 - wave)) * fog + (1.0 - fog) * rgb_g
        fl_b = (0.28 + 0.20 * (1.0 - tile) + 0.12 * wave) * fog + (1.0 - fog) * rgb_b

        upd_fl = hit_fl & (s_fl < z_buf)
        z_buf = np.where(upd_fl, s_fl, z_buf)
        rgb_r = np.where(upd_fl, fl_r, rgb_r)
        rgb_g = np.where(upd_fl, fl_g, rgb_g)
        rgb_b = np.where(upd_fl, fl_b, rgb_b)
        sem = np.where(upd_fl, 1, sem)

        # 3. Four static textured 3D landmarks (world-fixed spheres)
        for m in range(N_STATIC):
            rad = float(STATIC_RADII[m])
            pc_w = Xsc[:, m, :] - xc  # (B, 3) vector from camera to sphere in world frame
            bp = np.einsum("bmj,bj->bm", dw, pc_w)
            cn2 = np.sum(pc_w * pc_w, axis=-1, keepdims=True)
            disc = bp * bp - (cn2 - rad * rad)
            hit = (bp > 0.0) & (disc > 0.0)
            s_hit = np.where(hit, bp - np.sqrt(np.maximum(disc, 0.0)), 1e6)
            upd = hit & (s_hit < z_buf)
            if np.any(upd):
                hit_w = xc[:, None, :] + s_hit[..., None] * dw
                nw = (hit_w - Xsc[:, m : m + 1, :]) / rad
                nw = nw / (np.linalg.norm(nw, axis=-1, keepdims=True) + 1e-8)
                lamb = 0.30 + 0.70 * np.clip(nw @ sun_w, 0.0, 1.0)
                ang = np.arctan2(nw[..., 1], nw[..., 0])
                pat = (np.sin((4.5 + m) * nw[..., 2]) * np.cos((4.0 + m) * ang) > 0.0).astype(np.float32)
                cA, cB = PALETTE_A[m], PALETTE_B[m]
                sr = (cA[0] * pat + cB[0] * (1.0 - pat)) * lamb
                sg = (cA[1] * pat + cB[1] * (1.0 - pat)) * lamb
                sb = (cA[2] * pat + cB[2] * (1.0 - pat)) * lamb
                z_buf = np.where(upd, s_hit, z_buf)
                rgb_r = np.where(upd, sr, rgb_r)
                rgb_g = np.where(upd, sg, rgb_g)
                rgb_b = np.where(upd, sb, rgb_b)
                sem = np.where(upd, 2, sem)

        # 4. Moving foreground distractor sphere (distinct cyan/lime stripes)
        pd_w = Xdc - xc
        bp = np.einsum("bmj,bj->bm", dw, pd_w)
        cn2 = np.sum(pd_w * pd_w, axis=-1, keepdims=True)
        disc = bp * bp - (cn2 - DYN_RADIUS * DYN_RADIUS)
        hit = (bp > 0.0) & (disc > 0.0)
        s_hit = np.where(hit, bp - np.sqrt(np.maximum(disc, 0.0)), 1e6)
        upd = hit & (s_hit < z_buf)
        if np.any(upd):
            hit_w = xc[:, None, :] + s_hit[..., None] * dw
            nw = (hit_w - Xdc[:, None, :]) / DYN_RADIUS
            nw = nw / (np.linalg.norm(nw, axis=-1, keepdims=True) + 1e-8)
            lamb = 0.30 + 0.70 * np.clip(nw @ sun_w, 0.0, 1.0)
            pat = (np.sin(7.0 * nw[..., 2]) > 0.0).astype(np.float32)
            sr = (0.10 * pat + 0.22 * (1.0 - pat)) * lamb
            sg = (0.92 * pat + 0.98 * (1.0 - pat)) * lamb
            sb = (0.88 * pat + 0.38 * (1.0 - pat)) * lamb
            z_buf = np.where(upd, s_hit, z_buf)
            rgb_r = np.where(upd, sr, rgb_r)
            rgb_g = np.where(upd, sg, rgb_g)
            rgb_b = np.where(upd, sb, rgb_b)
            sem = np.where(upd, 3, sem)

        rgb = np.stack([rgb_r, rgb_g, rgb_b], axis=1)
        imgs[s0:s1] = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8).reshape(B, 3, h, w)
        # Ground-truth metric inverse depth kappa* = 1/r* (0.0 for skybox!)
        kappa = np.where(z_buf < 1e5, 1.0 / np.maximum(z_buf, 0.25), 0.0).astype(np.float32)
        inv_depth[s0:s1] = kappa.reshape(B, h, w)
        sem_mask[s0:s1] = sem.reshape(B, h, w)

    return (
        imgs.reshape(n_eps, n_steps, 3, h, w),
        inv_depth.reshape(n_eps, n_steps, h, w),
        sem_mask.reshape(n_eps, n_steps, h, w),
    )


def colorize_disparity(k: np.ndarray, vmax: float = 0.60) -> np.ndarray:
    """Viridis-like perceptual colormap for metric inverse depth kappa in [0, vmax]."""
    t = np.clip(k / vmax, 0.0, 1.0)
    r = np.clip(1.6 * t - 0.35, 0.0, 1.0) ** 1.2 * 0.98 + 0.08 * (1.0 - t)
    g = np.clip(np.sin(np.pi * (t ** 0.85)) * 0.85 + 0.15 * t, 0.0, 1.0)
    b = np.clip(0.35 + 0.55 * np.sin(np.pi * (t + 0.15)) - 0.55 * t, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def save_preview(imgs_ep, kappa_ep, out_png: Path):
    steps = [0, 5, 10, 15]
    scale = 4
    tw, th = W * scale, H * scale
    pad = 12
    canvas = Image.new("RGB", (4 * tw + 5 * pad, 2 * th + 3 * pad + 24), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for j, t in enumerate(steps):
        x0 = pad + j * (tw + pad)
        rgb = np.transpose(imgs_ep[t], (1, 2, 0))
        disp = colorize_disparity(kappa_ep[t])
        canvas.paste(Image.fromarray(rgb).resize((tw, th), Image.Resampling.NEAREST), (x0, pad + 18))
        canvas.paste(Image.fromarray(disp).resize((tw, th), Image.Resampling.NEAREST), (x0, 2 * pad + th + 18))
        draw.text((x0 + 4, 4), f"t={t} (RGB top / GT disp bottom)", fill=(20, 24, 34))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def main():
    t0 = time.time()
    out_dir = ROOT / "paper_se3_360jepa/data"
    out_dir.mkdir(parents=True, exist_ok=True)
    rays = make_sphere_rays(H, W)

    rng_tr = np.random.default_rng(20261241)
    rng_va = np.random.default_rng(20261242)
    rng_te = np.random.default_rng(20261243)

    tp_tr_sim = simulate_dense_episodes(rng_tr, 100, 20, False)
    tp_va_sim = simulate_dense_episodes(rng_va, 25, 20, False)
    tp_te_sim = simulate_dense_episodes(rng_te, 35, 20, False)
    pr_tr_sim = simulate_dense_episodes(rng_tr, 100, 20, True)
    pr_te_sim = simulate_dense_episodes(rng_te, 35, 20, True)

    tp_tr_imgs, tp_tr_kap, tp_tr_sem = render_dense_split(tp_tr_sim, rays)
    tp_va_imgs, tp_va_kap, tp_va_sem = render_dense_split(tp_va_sim, rays)
    tp_te_imgs, tp_te_kap, tp_te_sem = render_dense_split(tp_te_sim, rays)
    pr_tr_imgs, pr_tr_kap, pr_tr_sem = render_dense_split(pr_tr_sim, rays)
    pr_te_imgs, pr_te_kap, pr_te_sem = render_dense_split(pr_te_sim, rays)

    np.savez_compressed(
        out_dir / "dense360_train_val.npz",
        tp_tr_imgs=tp_tr_imgs, tp_tr_kap=tp_tr_kap, tp_tr_sem=tp_tr_sem, tp_tr_R=tp_tr_sim["R"], tp_tr_x=tp_tr_sim["x_w"],
        tp_va_imgs=tp_va_imgs, tp_va_kap=tp_va_kap, tp_va_sem=tp_va_sem, tp_va_R=tp_va_sim["R"], tp_va_x=tp_va_sim["x_w"],
        pr_tr_imgs=pr_tr_imgs, pr_tr_kap=pr_tr_kap, pr_tr_sem=pr_tr_sem, pr_tr_R=pr_tr_sim["R"], pr_tr_x=pr_tr_sim["x_w"],
    )
    np.savez_compressed(
        out_dir / "dense360_test.npz",
        tp_te_imgs=tp_te_imgs, tp_te_kap=tp_te_kap, tp_te_sem=tp_te_sem, tp_te_R=tp_te_sim["R"], tp_te_x=tp_te_sim["x_w"],
        pr_te_imgs=pr_te_imgs, pr_te_kap=pr_te_kap, pr_te_sem=pr_te_sem, pr_te_R=pr_te_sim["R"], pr_te_x=pr_te_sim["x_w"],
    )

    save_preview(tp_va_imgs[0], tp_va_kap[0], ROOT / "paper_se3_360jepa/figures/dense360_preview.png")

    fracs = {
        "sky": round(float(np.mean(tp_tr_sem == 0)), 4),
        "floor": round(float(np.mean(tp_tr_sem == 1)), 4),
        "static_4_objs": round(float(np.mean(tp_tr_sem == 2)), 4),
        "dyn_distractor": round(float(np.mean(tp_tr_sem == 3)), 4),
    }
    stats = {
        "generation_sec": round(time.time() - t0, 2),
        "resolution": [3, H, W],
        "semantic_pixel_fracs": fracs,
        "kappa_mean_std_max": [round(float(tp_tr_kap.mean()), 4), round(float(tp_tr_kap.std()), 4), round(float(tp_tr_kap.max()), 4)],
    }
    (out_dir / "dense360_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
