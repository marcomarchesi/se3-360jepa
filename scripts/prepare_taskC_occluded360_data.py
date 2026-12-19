#!/usr/bin/env python3
"""Prepare Unseen Task C: 360-deg Equirectangular Pixel Parallax with Dynamic Foreground Distractor & Z-Buffer Occlusion.

Novel obstacles unseen in Publisher A's Pixel-360 study:
  1. An independently moving foreground distractor sphere (q_dyn, radius 0.95m, cyan/emerald stripes)
     drifting in 3D independent of camera translation (violates rigid-world SE(3)).
  2. True z-buffer mutual occlusion between the dynamic foreground sphere and the static metric landmark.

Saves:
  - Train/Val split: results/nod_v2_benchmark/taskC_occluded360/shared_data/taskC_train_val.npz
  - Private Withheld Test: <scratch>/private_taskC_test/taskC_test.npz (strictly inaccessible to branches)
  - Contact sheet PNG + Oracle preflight JSON.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_pixel360_data import (
    H,
    W,
    Pixel360Encoder,
    _write_png_rgb,
    make_sphere_rays,
    r2_score_np,
    random_so3,
    rodrigues_batch,
    sample_unit_vec,
)

R_STATIC = 1.05
R_DYN = 0.95
R_MIN, R_MAX = 2.0, 4.6
PRIVATE_TEST_DIR = Path(
    "/Users/marcomarchesi/.gemini/antigravity/brain/e32c74b9-d483-40ad-88bf-01198a904509/scratch/private_taskC_test"
)


def simulate_taskC_episodes(
    rng: np.random.Generator,
    n_eps: int,
    n_steps: int,
    pure_rotation: bool = False,
) -> dict[str, np.ndarray]:
    R_all = np.zeros((n_eps, n_steps, 3, 3), dtype=np.float32)
    p_all = np.zeros((n_eps, n_steps, 3), dtype=np.float32)
    q_dyn_all = np.zeros((n_eps, n_steps, 3), dtype=np.float32)
    c1_all = np.zeros((n_eps, n_steps, 3), dtype=np.float32)
    c2_all = np.zeros((n_eps, n_steps, 3), dtype=np.float32)
    dw_all = np.zeros((n_eps, n_steps - 1, 3), dtype=np.float32)
    dt_all = np.zeros((n_eps, n_steps - 1, 3), dtype=np.float32)

    R_cur = random_so3(rng, n_eps)
    r0 = rng.uniform(R_MIN, R_MAX, size=(n_eps, 1)).astype(np.float32)
    p_cur = sample_unit_vec(rng, (n_eps,)) * r0

    # Dynamic foreground distractor sphere (independent 3D motion, starts nearby so occlusions happen!)
    rq0 = rng.uniform(1.9, 4.2, size=(n_eps, 1)).astype(np.float32)
    q_cur = sample_unit_vec(rng, (n_eps,)) * rq0
    q_vel = rng.normal(0.0, 0.22, size=(n_eps, 3)).astype(np.float32)

    c1_cur = sample_unit_vec(rng, (n_eps,))
    c2_cur = sample_unit_vec(rng, (n_eps,))

    w_vel = rng.normal(0.0, 0.06, size=(n_eps, 3)).astype(np.float32)
    t_vel = rng.normal(0.0, 0.14, size=(n_eps, 3)).astype(np.float32)

    for t in range(n_steps):
        R_all[:, t] = R_cur
        p_all[:, t] = p_cur
        q_dyn_all[:, t] = q_cur
        c1_all[:, t] = c1_cur
        c2_all[:, t] = c2_cur
        if t == n_steps - 1:
            break

        w_vel = 0.65 * w_vel + rng.normal(0.0, 0.055, size=(n_eps, 3)).astype(np.float32)
        dw = np.clip(w_vel, -0.22, 0.22)
        dR = rodrigues_batch(dw)

        if pure_rotation:
            dt = np.zeros((n_eps, 3), dtype=np.float32)
        else:
            t_vel = 0.55 * t_vel + rng.normal(0.0, 0.19, size=(n_eps, 3)).astype(np.float32)
            r_cur = np.linalg.norm(p_cur, axis=-1, keepdims=True)
            p_hat = p_cur / (r_cur + 1e-8)
            pull = np.where(r_cur < R_MIN + 0.35, -0.22, np.where(r_cur > R_MAX - 0.35, 0.22, 0.0))
            dt = np.clip(t_vel + pull * p_hat, -0.45, 0.45)
            p_cand = p_cur - dt
            too_close = np.linalg.norm(p_cand, axis=-1, keepdims=True) < 1.55
            if np.any(too_close):
                dt = np.where(too_close, -0.15 * p_hat, dt)

        R_next = dR @ R_cur
        p_next = np.einsum("nij,nj->ni", dR, p_cur - dt)

        # Independent dynamic distractor motion (drifts in 3D independently of dt, kept in [1.9, 4.4] m)
        q_vel = 0.72 * q_vel + rng.normal(0.0, 0.20, size=(n_eps, 3)).astype(np.float32)
        rq = np.linalg.norm(q_cur, axis=-1, keepdims=True)
        q_hat = q_cur / (rq + 1e-8)
        q_pull = np.where(rq < 2.1, 0.25, np.where(rq > 4.1, -0.25, 0.0))
        q_next = np.einsum("nij,nj->ni", dR, q_cur + np.clip(q_vel + q_pull * q_hat, -0.45, 0.45))

        c1_next = c1_cur + rng.normal(0.0, 0.075, size=(n_eps, 3)).astype(np.float32)
        c1_next /= np.linalg.norm(c1_next, axis=-1, keepdims=True) + 1e-8
        c2_next = c2_cur + rng.normal(0.0, 0.075, size=(n_eps, 3)).astype(np.float32)
        c2_next /= np.linalg.norm(c2_next, axis=-1, keepdims=True) + 1e-8

        dw_all[:, t] = dw
        dt_all[:, t] = dt
        R_cur, p_cur, q_cur, c1_cur, c2_cur = R_next, p_next, q_next, c1_next, c2_next

    return {
        "R": R_all,
        "p": p_all,
        "q_dyn": q_dyn_all,
        "c1": c1_all,
        "c2": c2_all,
        "dw": dw_all,
        "dt": dt_all,
    }


def render_taskC_frames(
    R: np.ndarray,
    p: np.ndarray,
    q_dyn: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    rays: np.ndarray,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, float, float, float]:
    N = R.shape[0]
    h, w, _ = rays.shape
    M = h * w
    d = rays.reshape(M, 3)

    imgs = np.empty((N, 3, h, w), dtype=np.uint8)
    static_hits = 0.0
    dyn_hits = 0.0
    occ_hits = 0.0

    sun_w = np.array([0.70, 0.50, 0.5099], dtype=np.float32)
    neb1_w = np.array([-0.65, 0.60, -0.4664], dtype=np.float32)
    neb2_w = np.array([0.15, -0.88, 0.4507], dtype=np.float32)

    for s0 in range(0, N, chunk_size):
        s1 = min(N, s0 + chunk_size)
        Rc = R[s0:s1]
        pc = p[s0:s1]
        qc = q_dyn[s0:s1]
        c1c = c1[s0:s1]
        c2c = c2[s0:s1]
        B = s1 - s0

        dw = np.einsum("bij,mi->bmj", Rc, d)
        wx, wy, wz = dw[..., 0], dw[..., 1], dw[..., 2]

        # 1. Far-field skybox (slightly distinct palette from Publisher A's Pixel-360)
        sky_r = 0.18 + 0.16 * (0.5 + 0.5 * wz) + 0.13 * np.sin(2.1 * wx - 1.0 * wy)
        sky_g = 0.24 + 0.20 * np.exp(-3.2 * wz * wz) + 0.11 * np.cos(1.9 * wy + 1.2 * wz)
        sky_b = 0.44 + 0.25 * (0.5 - 0.5 * wz) + 0.13 * np.sin(2.2 * wz - 1.4 * wx)

        dot_sun = np.clip(dw @ sun_w, 0.0, 1.0)
        dot_n1 = np.clip(dw @ neb1_w, 0.0, 1.0)
        dot_n2 = np.clip(dw @ neb2_w, 0.0, 1.0)
        rgb_r = sky_r + (dot_sun ** 6) * 0.60 + (dot_n1 ** 4) * 0.42 + (dot_n2 ** 4) * 0.12
        rgb_g = sky_g + (dot_sun ** 6) * 0.50 + (dot_n1 ** 4) * 0.18 + (dot_n2 ** 4) * 0.36
        rgb_b = sky_b + (dot_sun ** 6) * 0.22 + (dot_n1 ** 4) * 0.38 + (dot_n2 ** 4) * 0.42

        # 2. Slow drifting clouds
        dot_c1 = np.einsum("bmj,bj->bm", np.broadcast_to(d[None, :, :], (B, M, 3)), c1c)
        dot_c2 = np.einsum("bmj,bj->bm", np.broadcast_to(d[None, :, :], (B, M, 3)), c2c)
        w_c1 = 0.38 * np.exp(-4.0 * np.maximum(0.0, 1.0 - dot_c1))
        w_c2 = 0.34 * np.exp(-4.5 * np.maximum(0.0, 1.0 - dot_c2))
        rgb_r = rgb_r * (1.0 - w_c1) + 0.88 * w_c1 + 0.20 * w_c2
        rgb_g = rgb_g * (1.0 - w_c1) + 0.86 * w_c1 + 0.72 * w_c2
        rgb_b = rgb_b * (1.0 - w_c1) + 0.92 * w_c1 + 0.58 * w_c2

        # 3. Ray-sphere intersections for BOTH static landmark (p) and dynamic distractor (q)
        def intersect_sphere(center, radius):
            bp = np.einsum("mj,bj->bm", d, center)
            cn2 = np.sum(center * center, axis=-1, keepdims=True)
            cn = np.sqrt(cn2)
            perp2 = np.maximum(cn2 - bp * bp, 0.0)
            perp = np.sqrt(perp2)
            aa_w = (0.55 * np.pi / float(h)) * cn
            alpha = np.where(bp > 0.0, np.clip((radius + 0.5 * aa_w - perp) / (aa_w + 1e-6), 0.0, 1.0), 0.0)
            disc = np.maximum(radius * radius - perp2, 0.0)
            s_hit = np.where(bp > 0.0, bp - np.sqrt(disc), 1e6)
            x_hit = s_hit[..., None] * d[None, :, :]
            n_cam = (x_hit - center[:, None, :]) / radius
            n_cam = n_cam / (np.linalg.norm(n_cam, axis=-1, keepdims=True) + 1e-8)
            n_w = np.einsum("bij,bmi->bmj", Rc, n_cam)
            lambert = 0.32 + 0.68 * np.clip(n_w @ sun_w, 0.0, 1.0)
            return alpha, s_hit, n_w, lambert

        a_st, s_st, nw_st, lamb_st = intersect_sphere(pc, R_STATIC)
        a_dy, s_dy, nw_dy, lamb_dy = intersect_sphere(qc, R_DYN)

        # Static landmark: red/gold checkerboard
        band_st = (np.sin(4.5 * nw_st[..., 2]) * np.cos(4.0 * np.arctan2(nw_st[..., 1], nw_st[..., 0])) > 0.0).astype(np.float32)
        st_r = (0.96 * band_st + 0.98 * (1.0 - band_st)) * lamb_st
        st_g = (0.14 * band_st + 0.78 * (1.0 - band_st)) * lamb_st
        st_b = (0.12 * band_st + 0.10 * (1.0 - band_st)) * lamb_st

        # Dynamic distractor: cyan/emerald horizontal stripes
        band_dy = (np.sin(6.0 * nw_dy[..., 2]) > 0.0).astype(np.float32)
        dy_r = (0.12 * band_dy + 0.20 * (1.0 - band_dy)) * lamb_dy
        dy_g = (0.88 * band_dy + 0.95 * (1.0 - band_dy)) * lamb_dy
        dy_b = (0.86 * band_dy + 0.42 * (1.0 - band_dy)) * lamb_dy

        # Z-buffer compositing: draw farther sphere first, nearer sphere on top!
        dyn_in_front = s_dy < s_st
        occ_hits += float(np.sum((a_st > 0.5) & (a_dy > 0.5) & dyn_in_front))
        static_hits += float(np.sum((a_st > 0.5) & ~((a_dy > 0.5) & dyn_in_front)))
        dyn_hits += float(np.sum(a_dy > 0.5))

        # Farther layer then nearer layer per pixel
        r_st_first = (1.0 - a_st) * rgb_r + a_st * st_r
        g_st_first = (1.0 - a_st) * rgb_g + a_st * st_g
        b_st_first = (1.0 - a_st) * rgb_b + a_st * st_b
        r_st_then_dy = (1.0 - a_dy) * r_st_first + a_dy * dy_r
        g_st_then_dy = (1.0 - a_dy) * g_st_first + a_dy * dy_g
        b_st_then_dy = (1.0 - a_dy) * b_st_first + a_dy * dy_b

        r_dy_first = (1.0 - a_dy) * rgb_r + a_dy * dy_r
        g_dy_first = (1.0 - a_dy) * rgb_g + a_dy * dy_g
        b_dy_first = (1.0 - a_dy) * rgb_b + a_dy * dy_b
        r_dy_then_st = (1.0 - a_st) * r_dy_first + a_st * st_r
        g_dy_then_st = (1.0 - a_st) * g_dy_first + a_st * st_g
        b_dy_then_st = (1.0 - a_st) * b_dy_first + a_st * st_b

        out_r = np.where(dyn_in_front, r_st_then_dy, r_dy_then_st)
        out_g = np.where(dyn_in_front, g_st_then_dy, g_dy_then_st)
        out_b = np.where(dyn_in_front, b_st_then_dy, b_dy_then_st)

        rgb = np.stack([out_r, out_g, out_b], axis=1)
        imgs[s0:s1] = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8).reshape(B, 3, h, w)

    denom = float(N * M)
    return imgs, static_hits / denom, dyn_hits / denom, occ_hits / max(1.0, static_hits + occ_hits)


def build_split(rng, n_eps, n_steps, pure_rotation, rays):
    sim = simulate_taskC_episodes(rng, n_eps, n_steps, pure_rotation=pure_rotation)
    N = n_eps * n_steps
    imgs, st_f, dy_f, occ_f = render_taskC_frames(
        sim["R"].reshape(N, 3, 3),
        sim["p"].reshape(N, 3),
        sim["q_dyn"].reshape(N, 3),
        sim["c1"].reshape(N, 3),
        sim["c2"].reshape(N, 3),
        rays,
    )
    return {
        **sim,
        "imgs": imgs.reshape(n_eps, n_steps, 3, H, W),
        "static_pixel_frac": st_f,
        "dyn_pixel_frac": dy_f,
        "occlusion_frac_of_static": occ_f,
    }


def run_oracle(tr, va):
    torch.set_num_threads(8)
    torch.manual_seed(0)
    enc = Pixel360Encoder(latent_dim=4)
    opt = torch.optim.Adam(enc.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=500)
    x_tr = torch.from_numpy(tr["imgs"].reshape(-1, 3, H, W)).float() / 255.0
    p_tr = tr["p"].reshape(-1, 3)
    r_tr = np.linalg.norm(p_tr, axis=-1, keepdims=True)
    y_tr = torch.from_numpy(np.concatenate([p_tr, r_tr], axis=-1)).float()
    x_va = torch.from_numpy(va["imgs"].reshape(-1, 3, H, W)).float() / 255.0
    p_va = va["p"].reshape(-1, 3)
    r_va = np.linalg.norm(p_va, axis=-1)
    t0 = time.time()
    for _ in range(500):
        idx = torch.randint(0, len(x_tr), (192,))
        loss = F.mse_loss(enc(x_tr[idx]), y_tr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        pred = enc(x_va).numpy()
    return {
        "train_sec": round(time.time() - t0, 2),
        "val_pos3d_r2": round(r2_score_np(p_va, pred[:, :3]), 4),
        "val_depth_r2": round(r2_score_np(r_va, pred[:, 3]), 4),
        "val_depth_rmse": round(float(np.sqrt(np.mean((r_va - pred[:, 3]) ** 2))), 4),
    }


def main():
    t0 = time.time()
    out_dir = ROOT / "results/nod_v2_benchmark/taskC_occluded360"
    data_dir = out_dir / "shared_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    PRIVATE_TEST_DIR.mkdir(parents=True, exist_ok=True)

    rays = make_sphere_rays(H, W)
    rng_tr = np.random.default_rng(20261221)
    rng_va = np.random.default_rng(20261222)
    rng_te = np.random.default_rng(20261223)

    # 120 train / 35 val / 45 private test episodes x 32 steps
    tp_tr = build_split(rng_tr, 120, 32, False, rays)
    tp_va = build_split(rng_va, 35, 32, False, rays)
    tp_te = build_split(rng_te, 45, 32, False, rays)

    pr_tr = build_split(rng_tr, 120, 32, True, rays)
    pr_va = build_split(rng_va, 35, 32, True, rays)
    pr_te = build_split(rng_te, 45, 32, True, rays)

    np.savez_compressed(
        data_dir / "taskC_train_val.npz",
        tp_tr_imgs=tp_tr["imgs"], tp_tr_R=tp_tr["R"], tp_tr_p=tp_tr["p"], tp_tr_q_dyn=tp_tr["q_dyn"],
        tp_tr_c1=tp_tr["c1"], tp_tr_c2=tp_tr["c2"], tp_tr_dw=tp_tr["dw"], tp_tr_dt=tp_tr["dt"],
        tp_va_imgs=tp_va["imgs"], tp_va_R=tp_va["R"], tp_va_p=tp_va["p"], tp_va_q_dyn=tp_va["q_dyn"],
        tp_va_c1=tp_va["c1"], tp_va_c2=tp_va["c2"], tp_va_dw=tp_va["dw"], tp_va_dt=tp_va["dt"],
        pr_tr_imgs=pr_tr["imgs"], pr_tr_R=pr_tr["R"], pr_tr_p=pr_tr["p"], pr_tr_q_dyn=pr_tr["q_dyn"],
        pr_tr_c1=pr_tr["c1"], pr_tr_c2=pr_tr["c2"], pr_tr_dw=pr_tr["dw"], pr_tr_dt=pr_tr["dt"],
        pr_va_imgs=pr_va["imgs"], pr_va_R=pr_va["R"], pr_va_p=pr_va["p"], pr_va_q_dyn=pr_va["q_dyn"],
        pr_va_c1=pr_va["c1"], pr_va_c2=pr_va["c2"], pr_va_dw=pr_va["dw"], pr_va_dt=pr_va["dt"],
    )

    np.savez_compressed(
        PRIVATE_TEST_DIR / "taskC_test.npz",
        tp_te_imgs=tp_te["imgs"], tp_te_R=tp_te["R"], tp_te_p=tp_te["p"], tp_te_q_dyn=tp_te["q_dyn"],
        tp_te_c1=tp_te["c1"], tp_te_c2=tp_te["c2"], tp_te_dw=tp_te["dw"], tp_te_dt=tp_te["dt"],
        pr_te_imgs=pr_te["imgs"], pr_te_R=pr_te["R"], pr_te_p=pr_te["p"], pr_te_q_dyn=pr_te["q_dyn"],
        pr_te_c1=pr_te["c1"], pr_te_c2=pr_te["c2"], pr_te_dw=pr_te["dw"], pr_te_dt=pr_te["dt"],
    )

    # Save 2x3 contact sheet
    steps = [0, 6, 12, 18, 24, 30]
    scale, pad = 4, 6
    th, tw = H * scale, W * scale
    canvas = np.full((2 * th + 3 * pad, 3 * tw + 4 * pad, 3), 24, dtype=np.uint8)
    for idx, st in enumerate(steps):
        ri, ci = divmod(idx, 3)
        im = np.transpose(tp_va["imgs"][0, st], (1, 2, 0))
        up = np.repeat(np.repeat(im, scale, axis=0), scale, axis=1)
        canvas[pad + ri * (th + pad) : pad + ri * (th + pad) + th, pad + ci * (tw + pad) : pad + ci * (tw + pad) + tw] = up
    _write_png_rgb(canvas, out_dir / "sample_taskC_panoramas.png")

    oracle_tp = run_oracle(tp_tr, tp_va)
    stats = {
        "generation_sec": round(time.time() - t0, 2),
        "splits_eps_x_steps": {"train": [120, 32], "val": [35, 32], "private_test": [45, 32]},
        "translation_parallax": {
            "static_landmark_pixel_frac": round(tp_tr["static_pixel_frac"], 4),
            "dyn_distractor_pixel_frac": round(tp_tr["dyn_pixel_frac"], 4),
            "occlusion_frac_of_static": round(tp_tr["occlusion_frac_of_static"], 4),
            "supervised_oracle_val": oracle_tp,
        },
        "pure_rotation": {
            "static_landmark_pixel_frac": round(pr_tr["static_pixel_frac"], 4),
            "dyn_distractor_pixel_frac": round(pr_tr["dyn_pixel_frac"], 4),
            "occlusion_frac_of_static": round(pr_tr["occlusion_frac_of_static"], 4),
        },
    }
    (out_dir / "preflight_oracle.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
