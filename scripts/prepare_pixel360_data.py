#!/usr/bin/env python3
"""Procedural 360-degree Equirectangular RGB Dataset for Tier 2 Pixel-Parallax Gate.

Generates physically exact ray-traced 24x48 RGB equirectangular panoramas under two regimes:
  1. `translation_parallax` (SE(3)): 3D ego-rotation + 3D ego-translation
  2. `pure_rotation`        (SO(3)): identical 3D ego-rotation, zero translation (dt = 0)

Scene components on the full unit sphere S^2:
  - Rich far-field celestial skybox (r = infinity, rotates with R_t, zero translation parallax)
  - Two slow drifting non-rigid cloud/aurora patches on S^2 (AR(1) rho=0.97, decoupled from ego-motion)
  - One near-field textured 3D landmark sphere (physical radius R_obj = 0.55 m, finite metric depth
    r_t in [1.8, 4.8] m, Lambertian shading + spherical stripe texture, exact ray-sphere intersection)

Saves:
  - Train + Val splits to `results/pixel360_pilot/shared_data/pixel360_train_val.npz`
  - Independent Held-Out Test split to `results/pixel360_pilot/shared_data/pixel360_test.npz`
  - Visual contact sheet PNG to `results/pixel360_pilot/sample_panoramas.png`
  - Dataset + Supervised Pixel CNN Oracle preflight stats to `results/pixel360_pilot/preflight_oracle.json`
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H, W = 24, 48
R_OBJ = 1.05
R_MIN, R_MAX = 2.0, 4.6


def rodrigues_batch(w: np.ndarray) -> np.ndarray:
    """Batch Rodrigues formula: w (..., 3) -> R (..., 3, 3)."""
    theta = np.linalg.norm(w, axis=-1, keepdims=True)
    safe = np.where(theta > 1e-8, theta, 1.0)
    k = w / safe
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = np.zeros_like(kx)
    K = np.stack(
        [
            np.stack([z, -kz, ky], axis=-1),
            np.stack([kz, z, -kx], axis=-1),
            np.stack([-ky, kx, z], axis=-1),
        ],
        axis=-2,
    )
    I = np.broadcast_to(np.eye(3, dtype=w.dtype), K.shape)
    st = np.sin(theta)[..., None]
    ct = np.cos(theta)[..., None]
    R = I + st * K + (1.0 - ct) * (K @ K)
    small = (theta[..., 0] <= 1e-8)[..., None, None]
    return np.where(small, I, R)


def make_sphere_rays(h: int = H, w: int = W) -> np.ndarray:
    """Equirectangular unit rays d_ij in camera body frame: shape (H, W, 3)."""
    phi = np.linspace(-np.pi, np.pi, w, endpoint=False, dtype=np.float32) + np.pi / w
    theta = np.linspace(np.pi / 2, -np.pi / 2, h, endpoint=False, dtype=np.float32) - np.pi / (2 * h)
    # Center elevation bins symmetrically inside (-pi/2, pi/2)
    theta = (np.arange(h, dtype=np.float32) + 0.5) / h
    theta = (0.5 - theta) * np.pi  # +pi/2 (top) to -pi/2 (bottom)
    ph, th = np.meshgrid(phi, theta)
    dx = np.cos(th) * np.cos(ph)
    dy = np.cos(th) * np.sin(ph)
    dz = np.sin(th)
    return np.stack([dx, dy, dz], axis=-1).astype(np.float32)  # (H, W, 3)


def random_so3(rng: np.random.Generator, n: int) -> np.ndarray:
    """Uniform random SO(3) matrices via QR decomposition of Gaussian matrices."""
    A = rng.standard_normal((n, 3, 3)).astype(np.float32)
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diagonal(R, axis1=-2, axis2=-1))
    signs = np.where(signs == 0, 1.0, signs)
    Q = Q * signs[:, None, :]
    det = np.linalg.det(Q)
    Q[:, :, 0] *= det[:, None]
    return Q.astype(np.float32)


def sample_unit_vec(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    v = rng.standard_normal((*shape, 3)).astype(np.float32)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def simulate_episodes(
    rng: np.random.Generator,
    n_eps: int,
    n_steps: int,
    pure_rotation: bool = False,
) -> dict[str, np.ndarray]:
    """Simulate camera ego-motion (R_t, p_t, clouds) in SE(3) or SO(3)."""
    R_all = np.zeros((n_eps, n_steps, 3, 3), dtype=np.float32)
    p_all = np.zeros((n_eps, n_steps, 3), dtype=np.float32)
    c1_all = np.zeros((n_eps, n_steps, 3), dtype=np.float32)
    c2_all = np.zeros((n_eps, n_steps, 3), dtype=np.float32)
    dw_all = np.zeros((n_eps, n_steps - 1, 3), dtype=np.float32)
    dt_all = np.zeros((n_eps, n_steps - 1, 3), dtype=np.float32)

    R_cur = random_so3(rng, n_eps)
    r0 = rng.uniform(R_MIN, R_MAX, size=(n_eps, 1)).astype(np.float32)
    p_cur = sample_unit_vec(rng, (n_eps,)) * r0
    c1_cur = sample_unit_vec(rng, (n_eps,))
    c2_cur = sample_unit_vec(rng, (n_eps,))

    # Smooth ego-velocity state for realistic trajectories
    w_vel = rng.normal(0.0, 0.06, size=(n_eps, 3)).astype(np.float32)
    t_vel = rng.normal(0.0, 0.14, size=(n_eps, 3)).astype(np.float32)

    for t in range(n_steps):
        R_all[:, t] = R_cur
        p_all[:, t] = p_cur
        c1_all[:, t] = c1_cur
        c2_all[:, t] = c2_cur
        if t == n_steps - 1:
            break

        # Smooth AR(1) ego-rotation (~0.10 rad/step)
        w_vel = 0.65 * w_vel + rng.normal(0.0, 0.055, size=(n_eps, 3)).astype(np.float32)
        dw = np.clip(w_vel, -0.22, 0.22)
        dR = rodrigues_batch(dw)

        if pure_rotation:
            dt = np.zeros((n_eps, 3), dtype=np.float32)
        else:
            # Smooth 3D ego-translation with gentle radial confinement so r_t stays in [R_MIN, R_MAX]
            t_vel = 0.55 * t_vel + rng.normal(0.0, 0.19, size=(n_eps, 3)).astype(np.float32)
            r_cur = np.linalg.norm(p_cur, axis=-1, keepdims=True)
            p_hat = p_cur / (r_cur + 1e-8)
            # Soft boundary nudge on dt along p_hat (p_next = dR @ (p_cur - dt))
            pull = np.where(r_cur < R_MIN + 0.35, -0.22, np.where(r_cur > R_MAX - 0.35, 0.22, 0.0))
            dt = np.clip(t_vel + pull * p_hat, -0.45, 0.45)
            # Ensure p_next stays strictly inside [1.45, 5.2]
            p_cand = p_cur - dt
            r_cand = np.linalg.norm(p_cand, axis=-1, keepdims=True)
            too_close = r_cand < 1.50
            if np.any(too_close):
                dt = np.where(too_close, -0.15 * p_hat, dt)

        # Body-frame update:
        # World skybox ray d_world = R_t^T d_cam  =>  R_{t+1} = dR @ R_t
        # Near-field landmark: p_{t+1} = dR @ (p_t - dt)
        R_next = dR @ R_cur
        p_next = np.einsum("nij,nj->ni", dR, p_cur - dt)

        # Slow drifting clouds in camera/world frame (decoupled AR(1) random walk on S^2, rho~0.97)
        c1_next = c1_cur + rng.normal(0.0, 0.075, size=(n_eps, 3)).astype(np.float32)
        c1_next /= np.linalg.norm(c1_next, axis=-1, keepdims=True) + 1e-8
        c2_next = c2_cur + rng.normal(0.0, 0.075, size=(n_eps, 3)).astype(np.float32)
        c2_next /= np.linalg.norm(c2_next, axis=-1, keepdims=True) + 1e-8

        dw_all[:, t] = dw
        dt_all[:, t] = dt
        R_cur, p_cur, c1_cur, c2_cur = R_next, p_next, c1_next, c2_next

    return {
        "R": R_all,
        "p": p_all,
        "c1": c1_all,
        "c2": c2_all,
        "dw": dw_all,
        "dt": dt_all,
    }


def render_frames_batch(
    R: np.ndarray,
    p: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    rays: np.ndarray,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, float]:
    """Exact vectorized ray-traced 360-deg equirectangular RGB renderer.

    Args:
      R:  (N, 3, 3) camera orientation matrices
      p:  (N, 3)    near-field sphere center in camera frame
      c1: (N, 3)    cloud 1 unit direction in camera frame
      c2: (N, 3)    cloud 2 unit direction in camera frame
      rays: (H, W, 3) unit camera rays

    Returns:
      imgs: (N, 3, H, W) uint8 RGB frames
      mean_sphere_frac: average fraction of pixels occupied by the near-field landmark
    """
    N = R.shape[0]
    h, w, _ = rays.shape
    M = h * w
    d = rays.reshape(M, 3)  # (M, 3)

    imgs = np.empty((N, 3, h, w), dtype=np.uint8)
    sphere_hits_total = 0.0

    # Fixed celestial beacons in world frame (unit vectors)
    sun_w = np.array([0.70, 0.50, 0.5099], dtype=np.float32)
    neb1_w = np.array([-0.65, 0.60, -0.4664], dtype=np.float32)
    neb2_w = np.array([0.15, -0.88, 0.4507], dtype=np.float32)

    for s0 in range(0, N, chunk_size):
        s1 = min(N, s0 + chunk_size)
        Rc = R[s0:s1]  # (B, 3, 3)
        pc = p[s0:s1]  # (B, 3)
        c1c = c1[s0:s1]  # (B, 3)
        c2c = c2[s0:s1]  # (B, 3)
        B = s1 - s0

        # World-frame rays: d_w[b, m, :] = R_b^T @ d[m, :]  => einsum("bij,mi->bmj", Rc, d)
        dw = np.einsum("bij,mi->bmj", Rc, d)  # (B, M, 3)
        wx, wy, wz = dw[..., 0], dw[..., 1], dw[..., 2]

        # 1. Rich multi-frequency far-field skybox (r = infinity, depends ONLY on R_t)
        # Horizon + vertical gradient + longitudinal/latitudinal bands + 3 directional beacons
        sky_r = 0.22 + 0.18 * (0.5 + 0.5 * wz) + 0.14 * np.sin(2.0 * wx + 1.1 * wy)
        sky_g = 0.28 + 0.22 * np.exp(-3.5 * wz * wz) + 0.12 * np.cos(2.0 * wy - 1.3 * wz)
        sky_b = 0.46 + 0.24 * (0.5 - 0.5 * wz) + 0.12 * np.sin(2.0 * wz + 1.5 * wx)

        dot_sun = np.clip(dw @ sun_w, 0.0, 1.0)
        dot_n1 = np.clip(dw @ neb1_w, 0.0, 1.0)
        dot_n2 = np.clip(dw @ neb2_w, 0.0, 1.0)

        sun_glow = (dot_sun ** 6) * 0.65
        n1_glow = (dot_n1 ** 4) * 0.45
        n2_glow = (dot_n2 ** 4) * 0.40

        rgb_r = sky_r + sun_glow * 1.0 + n1_glow * 0.85 + n2_glow * 0.15
        rgb_g = sky_g + sun_glow * 0.82 + n1_glow * 0.25 + n2_glow * 0.80
        rgb_b = sky_b + sun_glow * 0.35 + n1_glow * 0.70 + n2_glow * 0.90

        # 2. Slow drifting non-rigid clouds / aurora patches (high-area slow distractors)
        dot_c1 = np.einsum("bmj,bj->bm", np.broadcast_to(d[None, :, :], (B, M, 3)), c1c)
        dot_c2 = np.einsum("bmj,bj->bm", np.broadcast_to(d[None, :, :], (B, M, 3)), c2c)
        w_c1 = 0.42 * np.exp(-4.0 * np.maximum(0.0, 1.0 - dot_c1))
        w_c2 = 0.38 * np.exp(-4.5 * np.maximum(0.0, 1.0 - dot_c2))
        rgb_r = rgb_r * (1.0 - w_c1) + 0.92 * w_c1 + 0.22 * w_c2
        rgb_g = rgb_g * (1.0 - w_c1) + 0.90 * w_c1 + 0.78 * w_c2
        rgb_b = rgb_b * (1.0 - w_c1) + 0.95 * w_c1 + 0.62 * w_c2

        # 3. Exact ray-sphere intersection with smooth anti-aliased edge for continuous depth cues
        # Ray x(s) = s * d; sphere |s*d - p|^2 = R_OBJ^2
        # Perpendicular miss distance from sphere center to ray: perp_dist = sqrt(|p|^2 - (d.p)^2)
        b_proj = np.einsum("mj,bj->bm", d, pc)  # (B, M)
        p_norm2 = np.sum(pc * pc, axis=-1, keepdims=True)  # (B, 1)
        p_norm = np.sqrt(p_norm2)
        perp2 = np.maximum(p_norm2 - b_proj * b_proj, 0.0)
        perp = np.sqrt(perp2)
        # Angular half-pixel width at distance p_norm (~pi/H * p_norm) for realistic sensor PSF anti-aliasing
        aa_w = (0.55 * np.pi / float(h)) * p_norm
        alpha = np.where(b_proj > 0.0, np.clip((R_OBJ + 0.5 * aa_w - perp) / (aa_w + 1e-6), 0.0, 1.0), 0.0)
        sphere_hits_total += float(np.sum(alpha > 0.5))

        disc = np.maximum(R_OBJ * R_OBJ - perp2, 0.0)
        s_hit = np.where(b_proj > 0.0, b_proj - np.sqrt(disc), 0.0)  # (B, M)
        x_hit = s_hit[..., None] * d[None, :, :]  # (B, M, 3)
        n_cam = (x_hit - pc[:, None, :]) / R_OBJ  # (B, M, 3)
        n_cam = n_cam / (np.linalg.norm(n_cam, axis=-1, keepdims=True) + 1e-8)
        # World-frame normal for rigid world-fixed landmark texture & sun lighting
        n_w = np.einsum("bij,bmi->bmj", Rc, n_cam)
        lambert = 0.32 + 0.68 * np.clip(n_w @ sun_w, 0.0, 1.0)
        # Distinct high-contrast red/gold latitude-longitude texture on the near-field sphere
        band = (np.sin(4.5 * n_w[..., 2]) * np.cos(4.0 * np.arctan2(n_w[..., 1], n_w[..., 0])) > 0.0).astype(
            np.float32
        )
        obj_r = (0.96 * band + 0.98 * (1.0 - band)) * lambert
        obj_g = (0.14 * band + 0.78 * (1.0 - band)) * lambert
        obj_b = (0.12 * band + 0.10 * (1.0 - band)) * lambert

        rgb_r = (1.0 - alpha) * rgb_r + alpha * obj_r
        rgb_g = (1.0 - alpha) * rgb_g + alpha * obj_g
        rgb_b = (1.0 - alpha) * rgb_b + alpha * obj_b

        rgb = np.stack([rgb_r, rgb_g, rgb_b], axis=1)  # (B, 3, M)
        rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        imgs[s0:s1] = rgb.reshape(B, 3, h, w)

    mean_frac = sphere_hits_total / float(N * M)
    return imgs, mean_frac


def build_split(rng: np.random.Generator, n_eps: int, n_steps: int, pure_rotation: bool, rays: np.ndarray):
    sim = simulate_episodes(rng, n_eps, n_steps, pure_rotation=pure_rotation)
    N = n_eps * n_steps
    imgs, mean_frac = render_frames_batch(
        sim["R"].reshape(N, 3, 3),
        sim["p"].reshape(N, 3),
        sim["c1"].reshape(N, 3),
        sim["c2"].reshape(N, 3),
        rays,
    )
    imgs = imgs.reshape(n_eps, n_steps, 3, H, W)
    return {
        "imgs": imgs,
        "R": sim["R"],
        "p": sim["p"],
        "c1": sim["c1"],
        "c2": sim["c2"],
        "dw": sim["dw"],
        "dt": sim["dt"],
        "mean_sphere_frac": mean_frac,
    }


class EquirectCircularConv(nn.Module):
    """360-degree aware Conv2d: circular azimuth padding, replicate elevation padding."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (1, 1, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, 1, 1), mode="replicate")
        return self.conv(x)


class Pixel360Encoder(nn.Module):
    """360-degree spherical ConvNet with fixed camera-ray positional encoding & circular padding."""

    def __init__(self, latent_dim: int = 9):
        super().__init__()
        rays = make_sphere_rays(H, W).transpose(2, 0, 1)  # (3, H, W)
        self.register_buffer("rays_pos", torch.from_numpy(rays).unsqueeze(0))  # (1, 3, H, W)
        self.conv = nn.Sequential(
            EquirectCircularConv(6, 24, stride=1),
            nn.GELU(),
            EquirectCircularConv(24, 32, stride=2),
            nn.GELU(),
            EquirectCircularConv(32, 48, stride=2),
            nn.GELU(),
            EquirectCircularConv(48, 64, stride=2),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pos = self.rays_pos.expand(x.shape[0], -1, -1, -1)
        h = self.conv(torch.cat([x, pos], dim=1))
        feat = torch.cat([h.mean(dim=(-2, -1)), h.amax(dim=(-2, -1))], dim=-1)
        return self.head(feat)


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2)) + 1e-12
    return 1.0 - ss_res / ss_tot


def run_supervised_pixel_oracle(tr_imgs: np.ndarray, tr_p: np.ndarray, va_imgs: np.ndarray, va_p: np.ndarray):
    """Verify that single-frame 24x48 RGB pixels cleanly contain 3D position p_t and metric depth r_t."""
    torch.manual_seed(0)
    enc = Pixel360Encoder(latent_dim=4)  # predicts (px, py, pz, r)
    opt = torch.optim.Adam(enc.parameters(), lr=3e-3)

    x_tr = torch.from_numpy(tr_imgs.reshape(-1, 3, H, W)).float() / 255.0
    p_tr = tr_p.reshape(-1, 3)
    r_tr = np.linalg.norm(p_tr, axis=-1, keepdims=True)
    y_tr = torch.from_numpy(np.concatenate([p_tr, r_tr], axis=-1)).float()

    x_va = torch.from_numpy(va_imgs.reshape(-1, 3, H, W)).float() / 255.0
    p_va = va_p.reshape(-1, 3)
    r_va = np.linalg.norm(p_va, axis=-1)

    N = x_tr.shape[0]
    t0 = time.time()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600)
    for step in range(600):
        idx = torch.randint(0, N, (256,))
        pred = enc(x_tr[idx])
        loss = F.mse_loss(pred, y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        va_pred = enc(x_va).numpy()
    pos_r2 = r2_score_np(p_va, va_pred[:, :3])
    depth_direct_r2 = r2_score_np(r_va, va_pred[:, 3])
    depth_from_norm_r2 = r2_score_np(r_va, np.linalg.norm(va_pred[:, :3], axis=-1))
    depth_rmse = float(np.sqrt(np.mean((r_va - va_pred[:, 3]) ** 2)))
    return {
        "train_sec": round(time.time() - t0, 2),
        "val_pos3d_r2": round(pos_r2, 4),
        "val_depth_direct_r2": round(depth_direct_r2, 4),
        "val_depth_from_pos_norm_r2": round(depth_from_norm_r2, 4),
        "val_depth_rmse": round(depth_rmse, 4),
        "encoder_params_9d": sum(p.numel() for p in Pixel360Encoder(9).parameters()),
    }


def _write_png_rgb(rgb: np.ndarray, path: Path) -> None:
    """Minimal zero-dependency RGB PNG writer (rgb: H x W x 3 uint8)."""
    import struct
    import zlib

    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def save_contact_sheet(imgs_ep: np.ndarray, p_ep: np.ndarray, out_png: Path) -> None:
    """Save 6 frames from 1 translation_parallax episode as an upscaled 2x3 RGB PNG contact sheet."""
    steps = [0, 7, 14, 21, 28, 35]
    scale = 4
    pad = 6
    th, tw = H * scale, W * scale
    canvas = np.full((2 * th + 3 * pad, 3 * tw + 4 * pad, 3), 24, dtype=np.uint8)
    for idx, t in enumerate(steps):
        r_i, c_i = divmod(idx, 3)
        im = np.transpose(imgs_ep[t], (1, 2, 0))
        up = np.repeat(np.repeat(im, scale, axis=0), scale, axis=1)
        y0 = pad + r_i * (th + pad)
        x0 = pad + c_i * (tw + pad)
        canvas[y0 : y0 + th, x0 : x0 + tw] = up
    _write_png_rgb(canvas, out_png)


def main():
    t0 = time.time()
    out_dir = Path("results/pixel360_pilot")
    data_dir = out_dir / "shared_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rays = make_sphere_rays(H, W)
    rng_tr = np.random.default_rng(20261218)
    rng_va = np.random.default_rng(20261219)
    rng_te = np.random.default_rng(20261220)

    # 180 train / 45 val / 55 test episodes x 40 steps = 7,200 / 1,800 / 2,200 frames per regime
    tp_tr = build_split(rng_tr, 180, 40, pure_rotation=False, rays=rays)
    tp_va = build_split(rng_va, 45, 40, pure_rotation=False, rays=rays)
    tp_te = build_split(rng_te, 55, 40, pure_rotation=False, rays=rays)

    pr_tr = build_split(rng_tr, 180, 40, pure_rotation=True, rays=rays)
    pr_va = build_split(rng_va, 45, 40, pure_rotation=True, rays=rays)
    pr_te = build_split(rng_te, 55, 40, pure_rotation=True, rays=rays)

    # Compute pixel-level 1-step autocorrelation (measures raw temporal smoothness of pixels)
    def pixel_lag1_r2(imgs):
        f0 = imgs[:, :-1].astype(np.float32).reshape(-1, 3 * H * W) / 255.0
        f1 = imgs[:, 1:].astype(np.float32).reshape(-1, 3 * H * W) / 255.0
        return round(r2_score_np(f1, f0), 4)

    np.savez_compressed(
        data_dir / "pixel360_train_val.npz",
        tp_tr_imgs=tp_tr["imgs"],
        tp_tr_R=tp_tr["R"],
        tp_tr_p=tp_tr["p"],
        tp_tr_c1=tp_tr["c1"],
        tp_tr_c2=tp_tr["c2"],
        tp_tr_dw=tp_tr["dw"],
        tp_tr_dt=tp_tr["dt"],
        tp_va_imgs=tp_va["imgs"],
        tp_va_R=tp_va["R"],
        tp_va_p=tp_va["p"],
        tp_va_c1=tp_va["c1"],
        tp_va_c2=tp_va["c2"],
        tp_va_dw=tp_va["dw"],
        tp_va_dt=tp_va["dt"],
        pr_tr_imgs=pr_tr["imgs"],
        pr_tr_R=pr_tr["R"],
        pr_tr_p=pr_tr["p"],
        pr_tr_c1=pr_tr["c1"],
        pr_tr_c2=pr_tr["c2"],
        pr_tr_dw=pr_tr["dw"],
        pr_tr_dt=pr_tr["dt"],
        pr_va_imgs=pr_va["imgs"],
        pr_va_R=pr_va["R"],
        pr_va_p=pr_va["p"],
        pr_va_c1=pr_va["c1"],
        pr_va_c2=pr_va["c2"],
        pr_va_dw=pr_va["dw"],
        pr_va_dt=pr_va["dt"],
    )

    np.savez_compressed(
        data_dir / "pixel360_test.npz",
        tp_te_imgs=tp_te["imgs"],
        tp_te_R=tp_te["R"],
        tp_te_p=tp_te["p"],
        tp_te_c1=tp_te["c1"],
        tp_te_c2=tp_te["c2"],
        tp_te_dw=tp_te["dw"],
        tp_te_dt=tp_te["dt"],
        pr_te_imgs=pr_te["imgs"],
        pr_te_R=pr_te["R"],
        pr_te_p=pr_te["p"],
        pr_te_c1=pr_te["c1"],
        pr_te_c2=pr_te["c2"],
        pr_te_dw=pr_te["dw"],
        pr_te_dt=pr_te["dt"],
    )

    save_contact_sheet(tp_va["imgs"][0], tp_va["p"][0], out_dir / "sample_panoramas.png")

    oracle_tp = run_supervised_pixel_oracle(tp_tr["imgs"], tp_tr["p"], tp_va["imgs"], tp_va["p"])
    oracle_pr = run_supervised_pixel_oracle(pr_tr["imgs"], pr_tr["p"], pr_va["imgs"], pr_va["p"])

    stats = {
        "generation_sec": round(time.time() - t0, 2),
        "resolution": [3, H, W],
        "landmark_radius_m": R_OBJ,
        "depth_range_m": [R_MIN, R_MAX],
        "splits_eps_x_steps": {"train": [180, 40], "val": [45, 40], "test": [55, 40]},
        "translation_parallax": {
            "mean_landmark_pixel_frac": round(tp_tr["mean_sphere_frac"], 4),
            "pixel_lag1_identity_r2": pixel_lag1_r2(tp_va["imgs"]),
            "depth_mean_std": [
                round(float(np.linalg.norm(tp_tr["p"], axis=-1).mean()), 3),
                round(float(np.linalg.norm(tp_tr["p"], axis=-1).std()), 3),
            ],
            "supervised_pixel_oracle": oracle_tp,
        },
        "pure_rotation": {
            "mean_landmark_pixel_frac": round(pr_tr["mean_sphere_frac"], 4),
            "pixel_lag1_identity_r2": pixel_lag1_r2(pr_va["imgs"]),
            "depth_mean_std": [
                round(float(np.linalg.norm(pr_tr["p"], axis=-1).mean()), 3),
                round(float(np.linalg.norm(pr_tr["p"], axis=-1).std()), 3),
            ],
            "supervised_pixel_oracle": oracle_pr,
        },
    }
    (out_dir / "preflight_oracle.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
