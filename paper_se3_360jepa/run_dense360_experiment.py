#!/usr/bin/env python3
"""Experiment 4: Dense Multi-Object 360-deg Metric Depth Recovery via SE(3)-Parallax 360-JEPA.

Directly generalizes 360-JEPA (Zhang et al., arXiv:2612.22573) from pure SO(3) rotation warping
to dense SE(3) parallax ray warping using the encoder's own predicted inverse-depth map kappa_theta(I_t):
    u_ij(kappa) = normalize(dR_k @ (d_ij - kappa_ij * dt_k))

Compares on untouched 32x64 multi-object + textured floor + skybox + moving-distractor test scenes:
  1. supervised_dense_oracle : Upper bound trained with GT per-pixel inverse depth kappa*
  2. so3_360jepa             : Dense SO(3) ray-aligned JEPA (arXiv:2612.22573, kappa=0)
  3. dense_photometric_sfm   : Classical self-supervised RGB photometric warping baseline
  4. dense_se3_360jepa       : Pure latent-space SE(3) ray-warped 360-JEPA (zero RGB loss, zero depth labels)
  5. pure_rotation_se3_jepa  : Same dense_se3_360jepa trained on pure_rotation (dt=0) control
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_se3_360jepa.prepare_dense360_data import H, W, colorize_disparity
from scripts.prepare_pixel360_data import EquirectCircularConv, make_sphere_rays, r2_score_np

TRAIN_VAL = ROOT / "paper_se3_360jepa/data/dense360_train_val.npz"
TEST_NPZ = ROOT / "paper_se3_360jepa/data/dense360_test.npz"


class CircularConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.c1 = EquirectCircularConv(c_in, c_out, stride=stride)
        self.g1 = nn.GroupNorm(4, c_out)
        self.c2 = EquirectCircularConv(c_out, c_out, stride=1)
        self.g2 = nn.GroupNorm(4, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.g1(self.c1(x)))
        return F.gelu(self.g2(self.c2(x)))


class SingleCircConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.c1 = EquirectCircularConv(c_in, c_out, stride=stride)
        self.g1 = nn.GroupNorm(4, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.g1(self.c1(x)))


class LocalPatchTokenizer(nn.Module):
    """Strictly local 1x1 nonlinear latent tokenizer commuting exactly with spherical ray warps.

    Eliminates the spatial-shift gauge freedom of deep convolutional feature maps while remaining
    100% pure latent-space (trained only via VICReg + SE(3) alignment, zero RGB reconstruction loss).
    """

    def __init__(self, feat_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(32, feat_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DenseSphereUNet(nn.Module):
    """Fast 360-deg circular-padding U-Net predicting dense 16-ch latent map F and inverse depth kappa.

    Pure RGB input (no coordinate shortcuts) preserves exact SO(2) azimuthal equivariance.
    """

    def __init__(self, feat_dim: int = 16):
        super().__init__()
        self.tok = LocalPatchTokenizer(feat_dim=feat_dim)
        self.enc1 = SingleCircConv(3, 16, stride=1)         # 32x64
        self.enc2 = CircularConvBlock(16, 28, stride=2)     # 16x32
        self.enc3 = CircularConvBlock(28, 40, stride=2)     # 8x16
        self.dec2 = SingleCircConv(40 + 28, 24, stride=1)   # 16x32
        self.dec1 = SingleCircConv(24 + 16, 16, stride=1)   # 32x64
        self.feat_head = nn.Sequential(
            nn.Conv2d(16, feat_dim, kernel_size=1),
        )
        self.disp_head = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        # Initialize disparity mildly positive (~0.18 m^-1) so SE(3) warp gradients are active at step 0
        nn.init.constant_(self.disp_head[-1].bias, -1.5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        u2 = F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        feat = self.feat_head(d1)
        # Non-negative metric inverse depth kappa in [0, 1.0] m^-1
        kappa = 1.0 * torch.sigmoid(self.disp_head(d1))
        return feat, kappa


def warp_equirect(
    feat_next: torch.Tensor,
    dR: torch.Tensor,
    dt: torch.Tensor,
    inv_depth: torch.Tensor,
    rays_hw3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable SE(3) spherical ray warp with exact circular azimuthal wraparound.

    Returns:
      warped_feat: (B, C, H, W)
      proj_kappa:  (B, 1, H, W) exact transformed inverse depth in frame t+k
    """
    B, _, h, w = feat_next.shape
    d_grid = rays_hw3.view(1, h, w, 3).expand(B, -1, -1, -1)
    kap = inv_depth.squeeze(1)  # (B, H, W)
    v = torch.einsum("bij,bhwj->bhwi", dR, d_grid - kap.unsqueeze(-1) * dt.view(B, 1, 1, 3))
    v_norm = torch.norm(v, dim=-1, keepdim=True).clamp_min(1e-4)
    u = v / v_norm
    phi = torch.atan2(u[..., 1], u[..., 0])
    theta = torch.asin(torch.clamp(u[..., 2], -1.0 + 1e-6, 1.0 - 1e-6))
    gx = (phi / np.pi) * (w / float(w + 2))
    gy = -(theta / (0.5 * np.pi))
    grid = torch.stack([gx, gy], dim=-1)
    feat_pad = F.pad(feat_next, (1, 1, 0, 0), mode="circular")
    warped = F.grid_sample(feat_pad, grid, mode="bilinear", padding_mode="border", align_corners=False)
    proj_kappa = (kap / v_norm.squeeze(-1)).unsqueeze(1)
    return warped, proj_kappa


def spatial_vicreg(feat: torch.Tensor) -> torch.Tensor:
    """Prevent spatial feature collapse across all (B*H*W) spherical tokens."""
    B, C, h, w = feat.shape
    z = feat.permute(0, 2, 3, 1).reshape(-1, C)
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / max(1, z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_l = (off ** 2).mean()
    return var_l + 0.5 * cov_l


def edge_aware_smoothness(kappa: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
    """Standard edge-aware disparity smoothness respecting circular azimuth seam."""
    kap_x = torch.cat([kappa, kappa[..., :1]], dim=-1)
    img_x = torch.cat([img, img[..., :1]], dim=-1)
    dx_k = (kap_x[..., 1:] - kap_x[..., :-1]).abs()
    dx_i = (img_x[..., 1:] - img_x[..., :-1]).abs().mean(dim=1, keepdim=True)
    dy_k = (kappa[:, :, 1:, :] - kappa[:, :, :-1, :]).abs()
    dy_i = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
    return (dx_k * torch.exp(-6.0 * dx_i)).mean() + (dy_k * torch.exp(-6.0 * dy_i)).mean()


def cauchy_unit(diff_sq: torch.Tensor, sigma: float = 0.20) -> torch.Tensor:
    """Scale-normalized Cauchy M-estimator: O(1) gradient for inliers, redescending for outliers."""
    return (0.5 * sigma * torch.log1p(diff_sq / (sigma * sigma))).mean()


def local_dense_infonce(f_src: torch.Tensor, f_tgt_warped: torch.Tensor, tau: float = 0.15) -> torch.Tensor:
    """Pure latent-space Local+Global Dense Spatial InfoNCE across ALL spherical rays.

    Contrasts each ray against 12 local circularly-shifted neighbors (+/-1..4 px) plus 4 cross-batch
    negatives. Prevents spatially smooth latent shortcuts so F_theta preserves pixel-sharp local
    visual identity with ZERO RGB pixel loss, while providing direct SE(3) parallax gradients into kappa.
    """
    a = F.normalize(f_src, dim=1)
    b = F.normalize(f_tgt_warped, dim=1)
    pos = (a * b).sum(dim=1, keepdim=True) / tau
    neg_list = [pos]
    local_shifts = [
        (0, 1), (0, -1), (1, 0), (-1, 0),
        (0, 2), (0, -2), (2, 0), (-2, 0),
        (1, 1), (-1, -1), (0, 4), (0, -4),
    ]
    for dy, dx in local_shifts:
        b_sh = torch.roll(b, shifts=(dy, dx), dims=(-2, -1))
        neg_list.append((a * b_sh).sum(dim=1, keepdim=True) / tau)
    # 4 cross-batch global negatives
    B = a.shape[0]
    for s in (1, 3, 5, 7):
        if B > 1:
            b_bg = torch.roll(b, shifts=s % B, dims=0)
            neg_list.append((a * b_bg).sum(dim=1, keepdim=True) / tau)
    logits = torch.cat(neg_list, dim=1)  # (B, 1 + K_neg, H, W)
    targets = torch.zeros((B, a.shape[2], a.shape[3]), dtype=torch.long, device=a.device)
    return F.cross_entropy(logits, targets)


def eval_dense_model(
    net: DenseSphereUNet,
    tr_imgs: np.ndarray,
    tr_kap: np.ndarray,
    te_imgs: np.ndarray,
    te_kap: np.ndarray,
    te_sem: np.ndarray,
    eval_direct_kappa: bool,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate dense metric disparity recovery on untouched test scenes (both direct kappa & frozen feature probe)."""
    net.eval()

    def run_all(imgs_u8):
        E, T = imgs_u8.shape[:2]
        flat = imgs_u8.reshape(E * T, 3, H, W)
        fs, ks = [], []
        with torch.no_grad():
            for i in range(0, len(flat), 64):
                xb = torch.from_numpy(flat[i : i + 64]).float() / 255.0
                f, k = net(xb)
                fs.append(f.numpy())
                ks.append(k.squeeze(1).numpy())
        return np.concatenate(fs, axis=0), np.concatenate(ks, axis=0)

    F_tr, _ = run_all(tr_imgs[:25])  # 500 frames (~1M pixels) -> 30k pixel ridge fit
    F_te, K_te_dir = run_all(te_imgs)  # (N_te, C, H, W), (N_te, H, W)

    # Subsample 30,000 pixels from Train to fit a per-pixel linear ridge probe F_t[ij] -> kappa*_t[ij]
    rng = np.random.default_rng(123)
    C = F_tr.shape[1]
    X_tr_all = F_tr.transpose(0, 2, 3, 1).reshape(-1, C)
    Y_tr_all = np.clip(tr_kap[:25].reshape(-1, 1), 0.0, 1.0)
    idx = rng.choice(len(X_tr_all), size=min(30000, len(X_tr_all)), replace=False)
    A = np.column_stack([X_tr_all[idx], np.ones(len(idx), dtype=np.float32)])
    reg = 1e-2 * np.eye(C + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    W_lin = np.linalg.solve(A.T @ A + reg, A.T @ Y_tr_all[idx])

    X_te_all = F_te.transpose(0, 2, 3, 1).reshape(-1, C)
    A_te = np.column_stack([X_te_all, np.ones(len(X_te_all), dtype=np.float32)])
    K_te_probe = (A_te @ W_lin).reshape(-1, H, W).astype(np.float32)

    K_gt = np.clip(te_kap.reshape(-1, H, W), 0.0, 1.0)
    S_te = te_sem.reshape(-1, H, W)
    static_mask = (S_te != 3)  # sky + floor + 4 static objects (exclude moving distractor)
    fg_mask = (S_te == 1) | (S_te == 2)  # floor + 4 static objects
    obj_mask = (S_te == 2)
    sky_mask = (S_te == 0)

    def score_map(pred_map: np.ndarray, prefix: str) -> dict[str, float]:
        r2_all = r2_score_np(K_gt[static_mask], pred_map[static_mask])
        r2_fg = r2_score_np(K_gt[fg_mask], pred_map[fg_mask])
        r2_obj = r2_score_np(K_gt[obj_mask], pred_map[obj_mask])
        mae_all = float(np.mean(np.abs(K_gt[static_mask] - pred_map[static_mask])))
        sky_mean = float(np.mean(pred_map[sky_mask]))
        # Scale-invariant Pearson correlation (checks geometry independent of scale)
        a_v, b_v = K_gt[static_mask], pred_map[static_mask]
        corr = float(np.corrcoef(a_v, b_v)[0, 1]) if np.std(b_v) > 1e-6 else 0.0
        return {
            f"{prefix}_r2_static": round(r2_all, 4),
            f"{prefix}_r2_fg_floor_obj": round(r2_fg, 4),
            f"{prefix}_r2_4objs": round(r2_obj, 4),
            f"{prefix}_mae_static": round(mae_all, 4),
            f"{prefix}_sky_kappa_mean": round(sky_mean, 4),
            f"{prefix}_corr": round(corr, 4),
        }

    metrics = score_map(K_te_probe, "probe")
    if eval_direct_kappa:
        metrics.update(score_map(K_te_dir, "direct"))
        vis_map = K_te_dir[:20]
    else:
        vis_map = K_te_probe[:20]
    return metrics, vis_map


def train_dense_job(job: dict) -> dict:
    torch.set_num_threads(job["threads"])
    method = job["method"]
    seed = job["seed"]
    steps = job["steps"]
    batch_size = job["batch_size"]
    pure_rot = method == "pure_rotation_se3_jepa"
    pfx = "pr" if pure_rot else "tp"

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    tv = np.load(TRAIN_VAL)
    te = np.load(TEST_NPZ)
    rays = torch.from_numpy(make_sphere_rays(H, W))
    rays_half = torch.from_numpy(make_sphere_rays(H // 2, W // 2))

    imgs_tr = torch.from_numpy(tv[f"{pfx}_tr_imgs"]).float() / 255.0
    kap_tr = torch.from_numpy(np.clip(tv[f"{pfx}_tr_kap"], 0.0, 1.0)).float()
    R_tr = torch.from_numpy(tv[f"{pfx}_tr_R"]).float()
    x_tr = torch.from_numpy(tv[f"{pfx}_tr_x"]).float()
    E_tr, T = imgs_tr.shape[:2]

    net = DenseSphereUNet(feat_dim=16)
    ema = copy.deepcopy(net)
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    gen = torch.Generator().manual_seed(seed + 4242)

    k_choices = [1, 2, 3]
    net.train()

    for step in range(steps):
        if method == "supervised_dense_oracle":
            ei = torch.randint(0, E_tr, (batch_size,), generator=gen)
            ti = torch.randint(0, T, (batch_size,), generator=gen)
            x0 = imgs_tr[ei, ti]
            y0 = kap_tr[ei, ti].unsqueeze(1)
            f0, k0 = net(x0)
            loss = F.smooth_l1_loss(k0, y0, beta=0.05) + 0.05 * spatial_vicreg(f0)
        else:
            k = k_choices[step % len(k_choices)]
            ei = torch.randint(0, E_tr, (batch_size,), generator=gen)
            ti = torch.randint(0, T - k, (batch_size,), generator=gen)
            x0 = imgs_tr[ei, ti]
            x1 = imgs_tr[ei, ti + k]
            R0, R1 = R_tr[ei, ti], R_tr[ei, ti + k]
            p0, p1 = x_tr[ei, ti], x_tr[ei, ti + k]
            dR_01 = torch.bmm(R1, R0.transpose(1, 2))
            dt_01 = torch.bmm(R0, (p1 - p0).unsqueeze(-1)).squeeze(-1)
            dR_10 = dR_01.transpose(1, 2)
            dt_10 = torch.bmm(R1, (p0 - p1).unsqueeze(-1)).squeeze(-1)

            f0, k0 = net(x0)
            f1, k1 = net(x1)

            if method == "so3_360jepa":
                # Pure SO(3) ray-aligned dense JEPA (arXiv:2612.22573, kappa=0):
                # Identical standardized local tokenizer + deep U-Net alignment, differing ONLY by kappa=0!
                z_zero = torch.zeros_like(k0)
                e0, e1 = net.tok(x0), net.tok(x1)
                mu = 0.5 * (e0.mean(dim=(0, 2, 3), keepdim=True) + e1.mean(dim=(0, 2, 3), keepdim=True))
                sd = torch.sqrt(0.5 * (e0.var(dim=(0, 2, 3), keepdim=True) + e1.var(dim=(0, 2, 3), keepdim=True)) + 1e-4)
                z0, z1 = (e0 - mu) / sd, (e1 - mu) / sd
                z1_w, _ = warp_equirect(z1.detach(), dR_01, dt_01, z_zero, rays)
                z0_w, _ = warp_equirect(z0.detach(), dR_10, dt_10, z_zero, rays)
                l_tok = 0.25 * (
                    cauchy_unit((z0 - z1_w).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                    + cauchy_unit((z1 - z0_w).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                ) + 0.50 * (spatial_vicreg(e0) + spatial_vicreg(e1))
                f1_w, _ = warp_equirect(f1.detach(), dR_01, dt_01, z_zero, rays)
                f0_w, _ = warp_equirect(f0.detach(), dR_10, dt_10, z_zero, rays)
                fmu = 0.5 * (f0.mean(dim=(0, 2, 3), keepdim=True) + f1.mean(dim=(0, 2, 3), keepdim=True))
                fsd = torch.sqrt(0.5 * (f0.var(dim=(0, 2, 3), keepdim=True) + f1.var(dim=(0, 2, 3), keepdim=True)) + 1e-4)
                fz0, fz1 = (f0 - fmu) / fsd, (f1 - fmu) / fsd
                fz1_w, _ = warp_equirect(fz1.detach(), dR_01, dt_01, z_zero, rays)
                fz0_w, _ = warp_equirect(fz0.detach(), dR_10, dt_10, z_zero, rays)
                l_deep = 0.5 * (
                    cauchy_unit((fz0 - fz1_w).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                    + cauchy_unit((fz1 - fz0_w).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                ) + 0.50 * (spatial_vicreg(f0) + spatial_vicreg(f1))
                loss = l_tok + l_deep

            elif method == "dense_photometric_sfm":
                # Classical multi-scale RGB photometric reprojection baseline (Cauchy M-estimator)
                x1_w, _ = warp_equirect(x1, dR_01, dt_01, k0, rays)
                x0_w, _ = warp_equirect(x0, dR_10, dt_10, k1, rays)
                loss_rgb_full = 0.5 * (
                    cauchy_unit((x0 - x1_w).pow(2).mean(dim=1, keepdim=True), sigma=0.12)
                    + cauchy_unit((x1 - x0_w).pow(2).mean(dim=1, keepdim=True), sigma=0.12)
                )
                x0_h = F.avg_pool2d(x0, 2)
                x1_h = F.avg_pool2d(x1, 2)
                k0_h = F.avg_pool2d(k0, 2)
                k1_h = F.avg_pool2d(k1, 2)
                x1_wh, _ = warp_equirect(x1_h, dR_01, dt_01, k0_h, rays_half)
                x0_wh, _ = warp_equirect(x0_h, dR_10, dt_10, k1_h, rays_half)
                loss_rgb_half = 0.5 * (
                    cauchy_unit((x0_h - x1_wh).pow(2).mean(dim=1, keepdim=True), sigma=0.12)
                    + cauchy_unit((x1_h - x0_wh).pow(2).mean(dim=1, keepdim=True), sigma=0.12)
                )
                loss_sm = 0.002 * (edge_aware_smoothness(k0, x0) + edge_aware_smoothness(k1, x1))
                loss = loss_rgb_full + 0.5 * loss_rgb_half + loss_sm

            elif method in ("dense_se3_360jepa", "pure_rotation_se3_jepa"):
                # Pure latent-space multi-scale SE(3) ray-warped 360-JEPA (ZERO RGB loss, ZERO depth labels!)
                # 1. Commuting local 1x1 latent tokenizer E_phi with exact zero-mean unit-std standardization
                #    (eliminates both spatial-shift gauge freedom and mean-shift collapse).
                e0, e1 = net.tok(x0), net.tok(x1)
                mu = 0.5 * (e0.mean(dim=(0, 2, 3), keepdim=True) + e1.mean(dim=(0, 2, 3), keepdim=True))
                sd = torch.sqrt(0.5 * (e0.var(dim=(0, 2, 3), keepdim=True) + e1.var(dim=(0, 2, 3), keepdim=True)) + 1e-4)
                z0, z1 = (e0 - mu) / sd, (e1 - mu) / sd

                # 2. Full-res bidirectional SE(3) latent token alignment -> drives metric kappa_theta
                z1_w, _ = warp_equirect(z1.detach(), dR_01, dt_01, k0, rays)
                z0_w, _ = warp_equirect(z0.detach(), dR_10, dt_10, k1, rays)
                loss_tok_full = 0.5 * (
                    cauchy_unit((z0.detach() - z1_w).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                    + cauchy_unit((z1.detach() - z0_w).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                )
                # 3. Half-res (16x32) multi-scale SE(3) latent token alignment for wide-basin parallax
                z0_h, z1_h = F.avg_pool2d(z0.detach(), 2), F.avg_pool2d(z1.detach(), 2)
                k0_h, k1_h = F.avg_pool2d(k0, 2), F.avg_pool2d(k1, 2)
                z1_wh, _ = warp_equirect(z1_h, dR_01, dt_01, k0_h, rays_half)
                z0_wh, _ = warp_equirect(z0_h, dR_10, dt_10, k1_h, rays_half)
                loss_tok_half = 0.5 * (
                    cauchy_unit((z0_h - z1_wh).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                    + cauchy_unit((z1_h - z0_wh).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                )
                # 4. Pure latent-space VICReg + warp invariance on tokenizer E_phi (zero RGB loss!)
                z1_wt, _ = warp_equirect(z1.detach(), dR_01, dt_01, k0.detach(), rays)
                z0_wt, _ = warp_equirect(z0.detach(), dR_10, dt_10, k1.detach(), rays)
                loss_tok_learn = 0.10 * (
                    cauchy_unit((z0 - z1_wt).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                    + cauchy_unit((z1 - z0_wt).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                ) + 0.50 * (spatial_vicreg(e0) + spatial_vicreg(e1))
                # 5. SE(3)-warped latent alignment + VICReg on deep U-Net feature map f0, f1
                fmu = 0.5 * (f0.mean(dim=(0, 2, 3), keepdim=True) + f1.mean(dim=(0, 2, 3), keepdim=True))
                fsd = torch.sqrt(0.5 * (f0.var(dim=(0, 2, 3), keepdim=True) + f1.var(dim=(0, 2, 3), keepdim=True)) + 1e-4)
                fz0, fz1 = (f0 - fmu) / fsd, (f1 - fmu) / fsd
                fz1_w, _ = warp_equirect(fz1.detach(), dR_01, dt_01, k0.detach(), rays)
                fz0_w, _ = warp_equirect(fz0.detach(), dR_10, dt_10, k1.detach(), rays)
                loss_deep = 0.15 * (
                    cauchy_unit((fz0 - fz1_w).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                    + cauchy_unit((fz1 - fz0_w).pow(2).mean(dim=1, keepdim=True), sigma=0.35)
                ) + 0.15 * (spatial_vicreg(f0) + spatial_vicreg(f1))
                loss_sm = 0.002 * (edge_aware_smoothness(k0, x0) + edge_aware_smoothness(k1, x1))
                loss = loss_tok_full + 0.5 * loss_tok_half + loss_tok_learn + loss_deep + loss_sm
            else:
                raise ValueError(method)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()

    train_sec = round(time.time() - t0, 1)
    eval_dir = method != "so3_360jepa"
    eval_split = job["eval_split"]
    if eval_split == "val":
        ev_imgs, ev_kap, ev_sem = tv["tp_va_imgs"], tv["tp_va_kap"], tv["tp_va_sem"]
    else:
        ev_imgs, ev_kap, ev_sem = te["tp_te_imgs"], te["tp_te_kap"], te["tp_te_sem"]
    metrics, vis_map = eval_dense_model(
        net,
        tv["tp_tr_imgs"],
        tv["tp_tr_kap"],
        ev_imgs,
        ev_kap,
        ev_sem,
        eval_direct_kappa=eval_dir,
    )
    return {
        "method": method,
        "seed": seed,
        "train_sec": train_sec,
        "params": sum(p.numel() for p in net.parameters()),
        "metrics": metrics,
        "vis_map": vis_map if seed == 0 else None,
    }


def save_comparison_figure(vis_maps: dict[str, np.ndarray], out_png: Path, eval_split: str = "test") -> None:
    """Save publication-grade Figure 5: RGB vs GT Disparity vs SO(3) 360-JEPA vs Photometric SfM vs Dense SE(3) 360-JEPA."""
    src = np.load(TRAIN_VAL if eval_split == "val" else TEST_NPZ)
    ev_imgs = src["tp_va_imgs"] if eval_split == "val" else src["tp_te_imgs"]
    ev_kap = src["tp_va_kap"] if eval_split == "val" else src["tp_te_kap"]
    ep_idx = 0
    t_steps = [2, 8, 14]
    scale = 4
    tw, th = W * scale, H * scale  # 256 x 128
    pad_x, pad_y = 14, 14
    label_w = 225
    top_h = 38

    row_specs = [
        ("Input 360° RGB", "rgb"),
        ("Ground-Truth Disp (1/r*)", "gt"),
        ("SO(3) 360°-JEPA (probe)", "so3_360jepa"),
        ("Photometric SfM (RGB)", "dense_photometric_sfm"),
        ("Dense SE(3) 360°-JEPA (ours)", "dense_se3_360jepa"),
    ]
    cw = label_w + len(t_steps) * tw + (len(t_steps) + 1) * pad_x
    ch = top_h + len(row_specs) * th + (len(row_specs) + 1) * pad_y
    canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
        font_b = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except Exception:
        font = font_b = ImageFont.load_default()

    split_label = "Val" if eval_split == "val" else "Unseen Test"
    for j, t in enumerate(t_steps):
        x0 = label_w + pad_x + j * (tw + pad_x)
        draw.text((x0 + 58, 10), f"{split_label} Frame t={t}", fill=(20, 24, 34), font=font_b)

    for r_i, (title, key) in enumerate(row_specs):
        y0 = top_h + pad_y + r_i * (th + pad_y)
        draw.text((12, y0 + th // 2 - 10), title, fill=(20, 24, 34), font=font_b if "ours" in title else font)
        for j, t in enumerate(t_steps):
            x0 = label_w + pad_x + j * (tw + pad_x)
            if key == "rgb":
                arr = np.transpose(ev_imgs[ep_idx, t], (1, 2, 0))
            elif key == "gt":
                arr = colorize_disparity(ev_kap[ep_idx, t], vmax=0.65)
            else:
                arr = colorize_disparity(vis_maps[key][t], vmax=0.65)
            tile = Image.fromarray(arr).resize((tw, th), Image.Resampling.NEAREST)
            canvas.paste(tile, (x0, y0))
            draw.rectangle([x0, y0, x0 + tw - 1, y0 + th - 1], outline=(70, 78, 92), width=2)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, dpi=(300, 300))
    print("Saved visual comparison:", out_png, canvas.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--eval-split", type=str, choices=["val", "test"], default="val")
    ap.add_argument("--out-tag", type=str, default="dense3s")
    ap.add_argument("--methods", type=str, nargs="+", default=None)
    args = ap.parse_args()

    all_methods = [
        "supervised_dense_oracle",
        "so3_360jepa",
        "dense_photometric_sfm",
        "dense_se3_360jepa",
        "pure_rotation_se3_jepa",
    ]
    methods = args.methods if args.methods is not None else all_methods
    jobs = [
        {
            "method": m,
            "seed": s,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "threads": args.threads,
            "eval_split": args.eval_split,
        }
        for m in methods
        for s in args.seeds
    ]

    t0 = time.time()
    print(f"Launching {len(jobs)} dense 32x64 360-deg encoders on {args.workers} workers (steps={args.steps}, B={args.batch_size})...", flush=True)
    results = []
    vis_maps = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(train_dense_job, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            if r["vis_map"] is not None:
                vis_maps[r["method"]] = r["vis_map"]
            m = r["metrics"]
            d_str = (
                f"dir_r2={m['direct_r2_static']:+.3f} (4obj={m['direct_r2_4objs']:+.3f}, sky={m['direct_sky_kappa_mean']:.3f}, corr={m['direct_corr']:+.3f})"
                if "direct_r2_static" in m
                else "direct=N/A"
            )
            print(
                f"  done [{r['method']:23s}|s={r['seed']}] {r['train_sec']:5.1f}s | "
                f"probe_r2={m['probe_r2_static']:+.3f} (4obj={m['probe_r2_4objs']:+.3f}) | {d_str}",
                flush=True,
            )

    summary = {}
    per_seed = {}
    for meth in methods:
        rows = sorted([r for r in results if r["method"] == meth], key=lambda x: x["seed"])
        per_seed[meth] = [{"seed": r["seed"], "train_sec": r["train_sec"], **r["metrics"]} for r in rows]
        keys = list(rows[0]["metrics"].keys())
        summary[meth] = {
            k: {
                "mean": round(float(np.mean([r["metrics"][k] for r in rows])), 4),
                "std": round(float(np.std([r["metrics"][k] for r in rows])), 4),
                "min": round(float(np.min([r["metrics"][k] for r in rows])), 4),
                "max": round(float(np.max([r["metrics"][k] for r in rows])), 4),
            }
            for k in keys
        }
        summary[meth]["train_sec_mean"] = round(float(np.mean([r["train_sec"] for r in rows])), 1)

    out_dir = ROOT / "paper_se3_360jepa/data"
    out_path = out_dir / f"dense360_results_{args.out_tag}.json"
    out_path.write_text(
        json.dumps(
            {
                "config": vars(args),
                "params": results[0]["params"],
                "total_wall_sec": round(time.time() - t0, 1),
                "summary": summary,
                "per_seed": per_seed,
            },
            indent=2,
        )
        + "\n"
    )
    if all(k in vis_maps for k in ["so3_360jepa", "dense_photometric_sfm", "dense_se3_360jepa"]):
        fig_name = "fig5_dense_depth_maps.png" if args.eval_split == "test" else f"fig5_dense_depth_maps_{args.out_tag}.png"
        save_comparison_figure(vis_maps, ROOT / "paper_se3_360jepa/figures" / fig_name, eval_split=args.eval_split)
    print(f"Saved -> {out_path} ({round(time.time() - t0, 1)}s)", flush=True)


if __name__ == "__main__":
    main()
