#!/usr/bin/env python3
"""Experiment 6: Real-World Holo360D (ECCV 2026) Multi-Scene Indoor + Outdoor 360-deg Depth Benchmark.

Evaluates Dense SE(3)-Parallax 360-JEPA vs SO(3) 360-JEPA, pure-rotation control, classical
RGB Photometric SfM, and Supervised LiDAR Oracle on REAL-WORLD 64x128 equirectangular panoramas
from the official Holo360D train/test scene split (6 train scenes: 4 Indoor + 2 Outdoor;
3 completely unseen test scenes: 2 Indoor + 1 Outdoor), PLUS a real-world auto-exposure jitter
head-to-head ablation comparing RGB Photometric SfM vs per-frame standardized pure-latent JEPA.
"""

from __future__ import annotations

import argparse
import json
import math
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

from paper_se3_360jepa.prepare_dense360_data import colorize_disparity
from paper_se3_360jepa.prepare_holo360d_data import H, W
from paper_se3_360jepa.run_dense360_experiment import (
    CircularConvBlock,
    LocalPatchTokenizer,
    SingleCircConv,
    cauchy_unit,
    edge_aware_smoothness,
    spatial_vicreg,
    warp_equirect,
)
from scripts.prepare_pixel360_data import make_sphere_rays, r2_score_np

TRAIN_NPZ = ROOT / "paper_se3_360jepa/data/holo360d_real_train.npz"
TEST_NPZ = ROOT / "paper_se3_360jepa/data/holo360d_real_test.npz"
KAPPA_MAX = 2.0  # covers exact metric depth from 0.50m to infinity (outdoor sky = 0)


class IntrinsicLocalTokenizer(nn.Module):
    """Strictly pointwise 1x1 intrinsic-rank (d=4) commuting latent tokenizer for real JPEG panoramas.

    Matches the intrinsic color-chroma manifold of compressed real-world panoramas without forcing
    high-order polynomial channels that amplify JPEG noise on textureless walls, while commuting
    identically with spherical ray warps: E_phi(I o Phi) == E_phi(I) o Phi.
    """

    def __init__(self, tok_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(16, tok_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LocalConv3x3Tokenizer(nn.Module):
    """Non-pointwise 3x3 local-conv tokenizer ablation (violates Prop. 5 Part 3 warp commutation)."""

    def __init__(self, tok_dim: int = 8):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, kernel_size=3, padding=0)
        self.act = nn.GELU()
        self.c2 = nn.Conv2d(16, tok_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Circular horizontal padding + replicate vertical padding (equirectangular geometry)
        xp = F.pad(x, (1, 1, 0, 0), mode="circular")
        xp = F.pad(xp, (0, 0, 1, 1), mode="replicate")
        return self.c2(self.act(self.c1(xp)))


class RealSphereUNet(nn.Module):
    """Compact 4-scale 360-deg circular-padding U-Net for 64x128 real-world Holo360D panoramas."""

    def __init__(self, feat_dim: int = 16, tok_dim: int = 4, conv3x3_tok: bool = False):
        super().__init__()
        self.tok = LocalConv3x3Tokenizer(tok_dim=8) if conv3x3_tok else IntrinsicLocalTokenizer(tok_dim=tok_dim)
        self.enc1 = SingleCircConv(3, 16, stride=1)         # 64x128
        self.enc2 = CircularConvBlock(16, 28, stride=2)     # 32x64
        self.enc3 = CircularConvBlock(28, 40, stride=2)     # 16x32
        self.enc4 = CircularConvBlock(40, 48, stride=2)     # 8x16
        self.dec3 = SingleCircConv(48 + 40, 32, stride=1)   # 16x32
        self.dec2 = SingleCircConv(32 + 28, 24, stride=1)   # 32x64
        self.dec1 = SingleCircConv(24 + 16, 16, stride=1)   # 64x128
        self.feat_head = nn.Conv2d(16, feat_dim, kernel_size=1)
        self.disp_head = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        # Initialize disparity mildly positive (~0.35 m^-1, ~2.8m) so indoor+outdoor gradients are active
        nn.init.constant_(self.disp_head[-1].bias, -1.5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        u3 = F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        feat = self.feat_head(d1)
        kappa = KAPPA_MAX * torch.sigmoid(self.disp_head(d1))
        return feat, kappa


def per_frame_masked_std(e: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Zero-mean, unit-variance per-frame standardization across valid spatial rays.

    Eliminates mean-shift collapse AND confers invariance to per-frame camera auto-exposure shifts.
    """
    denom = mask.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    mu = (e * mask).sum(dim=(2, 3), keepdim=True) / denom
    var = (((e - mu) ** 2) * mask).sum(dim=(2, 3), keepdim=True) / denom
    return (e - mu) / torch.sqrt(var + 1e-4)


def masked_cauchy(diff_sq: torch.Tensor, mask: torch.Tensor, sigma: float) -> torch.Tensor:
    val = 0.5 * sigma * torch.log1p(diff_sq / (sigma * sigma))
    return (val * mask).sum() / mask.sum().clamp_min(1.0)


def circular_ssim_l1(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Monodepth2-style 0.85 * (1 - SSIM)/2 + 0.15 * L1 with circular azimuthal 3x3 pooling."""
    def _pool3(t: torch.Tensor) -> torch.Tensor:
        tp = F.pad(t, (1, 1, 0, 0), mode="circular")
        tp = F.pad(tp, (0, 0, 1, 1), mode="replicate")
        return F.avg_pool2d(tp, kernel_size=3, stride=1)

    mu_x = _pool3(x)
    mu_y = _pool3(y)
    sigma_x = (_pool3(x * x) - mu_x * mu_x).clamp_min(0.0)
    sigma_y = (_pool3(y * y) - mu_y * mu_y).clamp_min(0.0)
    sigma_xy = _pool3(x * y) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_n = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    ssim_d = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    ssim_loss = ((1.0 - ssim_n / ssim_d) * 0.5).clamp(0.0, 1.0)
    l1_loss = (x - y).abs()
    comb = (0.85 * ssim_loss + 0.15 * l1_loss).mean(dim=1, keepdim=True)
    return (comb * mask).sum() / mask.sum().clamp_min(1.0)


def apply_exposure_jitter(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Simulate real-world per-frame camera auto-exposure gain & brightness offset."""
    B = x.shape[0]
    gain = 0.60 + 0.90 * torch.rand((B, 1, 1, 1), generator=gen)  # [0.60, 1.50]
    bias = -0.12 + 0.24 * torch.rand((B, 1, 1, 1), generator=gen)  # [-0.12, +0.12]
    return torch.clamp(x * gain + bias, 0.0, 1.0)


def augment_azimuth_roll_pair(
    x0: torch.Tensor,
    x1: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    dR01: torch.Tensor,
    dt01: torch.Tensor,
    dR10: torch.Tensor,
    dt10: torch.Tensor,
    gen: torch.Generator,
):
    """Exact zero-blur O(2)_W circular azimuthal roll applied identically to frame pair & ego-motion."""
    B, _, h, w = x0.shape
    shifts = torch.randint(0, w, (B,), generator=gen)
    base = torch.arange(w).unsqueeze(0)
    idx = (base - shifts.unsqueeze(1)) % w  # (B, W)
    idx3 = idx[:, None, None, :].expand(B, 3, h, w)
    idx1 = idx[:, None, None, :].expand(B, 1, h, w)
    x0_r = torch.gather(x0, dim=-1, index=idx3)
    x1_r = torch.gather(x1, dim=-1, index=idx3)
    m0_r = torch.gather(m0, dim=-1, index=idx1)
    m1_r = torch.gather(m1, dim=-1, index=idx1)

    ang = shifts.float() * (2.0 * math.pi / w)
    c, s = torch.cos(ang), torch.sin(ang)
    Rz = torch.zeros(B, 3, 3)
    Rz[:, 0, 0] = c
    Rz[:, 0, 1] = -s
    Rz[:, 1, 0] = s
    Rz[:, 1, 1] = c
    Rz[:, 2, 2] = 1.0
    RzT = Rz.transpose(1, 2)

    dR01_r = torch.bmm(torch.bmm(Rz, dR01), RzT)
    dt01_r = torch.bmm(Rz, dt01.unsqueeze(-1)).squeeze(-1)
    dR10_r = torch.bmm(torch.bmm(Rz, dR10), RzT)
    dt10_r = torch.bmm(Rz, dt10.unsqueeze(-1)).squeeze(-1)
    return x0_r, x1_r, m0_r, m1_r, dR01_r, dt01_r, dR10_r, dt10_r


def masked_spatial_vicreg(feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Spatial VICReg computed strictly over valid (non-operator) rays."""
    valid = mask.squeeze(1) > 0.5
    z = feat.permute(0, 2, 3, 1)[valid]
    if z.shape[0] < 32:
        return feat.sum() * 0.0
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    cov = (zc.T @ zc) / max(1, zc.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_l = (off ** 2).mean()
    return var_l + 0.5 * cov_l


def eval_real_holo360d(
    net: RealSphereUNet,
    tr_npz: dict,
    te_npz: dict,
    eval_direct: bool,
    train_t_end: int = 80,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate strictly on (a) held-out future trajectory viewpoints (t>=80) and (b) completely unseen test scenes."""
    net.eval()

    def infer_batch(imgs_u8):
        flat = imgs_u8.reshape(-1, 3, H, W)
        fs, ks = [], []
        with torch.no_grad():
            for i in range(0, len(flat), 32):
                xb = torch.from_numpy(flat[i : i + 32]).float() / 255.0
                f, k = net(xb)
                fs.append(f.numpy())
                ks.append(k.squeeze(1).numpy())
        return np.concatenate(fs, axis=0), np.concatenate(ks, axis=0)

    # Fit standardized linear ridge probe strictly on Train (t < train_t_end) LiDAR-labeled frames
    tr_has = tr_npz["has_depth"][:, :train_t_end]
    tr_imgs_d = tr_npz["imgs"][:, :train_t_end][tr_has]
    tr_dep_d = tr_npz["depths"][:, :train_t_end][tr_has]
    tr_msk_d = tr_npz["masks"][:, :train_t_end][tr_has]
    F_tr, _ = infer_batch(tr_imgs_d)
    tr_valid = (tr_msk_d > 0) & np.isfinite(tr_dep_d) & (tr_dep_d > 0.25) & (tr_dep_d < 80.0)
    tr_kap_gt = np.where(tr_valid, np.clip(1.0 / np.clip(tr_dep_d, 0.25, 100.0), 0.0, KAPPA_MAX), 0.0)

    C = F_tr.shape[1]
    X_tr = F_tr.transpose(0, 2, 3, 1)[tr_valid]
    Y_tr = tr_kap_gt[tr_valid][:, None]
    f_mu = X_tr.mean(axis=0, keepdims=True)
    f_sd = X_tr.std(axis=0, keepdims=True) + 1e-4
    X_trn = (X_tr - f_mu) / f_sd
    rng = np.random.default_rng(2026)
    idx = rng.choice(len(X_trn), size=min(40000, len(X_trn)), replace=False)
    A = np.column_stack([X_trn[idx], np.ones(len(idx), dtype=np.float32)])
    reg = 50.0 * np.eye(C + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    W_lin = np.linalg.solve(A.T @ A + reg, A.T @ Y_tr[idx])

    def apply_probe(F_arr, shape_out):
        Xn = (F_arr.transpose(0, 2, 3, 1).reshape(-1, C) - f_mu) / f_sd
        A_e = np.column_stack([Xn, np.ones(len(Xn), dtype=np.float32)])
        return (A_e @ W_lin).reshape(shape_out).astype(np.float32)

    def score_split(pred_kap: np.ndarray, dep: np.ndarray, msk: np.ndarray, pfx: str) -> dict[str, float]:
        val = (msk > 0) & np.isfinite(dep) & (dep > 0.30) & (dep < 50.0)
        gt_k = np.where(val, np.clip(1.0 / np.clip(dep, 0.30, 100.0), 0.0, KAPPA_MAX), 0.0)
        gt_v = gt_k[val]
        pr_v = np.clip(pred_kap[val], 0.0, KAPPA_MAX)
        r2_all = r2_score_np(gt_v, pr_v)
        mae_all = float(np.mean(np.abs(gt_v - pr_v)))
        corr_all = float(np.corrcoef(gt_v, pr_v)[0, 1]) if np.std(pr_v) > 1e-6 else 0.0
        gt_d = np.clip(dep[val], 0.30, 25.0)
        pr_d = np.clip(1.0 / np.maximum(pr_v, 0.04), 0.30, 25.0)
        absrel = float(np.mean(np.abs(pr_d - gt_d) / gt_d))
        delta1 = float(np.mean(np.maximum(pr_d / gt_d, gt_d / pr_d) < 1.25))
        med_scale = float(np.median(gt_d) / max(np.median(pr_d), 1e-4))
        pr_d_sc = np.clip(pr_d * med_scale, 0.30, 25.0)
        delta1_sc = float(np.mean(np.maximum(pr_d_sc / gt_d, gt_d / pr_d_sc) < 1.25))
        return {
            f"{pfx}_r2": round(r2_all, 4),
            f"{pfx}_corr": round(corr_all, 4),
            f"{pfx}_mae": round(mae_all, 4),
            f"{pfx}_absrel": round(absrel, 4),
            f"{pfx}_delta1": round(delta1, 4),
            f"{pfx}_delta1_sc": round(delta1_sc, 4),
        }

    # 1. Held-out temporal future viewpoints (t >= train_t_end on the 6 real scenes)
    ho_has = tr_npz["has_depth"][:, train_t_end:]
    ho_imgs = tr_npz["imgs"][:, train_t_end:][ho_has]
    ho_dep = tr_npz["depths"][:, train_t_end:][ho_has]
    ho_msk = tr_npz["masks"][:, train_t_end:][ho_has]
    F_ho, K_ho_dir = infer_batch(ho_imgs)
    K_ho_probe = apply_probe(F_ho, (len(ho_imgs), H, W))

    # 2. Completely unseen official Holo360D/test scenes (2 Indoor + 1 Outdoor)
    S_te, T_te = te_npz["imgs"].shape[:2]
    F_te, K_te_dir = infer_batch(te_npz["imgs"])
    K_te_probe = apply_probe(F_te, (S_te, T_te, H, W))
    K_te_dir = K_te_dir.reshape(S_te, T_te, H, W).astype(np.float32)

    metrics = {}
    metrics.update(score_split(K_ho_probe, ho_dep, ho_msk, "ho_probe"))
    metrics.update(score_split(K_te_probe, te_npz["depths"], te_npz["masks"], "unseen_probe"))
    if eval_direct:
        metrics.update(score_split(K_ho_dir, ho_dep, ho_msk, "ho_direct"))
        metrics.update(score_split(K_te_dir, te_npz["depths"], te_npz["masks"], "unseen_direct"))
        # Visual frames: 2 held-out temporal (Indoor_012 atrium + Outdoor_010 street) + 2 unseen test (Indoor_016 + Outdoor_004)
        vis_ho = []
        for s_idx in (0, 5):  # Indoor_012, Outdoor_010
            t_pick = int(np.where(tr_npz["has_depth"][s_idx, train_t_end:])[0][0]) + train_t_end
            _, kv = infer_batch(tr_npz["imgs"][s_idx : s_idx + 1, t_pick : t_pick + 1])
            vis_ho.append(kv[0])
        vis_maps = np.stack([vis_ho[0], vis_ho[1], K_te_dir[1, 15], K_te_dir[2, 15]], axis=0)
    else:
        vis_ho = []
        for s_idx in (0, 5):
            t_pick = int(np.where(tr_npz["has_depth"][s_idx, train_t_end:])[0][0]) + train_t_end
            fv, _ = infer_batch(tr_npz["imgs"][s_idx : s_idx + 1, t_pick : t_pick + 1])
            vis_ho.append(apply_probe(fv, (1, H, W))[0])
        vis_maps = np.stack([vis_ho[0], vis_ho[1], K_te_probe[1, 15], K_te_probe[2, 15]], axis=0)
    return metrics, vis_maps


def train_holo_job(job: dict) -> dict:
    torch.set_num_threads(job["threads"])
    method = job["method"]
    seed = job["seed"]
    steps = job["steps"]
    batch_size = job["batch_size"]

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr = np.load(TRAIN_NPZ)
    te = np.load(TEST_NPZ)
    rays_1 = torch.from_numpy(make_sphere_rays(H, W))
    rays_2 = torch.from_numpy(make_sphere_rays(H // 2, W // 2))
    rays_4 = torch.from_numpy(make_sphere_rays(H // 4, W // 4))

    train_t_end = 80
    imgs_tr = torch.from_numpy(tr["imgs"][:, :train_t_end]).float() / 255.0
    msks_tr = torch.from_numpy(tr["masks"][:, :train_t_end]).float().unsqueeze(2)
    R_tr = torch.from_numpy(tr["R"][:, :train_t_end]).float()
    x_tr = torch.from_numpy(tr["x"][:, :train_t_end]).float()
    S_tr, T_tr = imgs_tr.shape[:2]

    # Precompute valid multi-horizon moving pairs (||dt|| >= 0.08m, purely from observed ego-motion!)
    pairs = []
    for s in range(S_tr):
        for k in (1, 2, 3, 4):
            for t in range(T_tr - k):
                dist = float(torch.norm(x_tr[s, t + k] - x_tr[s, t]).item())
                if dist >= 0.08 and dist <= 2.5:
                    pairs.append((s, t, t + k))
    pairs = np.array(pairs, dtype=np.int64)

    # Labeled frames strictly within t < train_t_end (ONLY used by supervised_lidar_oracle!)
    has_d = tr["has_depth"][:, :train_t_end]
    lab_imgs = torch.from_numpy(tr["imgs"][:, :train_t_end][has_d]).float() / 255.0
    lab_dep = tr["depths"][:, :train_t_end][has_d]
    lab_val = (tr["masks"][:, :train_t_end][has_d] > 0) & np.isfinite(lab_dep) & (lab_dep > 0.25) & (lab_dep < 80.0)
    lab_kap = torch.from_numpy(np.where(lab_val, np.clip(1.0 / np.clip(lab_dep, 0.25, 100.0), 0.0, KAPPA_MAX), 0.0)).float().unsqueeze(1)
    lab_vm = torch.from_numpy(lab_val.astype(np.float32)).unsqueeze(1)

    use_exp_jitter = method.endswith("_exp")
    base_method = method[:-4] if use_exp_jitter else method

    net = RealSphereUNet(feat_dim=16, conv3x3_tok=(base_method == "dense_se3_conv3x3"))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    gen = torch.Generator().manual_seed(seed + 8888)

    # 0.4-second pure-latent VICReg warmup of the commuting tokenizer E_phi
    # so dense SE(3) parallax gradients are crisp and non-degenerate from step 1 (zero RGB loss!).
    if base_method in ("dense_se3_360jepa", "dense_se3_conv3x3", "pure_rotation_control", "so3_360jepa"):
        tok_opt = torch.optim.Adam(net.tok.parameters(), lr=1e-2)
        for _ in range(80):
            si = torch.randint(0, S_tr, (16,), generator=gen)
            ti = torch.randint(0, T_tr, (16,), generator=gen)
            xb = imgs_tr[si, ti]
            mb = msks_tr[si, ti]
            if use_exp_jitter:
                xb = apply_exposure_jitter(xb, gen)
            eb = net.tok(per_frame_masked_std(xb, mb))
            lt = masked_spatial_vicreg(eb, mb)
            tok_opt.zero_grad()
            lt.backward()
            tok_opt.step()

    net.train()

    for step in range(steps):
        if base_method == "supervised_lidar_oracle":
            idx = torch.randint(0, len(lab_imgs), (batch_size,), generator=gen)
            x0, y0, vm0 = lab_imgs[idx], lab_kap[idx], lab_vm[idx]
            # Exact azimuthal roll augmentation
            sh = torch.randint(0, W, (batch_size,), generator=gen)
            base = torch.arange(W).unsqueeze(0)
            w_idx = (base - sh.unsqueeze(1)) % W
            x0 = torch.gather(x0, -1, w_idx[:, None, None, :].expand(batch_size, 3, H, W))
            y0 = torch.gather(y0, -1, w_idx[:, None, None, :].expand(batch_size, 1, H, W))
            vm0 = torch.gather(vm0, -1, w_idx[:, None, None, :].expand(batch_size, 1, H, W))
            f0, k0 = net(x0)
            l1_m = (F.smooth_l1_loss(k0, y0, beta=0.06, reduction="none") * vm0).sum() / vm0.sum().clamp_min(1.0)
            loss = l1_m + 0.05 * spatial_vicreg(f0)
        else:
            p_idx = torch.randint(0, len(pairs), (batch_size,), generator=gen).numpy()
            ss, t0s, t1s = pairs[p_idx, 0], pairs[p_idx, 1], pairs[p_idx, 2]
            x0 = imgs_tr[ss, t0s]
            x1 = imgs_tr[ss, t1s]
            m0 = msks_tr[ss, t0s]
            m1 = msks_tr[ss, t1s]
            R0, R1 = R_tr[ss, t0s], R_tr[ss, t1s]
            p0, p1 = x_tr[ss, t0s], x_tr[ss, t1s]

            dR01 = torch.bmm(R1, R0.transpose(1, 2))
            dt01 = torch.bmm(R0, (p1 - p0).unsqueeze(-1)).squeeze(-1)
            dR10 = dR01.transpose(1, 2)
            dt10 = torch.bmm(R1, (p0 - p1).unsqueeze(-1)).squeeze(-1)

            if base_method == "pure_rotation_control":
                dt01 = torch.zeros_like(dt01)
                dt10 = torch.zeros_like(dt10)

            x0, x1, m0, m1, dR01, dt01, dR10, dt10 = augment_azimuth_roll_pair(
                x0, x1, m0, m1, dR01, dt01, dR10, dt10, gen
            )
            if use_exp_jitter:
                x0 = apply_exposure_jitter(x0, gen)
                x1 = apply_exposure_jitter(x1, gen)

            f0, k0 = net(x0)
            f1, k1 = net(x1)

            if base_method == "so3_360jepa":
                z_zero = torch.zeros_like(k0)
                e0 = net.tok(per_frame_masked_std(x0, m0))
                e1 = net.tok(per_frame_masked_std(x1, m1))
                z0, z1 = per_frame_masked_std(e0, m0), per_frame_masked_std(e1, m1)
                z1_w, _ = warp_equirect(z1.detach(), dR01, dt01, z_zero, rays_1)
                z0_w, _ = warp_equirect(z0.detach(), dR10, dt10, z_zero, rays_1)
                m1_w, _ = warp_equirect(m1, dR01, dt01, z_zero, rays_1)
                m0_w, _ = warp_equirect(m0, dR10, dt10, z_zero, rays_1)
                v01, v10 = (m0 * (m1_w > 0.8).float()), (m1 * (m0_w > 0.8).float())
                l_tok = 0.20 * (
                    masked_cauchy((z0 - z1_w).pow(2).mean(dim=1, keepdim=True), v01, 0.50)
                    + masked_cauchy((z1 - z0_w).pow(2).mean(dim=1, keepdim=True), v10, 0.50)
                ) + 0.50 * (masked_spatial_vicreg(e0, m0) + masked_spatial_vicreg(e1, m1))
                fz0, fz1 = per_frame_masked_std(f0, m0), per_frame_masked_std(f1, m1)
                fz1_w, _ = warp_equirect(fz1.detach(), dR01, dt01, z_zero, rays_1)
                fz0_w, _ = warp_equirect(fz0.detach(), dR10, dt10, z_zero, rays_1)
                l_deep = 0.5 * (
                    masked_cauchy((fz0 - fz1_w).pow(2).mean(dim=1, keepdim=True), v01, 0.50)
                    + masked_cauchy((fz1 - fz0_w).pow(2).mean(dim=1, keepdim=True), v10, 0.50)
                ) + 0.50 * (masked_spatial_vicreg(f0, m0) + masked_spatial_vicreg(f1, m1))
                loss = l_tok + l_deep

            elif base_method == "dense_photometric_sfm":
                loss_rgb = 0.0
                for sc, rays_s, w_s in [(1, rays_1, 1.0), (2, rays_2, 0.5), (4, rays_4, 0.25)]:
                    xs0 = x0 if sc == 1 else F.avg_pool2d(x0, sc)
                    xs1 = x1 if sc == 1 else F.avg_pool2d(x1, sc)
                    ms0 = m0 if sc == 1 else F.avg_pool2d(m0, sc)
                    ms1 = m1 if sc == 1 else F.avg_pool2d(m1, sc)
                    ks0 = k0 if sc == 1 else F.avg_pool2d(k0, sc)
                    ks1 = k1 if sc == 1 else F.avg_pool2d(k1, sc)
                    x1_w, _ = warp_equirect(xs1, dR01, dt01, ks0, rays_s)
                    x0_w, _ = warp_equirect(xs0, dR10, dt10, ks1, rays_s)
                    m1_w, _ = warp_equirect(ms1, dR01, dt01, ks0.detach(), rays_s)
                    m0_w, _ = warp_equirect(ms0, dR10, dt10, ks1.detach(), rays_s)
                    v01 = (ms0 > 0.8).float() * (m1_w > 0.8).float()
                    v10 = (ms1 > 0.8).float() * (m0_w > 0.8).float()
                    loss_rgb = loss_rgb + w_s * 0.5 * (
                        masked_cauchy((xs0 - x1_w).pow(2).mean(dim=1, keepdim=True), v01, 0.10)
                        + masked_cauchy((xs1 - x0_w).pow(2).mean(dim=1, keepdim=True), v10, 0.10)
                    )
                loss_sm = 0.002 * (edge_aware_smoothness(k0, x0) + edge_aware_smoothness(k1, x1))
                loss = loss_rgb + loss_sm

            elif base_method == "dense_photometric_std":
                # Fair exposure-invariant RGB baseline: identical per_frame_masked_std applied to raw RGB
                x0_s = per_frame_masked_std(x0, m0)
                x1_s = per_frame_masked_std(x1, m1)
                loss_rgb = 0.0
                for sc, rays_s, w_s in [(1, rays_1, 1.0), (2, rays_2, 0.5), (4, rays_4, 0.25)]:
                    xs0 = x0_s if sc == 1 else F.avg_pool2d(x0_s, sc)
                    xs1 = x1_s if sc == 1 else F.avg_pool2d(x1_s, sc)
                    ms0 = m0 if sc == 1 else F.avg_pool2d(m0, sc)
                    ms1 = m1 if sc == 1 else F.avg_pool2d(m1, sc)
                    ks0 = k0 if sc == 1 else F.avg_pool2d(k0, sc)
                    ks1 = k1 if sc == 1 else F.avg_pool2d(k1, sc)
                    x1_w, _ = warp_equirect(xs1, dR01, dt01, ks0, rays_s)
                    x0_w, _ = warp_equirect(xs0, dR10, dt10, ks1, rays_s)
                    m1_w, _ = warp_equirect(ms1, dR01, dt01, ks0.detach(), rays_s)
                    m0_w, _ = warp_equirect(ms0, dR10, dt10, ks1.detach(), rays_s)
                    v01 = (ms0 > 0.8).float() * (m1_w > 0.8).float()
                    v10 = (ms1 > 0.8).float() * (m0_w > 0.8).float()
                    loss_rgb = loss_rgb + w_s * 0.5 * (
                        masked_cauchy((xs0 - x1_w).pow(2).mean(dim=1, keepdim=True), v01, 0.50)
                        + masked_cauchy((xs1 - x0_w).pow(2).mean(dim=1, keepdim=True), v10, 0.50)
                    )
                loss_sm = 0.002 * (edge_aware_smoothness(k0, x0) + edge_aware_smoothness(k1, x1))
                loss = loss_rgb + loss_sm

            elif base_method == "dense_photometric_ssim":
                # Standard Monodepth2 (Godard et al. 2019) SSIM + L1 photometric warping baseline
                loss_rgb = 0.0
                for sc, rays_s, w_s in [(1, rays_1, 1.0), (2, rays_2, 0.5), (4, rays_4, 0.25)]:
                    xs0 = x0 if sc == 1 else F.avg_pool2d(x0, sc)
                    xs1 = x1 if sc == 1 else F.avg_pool2d(x1, sc)
                    ms0 = m0 if sc == 1 else F.avg_pool2d(m0, sc)
                    ms1 = m1 if sc == 1 else F.avg_pool2d(m1, sc)
                    ks0 = k0 if sc == 1 else F.avg_pool2d(k0, sc)
                    ks1 = k1 if sc == 1 else F.avg_pool2d(k1, sc)
                    x1_w, _ = warp_equirect(xs1, dR01, dt01, ks0, rays_s)
                    x0_w, _ = warp_equirect(xs0, dR10, dt10, ks1, rays_s)
                    m1_w, _ = warp_equirect(ms1, dR01, dt01, ks0.detach(), rays_s)
                    m0_w, _ = warp_equirect(ms0, dR10, dt10, ks1.detach(), rays_s)
                    v01 = (ms0 > 0.8).float() * (m1_w > 0.8).float()
                    v10 = (ms1 > 0.8).float() * (m0_w > 0.8).float()
                    loss_rgb = loss_rgb + w_s * 0.5 * (
                        circular_ssim_l1(xs0, x1_w, v01) + circular_ssim_l1(xs1, x0_w, v10)
                    )
                loss_sm = 0.002 * (edge_aware_smoothness(k0, x0) + edge_aware_smoothness(k1, x1))
                loss = loss_rgb + loss_sm

            elif base_method in ("dense_se3_360jepa", "dense_se3_conv3x3", "pure_rotation_control"):
                # Pure latent-space 3-scale SE(3) ray-warped 360-JEPA (ZERO RGB loss, ZERO depth labels!)
                # Per-frame masked-standardized intrinsic-rank (d=4) 1x1 tokenizer E_phi:
                # strictly commutes with spherical ray warps AND is algebraically invariant to exposure shifts!
                e0 = net.tok(per_frame_masked_std(x0, m0))
                e1 = net.tok(per_frame_masked_std(x1, m1))
                z0, z1 = per_frame_masked_std(e0, m0), per_frame_masked_std(e1, m1)
                loss_warp = 0.0
                for sc, rays_s, w_s in [(1, rays_1, 1.0), (2, rays_2, 0.5), (4, rays_4, 0.25)]:
                    zs0 = z0.detach() if sc == 1 else F.avg_pool2d(z0.detach(), sc)
                    zs1 = z1.detach() if sc == 1 else F.avg_pool2d(z1.detach(), sc)
                    ms0 = m0 if sc == 1 else F.avg_pool2d(m0, sc)
                    ms1 = m1 if sc == 1 else F.avg_pool2d(m1, sc)
                    ks0 = k0 if sc == 1 else F.avg_pool2d(k0, sc)
                    ks1 = k1 if sc == 1 else F.avg_pool2d(k1, sc)
                    z1_w, _ = warp_equirect(zs1, dR01, dt01, ks0, rays_s)
                    z0_w, _ = warp_equirect(zs0, dR10, dt10, ks1, rays_s)
                    m1_w, _ = warp_equirect(ms1, dR01, dt01, ks0.detach(), rays_s)
                    m0_w, _ = warp_equirect(ms0, dR10, dt10, ks1.detach(), rays_s)
                    v01 = (ms0 > 0.8).float() * (m1_w > 0.8).float()
                    v10 = (ms1 > 0.8).float() * (m0_w > 0.8).float()
                    loss_warp = loss_warp + w_s * 0.5 * (
                        masked_cauchy((zs0 - z1_w).pow(2).mean(dim=1, keepdim=True), v01, 0.50)
                        + masked_cauchy((zs1 - z0_w).pow(2).mean(dim=1, keepdim=True), v10, 0.50)
                    )

                # Pure latent-space masked VICReg keeping commuting tokenizer E_phi full-rank & non-collapsed
                loss_tok = 0.50 * (masked_spatial_vicreg(e0, m0) + masked_spatial_vicreg(e1, m1))

                # Light SE(3)-warped deep U-Net feature alignment + masked VICReg for frozen probing
                m1_w1, _ = warp_equirect(m1, dR01, dt01, k0.detach(), rays_1)
                m0_w1, _ = warp_equirect(m0, dR10, dt10, k1.detach(), rays_1)
                v01_1 = (m0 > 0.8).float() * (m1_w1 > 0.8).float()
                v10_1 = (m1 > 0.8).float() * (m0_w1 > 0.8).float()
                fz0, fz1 = per_frame_masked_std(f0, m0), per_frame_masked_std(f1, m1)
                fz1_w, _ = warp_equirect(fz1.detach(), dR01, dt01, k0.detach(), rays_1)
                fz0_w, _ = warp_equirect(fz0.detach(), dR10, dt10, k1.detach(), rays_1)
                loss_deep = 0.03 * (
                    masked_cauchy((fz0 - fz1_w).pow(2).mean(dim=1, keepdim=True), v01_1, 0.70)
                    + masked_cauchy((fz1 - fz0_w).pow(2).mean(dim=1, keepdim=True), v10_1, 0.70)
                ) + 0.03 * (masked_spatial_vicreg(f0, m0) + masked_spatial_vicreg(f1, m1))

                loss_sm = 0.002 * (edge_aware_smoothness(k0, x0) + edge_aware_smoothness(k1, x1))
                loss = loss_warp + loss_tok + loss_deep + loss_sm
            else:
                raise ValueError(method)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()

    train_sec = round(time.time() - t0, 1)
    eval_dir = base_method != "so3_360jepa"
    metrics, vis_maps = eval_real_holo360d(net, tr, te, eval_direct=eval_dir)
    return {
        "method": method,
        "seed": seed,
        "train_sec": train_sec,
        "params": sum(p.numel() for p in net.parameters()),
        "metrics": metrics,
        "vis_maps": vis_maps if seed == 0 else None,
    }


def save_holo360d_figure(vis_maps: dict[str, np.ndarray], out_png: Path) -> None:
    """Save publication-grade Figure 7: Real Holo360D (2 Held-out Viewpoints + 2 Unseen Buildings)."""
    tr = np.load(TRAIN_NPZ)
    te = np.load(TEST_NPZ)
    train_t_end = 80
    t_in12 = int(np.where(tr["has_depth"][0, train_t_end:])[0][0]) + train_t_end
    t_out10 = int(np.where(tr["has_depth"][5, train_t_end:])[0][0]) + train_t_end
    col_specs = [
        ("Held-out View: Indoor_012", tr["imgs"][0, t_in12], tr["depths"][0, t_in12], tr["masks"][0, t_in12]),
        ("Held-out View: Outdoor_010", tr["imgs"][5, t_out10], tr["depths"][5, t_out10], tr["masks"][5, t_out10]),
        ("Unseen Scene: Indoor_016", te["imgs"][1, 15], te["depths"][1, 15], te["masks"][1, 15]),
        ("Unseen Scene: Outdoor_004", te["imgs"][2, 15], te["depths"][2, 15], te["masks"][2, 15]),
    ]
    scale = 2
    tw, th = W * scale, H * scale  # 256 x 128
    pad_x, pad_y = 12, 12
    label_w = 236
    top_h = 36
    bar_h = 56

    row_specs = [
        ("Real 360° RGB (Holo360D)", "rgb"),
        ("Real LiDAR GT Disp (1/d*)", "gt"),
        ("SO(3) 360°-JEPA (probe)", "so3_360jepa"),
        ("Photometric SfM (RGB)", "dense_photometric_sfm"),
        ("Dense SE(3) 360°-JEPA (ours)", "dense_se3_360jepa"),
    ]
    cw = label_w + len(col_specs) * tw + (len(col_specs) + 1) * pad_x
    ch = top_h + len(row_specs) * th + (len(row_specs) + 1) * pad_y + bar_h
    canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
        font_b = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        font_s = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except Exception:
        font = font_b = font_s = ImageFont.load_default()

    vmax = 1.25
    for j, (cname, _, _, _) in enumerate(col_specs):
        x0 = label_w + pad_x + j * (tw + pad_x)
        draw.text((x0 + 18, 10), cname, fill=(20, 24, 34), font=font_b)

    for r_i, (title, key) in enumerate(row_specs):
        y0 = top_h + pad_y + r_i * (th + pad_y)
        draw.text((12, y0 + th // 2 - 10), title, fill=(20, 24, 34), font=font_b if "ours" in title else font)
        for j, (_, img_j, dep_j, msk_j) in enumerate(col_specs):
            x0 = label_w + pad_x + j * (tw + pad_x)
            msk = msk_j > 0
            if key == "rgb":
                arr = np.transpose(img_j, (1, 2, 0))
            elif key == "gt":
                valid = msk & np.isfinite(dep_j) & (dep_j > 0.30) & (dep_j < 50.0)
                kap = np.where(valid, 1.0 / np.clip(dep_j, 0.30, 100.0), 0.0)
                arr = colorize_disparity(kap, vmax=vmax)
                arr[~msk] = (28, 30, 36)
            else:
                arr = colorize_disparity(vis_maps[key][j], vmax=vmax)
                arr[~msk] = (28, 30, 36)
            tile = Image.fromarray(arr).resize((tw, th), Image.Resampling.BILINEAR if key == "rgb" else Image.Resampling.NEAREST)
            canvas.paste(tile, (x0, y0))
            draw.rectangle([x0, y0, x0 + tw - 1, y0 + th - 1], outline=(70, 78, 92), width=2)

    by0 = ch - bar_h + 10
    by1 = by0 + 16
    bx0, bx1 = 360, cw - 140
    grad = np.linspace(0.0, vmax, bx1 - bx0, dtype=np.float32)[None, :].repeat(by1 - by0, axis=0)
    canvas.paste(Image.fromarray(colorize_disparity(grad, vmax=vmax)), (bx0, by0))
    draw.rectangle([bx0, by0, bx1 - 1, by1 - 1], outline=(70, 78, 92), width=1)
    draw.text((22, by0 + 1), "Metric Inverse Depth κ = 1/d:", fill=(25, 30, 40), font=font_s)
    for frac, txt in [(0.0, "0.0 m⁻¹ (far/sky)"), (0.25, "0.31"), (0.50, "0.63 m⁻¹"), (0.75, "0.94"), (1.0, "≥1.25 m⁻¹ (0.8m)")]:
        tx = int(bx0 + frac * (bx1 - bx0))
        draw.line([(tx, by1), (tx, by1 + 4)], fill=(50, 56, 68), width=1)
        ax = tx - 48 if frac == 0.0 else (tx - 65 if frac == 1.0 else tx - 22)
        draw.text((ax, by1 + 6), txt, fill=(25, 30, 40), font=font_s)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, dpi=(300, 300))
    print("Saved real Holo360D figure:", out_png, canvas.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out-tag", type=str, default="holo3s")
    ap.add_argument("--methods", type=str, nargs="+", default=None)
    args = ap.parse_args()

    all_methods = [
        "supervised_lidar_oracle",
        "so3_360jepa",
        "pure_rotation_control",
        "dense_photometric_sfm",
        "dense_se3_360jepa",
        "dense_photometric_sfm_exp",
        "dense_se3_360jepa_exp",
    ]
    methods = args.methods if args.methods is not None else all_methods
    jobs = [
        {"method": m, "seed": s, "steps": args.steps, "batch_size": args.batch_size, "threads": args.threads}
        for m in methods
        for s in args.seeds
    ]

    t0 = time.time()
    print(f"Launching {len(jobs)} real Holo360D 64x128 runs on {args.workers} workers (steps={args.steps}, B={args.batch_size})...", flush=True)
    results = []
    vis_maps = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(train_holo_job, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            if r["vis_maps"] is not None:
                vis_maps[r["method"]] = r["vis_maps"]
            m = r["metrics"]
            d_str = (
                f"ho_dir r2={m['ho_direct_r2']:+.3f} c={m['ho_direct_corr']:+.3f} d1={m['ho_direct_delta1']*100:.1f}% | "
                f"unseen_dir r2={m['unseen_direct_r2']:+.3f} c={m['unseen_direct_corr']:+.3f} d1={m['unseen_direct_delta1']*100:.1f}%"
                if "ho_direct_r2" in m
                else "direct=N/A"
            )
            print(
                f"  done [{r['method']:25s}|s={r['seed']}] {r['train_sec']:5.1f}s | "
                f"ho_pr={m['ho_probe_r2']:+.3f} un_pr={m['unseen_probe_r2']:+.3f} | {d_str}",
                flush=True,
            )

    summary, per_seed = {}, {}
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

    out_path = ROOT / "paper_se3_360jepa/data" / f"holo360d_results_{args.out_tag}.json"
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
        save_holo360d_figure(vis_maps, ROOT / "paper_se3_360jepa/figures/fig7_holo360d_real_depth.png")
    print(f"Saved -> {out_path} ({round(time.time() - t0, 1)}s)", flush=True)


if __name__ == "__main__":
    main()
