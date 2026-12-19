#!/usr/bin/env python3
"""GPU Scaling Benchmark (Paper v2): Pretrained Spherical ViT-S/14 Dense SE(3)-Parallax 360-JEPA
on Real-World Holo360D (ECCV 2026) Indoor + Outdoor LiDAR Trajectories.

Designed to run out-of-the-box on a single Google Colab GPU (T4 16GB / L4 24GB / A100 40GB)
or any Linux CUDA workstation:
  1. Streams official Holo360D train & test scenes directly from Hugging Face via HTTP Range
     requests (zero multi-GB full-zip downloads), automatically verifying SE(3) pose-to-ERP
     alignment on every scene and caching compact `.npz` files locally (or on Google Drive).
  2. Trains matched pretrained DINOv2 ViT-S/14 (timm `vit_small_patch14_dinov2.lvd142m`) backbones
     with a circular-padding spherical DPT-style decoder at exact 2:1 equirectangular resolution
     (140x280 for T4, 224x448 for L4/A100) using PyTorch mixed precision (bf16/fp16 AMP).
  3. Evaluates strictly against real LiDAR `mesh_depth` on:
       - Held-out future trajectory viewpoints (t >= 80% of train trajectories), AND
       - Completely unseen official Holo360D test buildings.
  4. Saves verified JSON results + high-resolution unseen-building depth map comparison PNG.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_se3_360jepa.prepare_dense360_data import colorize_disparity
from paper_se3_360jepa.prepare_holo360d_data import HF_BASE, load_pose_table
from paper_se3_360jepa.probe_holo360d import RemoteHTTPFile, decode_exr_float32_zip16
from paper_se3_360jepa.run_dense360_experiment import (
    CircularConvBlock,
    SingleCircConv,
    edge_aware_smoothness,
    warp_equirect,
)
from paper_se3_360jepa.run_holo360d_experiment import (
    KAPPA_MAX,
    IntrinsicLocalTokenizer,
    LocalConv3x3Tokenizer,
    RealSphereUNet,
    apply_exposure_jitter,
    circular_ssim_l1,
    masked_cauchy,
    masked_spatial_vicreg,
    per_frame_masked_std,
)
from scripts.prepare_pixel360_data import make_sphere_rays, r2_score_np

HF_TREE_API = "https://huggingface.co/api/datasets/ouou123/Holo360D/tree/main"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Fallback curated official Holo360D lists (used if HF tree API is temporarily rate-limited)
DEFAULT_TRAIN_SCENES = [
    "train/Indoor_012.zip", "train/Indoor_013.zip", "train/Indoor_014.zip", "train/Indoor_017.zip",
    "train/Outdoor_008.zip", "train/Outdoor_010.zip",
]
DEFAULT_TEST_SCENES = [
    "test/Indoor_001.zip", "test/Indoor_016.zip", "test/Outdoor_004.zip",
]


def discover_holo360d_scenes(split: str, max_scenes: int) -> list[str]:
    """Query Hugging Face tree API for official Holo360D `.zip` archives, balancing Indoor & Outdoor."""
    url = f"{HF_TREE_API}/{split}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "se3-360jepa-gpu/2.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        zips = sorted(it["path"] for it in items if it.get("path", "").endswith(".zip"))
        indoor = [z for z in zips if "/Indoor_" in z]
        outdoor = [z for z in zips if "/Outdoor_" in z]
        # Interleave ~2/3 Indoor, 1/3 Outdoor so every subset size stays balanced
        ordered: list[str] = []
        ii, oi = 0, 0
        while ii < len(indoor) or oi < len(outdoor):
            for _ in range(2):
                if ii < len(indoor):
                    ordered.append(indoor[ii])
                    ii += 1
            if oi < len(outdoor):
                ordered.append(outdoor[oi])
                oi += 1
        return ordered[:max_scenes]
    except Exception as exc:
        print(f"  [warn] HF tree API lookup failed ({exc}); falling back to default {split} list.", flush=True)
        return (DEFAULT_TRAIN_SCENES if split == "train" else DEFAULT_TEST_SCENES)[:max_scenes]


def fetch_scene_res(
    zip_rel_path: str,
    H: int,
    W: int,
    n_seq: int,
    n_depth: int,
    is_test: bool,
    cache_dir: Path,
) -> dict | None:
    """Stream one Holo360D scene at arbitrary (H, W) resolution via HTTP Range with pose verification."""
    t0 = time.time()
    scene_name = Path(zip_rel_path).stem
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{scene_name}_{H}x{W}_{n_seq}_{n_depth}.npz"
    if cache_path.exists():
        c = np.load(cache_path, allow_pickle=True)
        stats = json.loads(str(c["stats_json"]))
        print(
            f"  [cached]   {scene_name:14s} ({H}x{W}) | warp L1 SO3={stats['warp_l1_so3']:.4f} -> SE3={stats['warp_l1_se3']:.4f}",
            flush=True,
        )
        return {
            "name": scene_name,
            "imgs": c["imgs"],
            "masks": c["masks"],
            "depths": c["depths"],
            "has_depth": c["has_depth"],
            "R": c["R"],
            "x": c["x"],
            "stats": stats,
        }

    url = f"{HF_BASE}/{zip_rel_path}"
    try:
        rf = RemoteHTTPFile(url)
        with zipfile.ZipFile(rf, "r") as zf:
            names = zf.namelist()
            rgb_map = {Path(n).stem: n for n in names if "/rgb/" in n and n.endswith((".jpg", ".png"))}
            pose_table, S_mat = load_pose_table(zf, names)
            dep_map = {Path(n).stem: n for n in names if "/mesh_depth/" in n and n.endswith(".exr")}
            mask_map = {Path(n).stem: n for n in names if "/mask/" in n and n.endswith((".jpg", ".png"))}

            common = sorted(set(rgb_map) & set(pose_table) & set(dep_map))
            total_avail = len(common)
            if total_avail < n_seq:
                print(f"  [skip]     {scene_name:14s}: only {total_avail} frames (< {n_seq})", flush=True)
                return None

            stride = 2 if total_avail >= 2 * n_seq + 20 else 1
            start = max(0, (total_avail - stride * n_seq) // 2)
            sel_stems = [common[start + i * stride] for i in range(n_seq)]

            if is_test or n_depth >= n_seq:
                depth_idx_set = set(range(n_seq))
            else:
                depth_idx_set = set(np.linspace(0, n_seq - 1, n_depth, dtype=int).tolist())

            imgs = np.zeros((n_seq, 3, H, W), dtype=np.uint8)
            masks = np.ones((n_seq, H, W), dtype=np.uint8)
            depths = np.full((n_seq, H, W), np.nan, dtype=np.float32)
            has_depth = np.zeros((n_seq,), dtype=np.bool_)
            R_canon = np.zeros((n_seq, 3, 3), dtype=np.float32)
            x_canon = np.zeros((n_seq, 3), dtype=np.float32)

            for i, stem in enumerate(sel_stems):
                rgb_im = Image.open(io.BytesIO(zf.read(rgb_map[stem]))).convert("RGB").resize((W, H), Image.Resampling.BILINEAR)
                imgs[i] = np.transpose(np.asarray(rgb_im, dtype=np.uint8), (2, 0, 1))
                if stem in mask_map:
                    m_im = Image.open(io.BytesIO(zf.read(mask_map[stem]))).convert("L").resize((W, H), Image.Resampling.NEAREST)
                    masks[i] = (np.asarray(m_im, dtype=np.uint8) > 127).astype(np.uint8)
                t_raw, R_raw = pose_table[stem]
                R_canon[i] = (S_mat @ R_raw @ S_mat).astype(np.float32)
                x_canon[i] = (S_mat @ t_raw).astype(np.float32)
                if i in depth_idx_set:
                    dep_full = decode_exr_float32_zip16(zf.read(dep_map[stem]))
                    dep_rs = np.asarray(Image.fromarray(dep_full).resize((W, H), Image.Resampling.NEAREST), dtype=np.float32)
                    depths[i] = dep_rs
                    has_depth[i] = True
    except Exception as exc:
        print(f"  [error]    {scene_name:14s}: {exc}", flush=True)
        return None

    # Geometric pose-to-ERP sanity check (skip scenes with broken poses or near-zero translation)
    rays = make_sphere_rays(H, W)
    d_idx = np.where(has_depth)[0]
    i0 = int(d_idx[len(d_idx) // 3])
    i1 = min(n_seq - 1, i0 + 3)
    dR = R_canon[i1] @ R_canon[i0].T
    dt = R_canon[i0] @ (x_canon[i1] - x_canon[i0])
    dep0 = depths[i0]
    valid = (dep0 > 0.25) & (dep0 < 80.0) & (masks[i0] > 0) & np.isfinite(dep0)
    kap0 = np.where(valid, 1.0 / np.clip(dep0, 0.25, 100.0), 0.0)
    rgb0 = np.transpose(imgs[i0].astype(np.float32) / 255.0, (1, 2, 0))
    rgb1 = np.transpose(imgs[i1].astype(np.float32) / 255.0, (1, 2, 0))

    def warp_l1(kap_m: np.ndarray) -> float:
        v = np.einsum("ij,hwj->hwi", dR, rays - kap_m[..., None] * dt[None, None, :])
        u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
        ph = np.arctan2(u[..., 1], u[..., 0])
        th = np.arcsin(np.clip(u[..., 2], -1.0, 1.0))
        ux = (((ph / (2.0 * np.pi)) + 0.5) % 1.0) * W - 0.5
        vy = (0.5 - th / np.pi) * H - 0.5
        u0 = np.floor(ux).astype(np.int32) % W
        v0 = np.clip(np.round(vy).astype(np.int32), 0, H - 1)
        return float(np.mean(np.abs(rgb0[valid] - rgb1[v0, u0][valid])))

    l_so3 = warp_l1(np.zeros_like(kap0))
    l_se3 = warp_l1(kap0)
    med_step = float(np.median(np.linalg.norm(np.diff(x_canon, axis=0), axis=-1)))
    med_dep = float(np.median(dep0[valid])) if valid.any() else 0.0
    sec = round(time.time() - t0, 1)

    if l_se3 >= l_so3 + 0.005:
        print(f"  [skip-bad] {scene_name:14s}: SE(3) warp L1 ({l_se3:.4f}) worse than SO(3) ({l_so3:.4f})", flush=True)
        return None

    stats = {
        "name": scene_name,
        "total_avail": total_avail,
        "stride": stride,
        "n_seq": n_seq,
        "n_depth": int(has_depth.sum()),
        "med_step_m": round(med_step, 4),
        "med_depth_m": round(med_dep, 3),
        "warp_l1_so3": round(l_so3, 4),
        "warp_l1_se3": round(l_se3, 4),
        "sec": sec,
    }
    np.savez_compressed(
        cache_path,
        imgs=imgs,
        masks=masks,
        depths=depths,
        has_depth=has_depth,
        R=R_canon,
        x=x_canon,
        stats_json=json.dumps(stats),
    )
    print(
        f"  [streamed] {scene_name:14s} ({H}x{W}, {sec:4.1f}s) | step={med_step:.3f}m | "
        f"warp L1 SO3={l_so3:.4f} -> SE3={l_se3:.4f} (gain={l_so3 - l_se3:+.4f})",
        flush=True,
    )
    return {
        "name": scene_name,
        "imgs": imgs,
        "masks": masks,
        "depths": depths,
        "has_depth": has_depth,
        "R": R_canon,
        "x": x_canon,
        "stats": stats,
    }


def prepare_gpu_datasets(
    out_dir: Path,
    H: int,
    W: int,
    n_train_scenes: int,
    n_test_scenes: int,
    n_seq_train: int = 80,
    n_depth_train: int = 24,
    n_seq_test: int = 36,
    stream_workers: int = 6,
) -> tuple[Path, Path]:
    """Stream and assemble high-res Holo360D train/test `.npz` files (idempotent via cache)."""
    tr_path = out_dir / f"holo360d_gpu_{H}x{W}_tr{n_train_scenes}.npz"
    te_path = out_dir / f"holo360d_gpu_{H}x{W}_te{n_test_scenes}.npz"
    if tr_path.exists() and te_path.exists():
        print(f"Using existing GPU datasets:\n  Train: {tr_path}\n  Test:  {te_path}", flush=True)
        return tr_path, te_path

    cache_dir = out_dir / "holo_cache_gpu"
    tr_zips = discover_holo360d_scenes("train", n_train_scenes + 4)
    te_zips = discover_holo360d_scenes("test", n_test_scenes + 2)
    print(
        f"Streaming Holo360D at {H}x{W} (target: {n_train_scenes} train + {n_test_scenes} unseen test scenes)...",
        flush=True,
    )

    def _run_batch(zips: list[str], n_seq: int, n_dep: int, is_test: bool, target: int) -> list[dict]:
        collected: list[dict] = []
        with ThreadPoolExecutor(max_workers=stream_workers) as ex:
            futs = [ex.submit(fetch_scene_res, zp, H, W, n_seq, n_dep, is_test, cache_dir) for zp in zips]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    collected.append(res)
        collected.sort(key=lambda d: d["name"])
        return collected[:target]

    tr_list = _run_batch(tr_zips, n_seq_train, n_depth_train, False, n_train_scenes)
    te_list = _run_batch(te_zips, n_seq_test, n_seq_test, True, n_test_scenes)
    assert len(tr_list) >= 2 and len(te_list) >= 1, "Failed to stream sufficient Holo360D scenes."

    def _pack(lst: list[dict], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            names=np.array([d["name"] for d in lst]),
            imgs=np.stack([d["imgs"] for d in lst], axis=0),
            masks=np.stack([d["masks"] for d in lst], axis=0),
            depths=np.stack([d["depths"] for d in lst], axis=0),
            has_depth=np.stack([d["has_depth"] for d in lst], axis=0),
            R=np.stack([d["R"] for d in lst], axis=0),
            x=np.stack([d["x"] for d in lst], axis=0),
        )
        print(f"Saved {path.name}: {len(lst)} scenes, {path.stat().st_size / 1e6:.1f} MB", flush=True)

    _pack(tr_list, tr_path)
    _pack(te_list, te_path)
    return tr_path, te_path


class PretrainedSphereViT(nn.Module):
    """Pretrained DINOv2 ViT-S/14 backbone + circular-padding spherical multi-scale DPT decoder.

    Preserves exact azimuthal 360-deg wrap-around in the decoder while leveraging rich monocular
    features from pretrained ViT-S/14 (matching the ViT backbone scale of 360-JEPA).
    """

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        feat_dim: int = 16,
        tok_dim: int = 4,
        conv3x3_tok: bool = False,
        pretrained: bool = True,
    ):
        super().__init__()
        import timm

        self.tok = LocalConv3x3Tokenizer(tok_dim=8) if conv3x3_tok else IntrinsicLocalTokenizer(tok_dim=tok_dim)
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            dynamic_img_size=True,
            num_classes=0,
        )
        embed_dim = self.backbone.embed_dim  # 384 for ViT-S/14
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.tap_indices = [2, 5, 8, len(self.backbone.blocks) - 1]

        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        # Fuse 4 ViT intermediate layers with circular-padded spherical convolutions
        self.proj = nn.ModuleList([nn.Conv2d(embed_dim, 96, kernel_size=1) for _ in self.tap_indices])
        self.fuse_vit = SingleCircConv(96 * len(self.tap_indices), 128, stride=1)

        # High-res circular RGB skip stem for crisp 360-deg edges at 1x and 1/2x resolution
        self.stem1 = SingleCircConv(3, 24, stride=1)
        self.stem2 = CircularConvBlock(24, 48, stride=2)
        self.stem4 = CircularConvBlock(48, 64, stride=2)

        self.up4 = SingleCircConv(128 + 64, 96, stride=1)
        self.up2 = SingleCircConv(96 + 48, 64, stride=1)
        self.up1 = SingleCircConv(64 + 24, 32, stride=1)

        self.feat_head = nn.Conv2d(32, feat_dim, kernel_size=1)
        self.disp_head = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.constant_(self.disp_head[-1].bias, -1.5)

    def backbone_parameters(self):
        return list(self.backbone.parameters())

    def head_parameters(self):
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = x.shape
        x_norm = (x - self.im_mean) / self.im_std
        feats = self.backbone.forward_intermediates(
            x_norm,
            indices=self.tap_indices,
            intermediates_only=True,
            output_fmt="NCHW",
        )
        # Ensure spatial alignment across taps
        gh, gw = feats[-1].shape[-2:]
        fused = torch.cat([p(f) for p, f in zip(self.proj, feats)], dim=1)
        v_map = self.fuse_vit(fused)  # (B, 128, gh, gw)

        s1 = self.stem1(x)   # H x W
        s2 = self.stem2(s1)  # H/2 x W/2
        s4 = self.stem4(s2)  # H/4 x W/4

        d4 = self.up4(torch.cat([F.interpolate(v_map, size=s4.shape[-2:], mode="bilinear", align_corners=False), s4], dim=1))
        d2 = self.up2(torch.cat([F.interpolate(d4, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        d1 = self.up1(torch.cat([F.interpolate(d2, size=(H, W), mode="bilinear", align_corners=False), s1], dim=1))

        feat = self.feat_head(d1)
        kappa = KAPPA_MAX * torch.sigmoid(self.disp_head(d1))
        return feat, kappa


def augment_azimuth_roll_pair_gpu(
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
    """Exact zero-blur O(2)_W circular azimuthal roll directly on GPU/CPU tensors."""
    dev = x0.device
    B, _, h, w = x0.shape
    shifts = torch.randint(0, w, (B,), generator=gen).to(dev)
    base = torch.arange(w, device=dev).unsqueeze(0)
    idx = (base - shifts.unsqueeze(1)) % w
    idx3 = idx[:, None, None, :].expand(B, 3, h, w)
    idx1 = idx[:, None, None, :].expand(B, 1, h, w)
    x0_r = torch.gather(x0, dim=-1, index=idx3)
    x1_r = torch.gather(x1, dim=-1, index=idx3)
    m0_r = torch.gather(m0, dim=-1, index=idx1)
    m1_r = torch.gather(m1, dim=-1, index=idx1)

    ang = shifts.float() * (2.0 * math.pi / w)
    c, s = torch.cos(ang), torch.sin(ang)
    Rz = torch.zeros(B, 3, 3, device=dev, dtype=dR01.dtype)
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


def apply_exposure_jitter_dev(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    B = x.shape[0]
    gain = (0.60 + 0.90 * torch.rand((B, 1, 1, 1), generator=gen)).to(x.device, dtype=x.dtype)
    bias = (-0.12 + 0.24 * torch.rand((B, 1, 1, 1), generator=gen)).to(x.device, dtype=x.dtype)
    return torch.clamp(x * gain + bias, 0.0, 1.0)


@torch.no_grad()
def eval_holo360d_gpu(
    net: nn.Module,
    tr_npz: dict,
    te_npz: dict,
    device: torch.device,
    eval_direct: bool,
    train_t_end: int,
    amp_dtype: torch.dtype | None,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate strictly on (a) held-out future viewpoints and (b) completely unseen test buildings."""
    net.eval()
    H, W = tr_npz["imgs"].shape[-2:]

    def infer_batch(imgs_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = imgs_u8.reshape(-1, 3, H, W)
        fs, ks = [], []
        bs = 16 if H >= 140 else 32
        for i in range(0, len(flat), bs):
            xb = torch.from_numpy(flat[i : i + bs]).to(device=device, dtype=torch.float32) / 255.0
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    f, k = net(xb)
            else:
                f, k = net(xb)
            fs.append(f.float().cpu().numpy())
            ks.append(k.squeeze(1).float().cpu().numpy())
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
    idx = rng.choice(len(X_trn), size=min(60000, len(X_trn)), replace=False)
    A = np.column_stack([X_trn[idx], np.ones(len(idx), dtype=np.float32)])
    reg = 50.0 * np.eye(C + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    W_lin = np.linalg.solve(A.T @ A + reg, A.T @ Y_tr[idx])

    def apply_probe(F_arr: np.ndarray, shape_out: tuple[int, ...]) -> np.ndarray:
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

    # 1. Held-out temporal future viewpoints (t >= train_t_end)
    ho_has = tr_npz["has_depth"][:, train_t_end:]
    ho_imgs = tr_npz["imgs"][:, train_t_end:][ho_has]
    ho_dep = tr_npz["depths"][:, train_t_end:][ho_has]
    ho_msk = tr_npz["masks"][:, train_t_end:][ho_has]
    F_ho, K_ho_dir = infer_batch(ho_imgs)
    K_ho_probe = apply_probe(F_ho, (len(ho_imgs), H, W))

    # 2. Completely unseen official Holo360D test buildings
    S_te, T_te = te_npz["imgs"].shape[:2]
    F_te, K_te_dir = infer_batch(te_npz["imgs"])
    K_te_probe = apply_probe(F_te, (S_te, T_te, H, W))
    K_te_dir = K_te_dir.reshape(S_te, T_te, H, W).astype(np.float32)

    metrics: dict[str, float] = {}
    metrics.update(score_split(K_ho_probe, ho_dep, ho_msk, "ho_probe"))
    metrics.update(score_split(K_te_probe, te_npz["depths"], te_npz["masks"], "unseen_probe"))
    if eval_direct:
        metrics.update(score_split(K_ho_dir, ho_dep, ho_msk, "ho_direct"))
        metrics.update(score_split(K_te_dir, te_npz["depths"], te_npz["masks"], "unseen_direct"))
        vis_src = K_te_dir
    else:
        vis_src = K_te_probe

    # Pick up to 4 unseen test buildings (mid-trajectory frame) for visual comparison
    pick_s = list(range(min(4, S_te)))
    t_mid = T_te // 2
    vis_maps = np.stack([vis_src[s_i, t_mid] for s_i in pick_s], axis=0)
    return metrics, vis_maps


def train_one_method_gpu(
    method: str,
    seed: int,
    tr_npz: dict,
    te_npz: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    H, W = tr_npz["imgs"].shape[-2:]
    S_tr, T_full = tr_npz["imgs"].shape[:2]
    train_t_end = int(round(T_full * 0.80))

    imgs_tr = torch.from_numpy(tr_npz["imgs"][:, :train_t_end])  # keep uint8 on CPU to save VRAM!
    msks_tr = torch.from_numpy(tr_npz["masks"][:, :train_t_end])
    R_tr = torch.from_numpy(tr_npz["R"][:, :train_t_end]).float()
    x_tr = torch.from_numpy(tr_npz["x"][:, :train_t_end]).float()

    # Precompute valid multi-horizon moving pairs (||dt|| in [0.08m, 2.5m])
    pairs = []
    for s in range(S_tr):
        for k in (1, 2, 3, 4):
            for t in range(train_t_end - k):
                dist = float(torch.norm(x_tr[s, t + k] - x_tr[s, t]).item())
                if 0.08 <= dist <= 2.5:
                    pairs.append((s, t, t + k))
    pairs_np = np.array(pairs, dtype=np.int64)

    # Labeled frames strictly within t < train_t_end (ONLY used by supervised_lidar_oracle!)
    has_d = tr_npz["has_depth"][:, :train_t_end]
    lab_imgs = torch.from_numpy(tr_npz["imgs"][:, :train_t_end][has_d])
    lab_dep = tr_npz["depths"][:, :train_t_end][has_d]
    lab_val = (tr_npz["masks"][:, :train_t_end][has_d] > 0) & np.isfinite(lab_dep) & (lab_dep > 0.25) & (lab_dep < 80.0)
    lab_kap = torch.from_numpy(np.where(lab_val, np.clip(1.0 / np.clip(lab_dep, 0.25, 100.0), 0.0, KAPPA_MAX), 0.0)).float().unsqueeze(1)
    lab_vm = torch.from_numpy(lab_val.astype(np.float32)).unsqueeze(1)

    rays_1 = torch.from_numpy(make_sphere_rays(H, W)).to(device)
    rays_2 = torch.from_numpy(make_sphere_rays(H // 2, W // 2)).to(device)
    rays_4 = torch.from_numpy(make_sphere_rays(H // 4, W // 4)).to(device)

    use_exp_jitter = method.endswith("_exp")
    base_method = method[:-4] if use_exp_jitter else method
    use_conv3x3 = base_method == "dense_se3_conv3x3"

    if args.backbone == "vit":
        net = PretrainedSphereViT(
            model_name=args.vit_model,
            feat_dim=16,
            tok_dim=4,
            conv3x3_tok=use_conv3x3,
            pretrained=True,
        ).to(device)
        opt = torch.optim.AdamW(
            [
                {"params": net.backbone_parameters(), "lr": args.backbone_lr},
                {"params": net.head_parameters(), "lr": args.head_lr},
            ],
            weight_decay=1e-4,
        )
    else:
        net = RealSphereUNet(feat_dim=16, conv3x3_tok=use_conv3x3).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)
    gen = torch.Generator().manual_seed(seed + 8888)

    amp_dtype = None
    scaler = None
    if device.type == "cuda" and args.amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if amp_dtype == torch.float16:
            scaler = torch.amp.GradScaler("cuda")

    # Fast pure-latent VICReg warmup of the stop-gradient tokenizer E_phi
    if base_method in ("dense_se3_360jepa", "dense_se3_conv3x3", "pure_rotation_control", "so3_360jepa"):
        tok_opt = torch.optim.Adam(net.tok.parameters(), lr=1e-2)
        for _ in range(80):
            si = torch.randint(0, S_tr, (min(16, args.batch_size),), generator=gen)
            ti = torch.randint(0, train_t_end, (min(16, args.batch_size),), generator=gen)
            xb = imgs_tr[si, ti].to(device=device, dtype=torch.float32) / 255.0
            mb = msks_tr[si, ti].to(device=device, dtype=torch.float32).unsqueeze(1)
            if use_exp_jitter:
                xb = apply_exposure_jitter_dev(xb, gen)
            eb = net.tok(per_frame_masked_std(xb, mb))
            lt = masked_spatial_vicreg(eb, mb)
            tok_opt.zero_grad()
            lt.backward()
            tok_opt.step()

    # Optional backbone freeze warmup (protects pretrained ViT weights during early decoder adaptation)
    if args.backbone == "vit" and args.freeze_backbone_steps > 0:
        for p in net.backbone_parameters():
            p.requires_grad_(False)

    net.train()
    for step in range(args.steps):
        if args.backbone == "vit" and step == args.freeze_backbone_steps and args.freeze_backbone_steps > 0:
            for p in net.backbone_parameters():
                p.requires_grad_(True)

        if base_method == "supervised_lidar_oracle":
            idx = torch.randint(0, len(lab_imgs), (args.batch_size,), generator=gen)
            x0 = lab_imgs[idx].to(device=device, dtype=torch.float32) / 255.0
            y0 = lab_kap[idx].to(device=device)
            vm0 = lab_vm[idx].to(device=device)
            sh = torch.randint(0, W, (args.batch_size,), generator=gen).to(device)
            base = torch.arange(W, device=device).unsqueeze(0)
            w_idx = (base - sh.unsqueeze(1)) % W
            x0 = torch.gather(x0, -1, w_idx[:, None, None, :].expand(args.batch_size, 3, H, W))
            y0 = torch.gather(y0, -1, w_idx[:, None, None, :].expand(args.batch_size, 1, H, W))
            vm0 = torch.gather(vm0, -1, w_idx[:, None, None, :].expand(args.batch_size, 1, H, W))

            ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else torch.no_grad()
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    f0, k0 = net(x0)
                    l1_m = (F.smooth_l1_loss(k0.float(), y0, beta=0.06, reduction="none") * vm0).sum() / vm0.sum().clamp_min(1.0)
                    loss = l1_m + 0.05 * masked_spatial_vicreg(f0.float(), vm0)
            else:
                f0, k0 = net(x0)
                l1_m = (F.smooth_l1_loss(k0, y0, beta=0.06, reduction="none") * vm0).sum() / vm0.sum().clamp_min(1.0)
                loss = l1_m + 0.05 * masked_spatial_vicreg(f0, vm0)
        else:
            p_idx = torch.randint(0, len(pairs_np), (args.batch_size,), generator=gen).numpy()
            ss, t0s, t1s = pairs_np[p_idx, 0], pairs_np[p_idx, 1], pairs_np[p_idx, 2]
            x0 = imgs_tr[ss, t0s].to(device=device, dtype=torch.float32) / 255.0
            x1 = imgs_tr[ss, t1s].to(device=device, dtype=torch.float32) / 255.0
            m0 = msks_tr[ss, t0s].to(device=device, dtype=torch.float32).unsqueeze(1)
            m1 = msks_tr[ss, t1s].to(device=device, dtype=torch.float32).unsqueeze(1)
            R0 = R_tr[ss, t0s].to(device=device)
            R1 = R_tr[ss, t1s].to(device=device)
            p0 = x_tr[ss, t0s].to(device=device)
            p1 = x_tr[ss, t1s].to(device=device)

            dR01 = torch.bmm(R1, R0.transpose(1, 2))
            dt01 = torch.bmm(R0, (p1 - p0).unsqueeze(-1)).squeeze(-1)
            dR10 = dR01.transpose(1, 2)
            dt10 = torch.bmm(R1, (p0 - p1).unsqueeze(-1)).squeeze(-1)

            if base_method == "pure_rotation_control":
                dt01 = torch.zeros_like(dt01)
                dt10 = torch.zeros_like(dt10)

            x0, x1, m0, m1, dR01, dt01, dR10, dt10 = augment_azimuth_roll_pair_gpu(
                x0, x1, m0, m1, dR01, dt01, dR10, dt10, gen
            )
            if use_exp_jitter:
                x0 = apply_exposure_jitter_dev(x0, gen)
                x1 = apply_exposure_jitter_dev(x1, gen)

            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    f0, k0 = net(x0)
                    f1, k1 = net(x1)
            else:
                f0, k0 = net(x0)
                f1, k1 = net(x1)

            # Compute geometric spherical warping & losses strictly in float32 for numerical exactness
            f0, k0, f1, k1 = f0.float(), k0.float(), f1.float(), k1.float()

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

            elif base_method in ("dense_photometric_sfm", "dense_photometric_std"):
                src0 = per_frame_masked_std(x0, m0) if base_method == "dense_photometric_std" else x0
                src1 = per_frame_masked_std(x1, m1) if base_method == "dense_photometric_std" else x1
                sig = 0.50 if base_method == "dense_photometric_std" else 0.10
                loss_rgb = 0.0
                for sc, rays_s, w_s in [(1, rays_1, 1.0), (2, rays_2, 0.5), (4, rays_4, 0.25)]:
                    xs0 = src0 if sc == 1 else F.avg_pool2d(src0, sc)
                    xs1 = src1 if sc == 1 else F.avg_pool2d(src1, sc)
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
                        masked_cauchy((xs0 - x1_w).pow(2).mean(dim=1, keepdim=True), v01, sig)
                        + masked_cauchy((xs1 - x0_w).pow(2).mean(dim=1, keepdim=True), v10, sig)
                    )
                loss = loss_rgb + 0.002 * (edge_aware_smoothness(k0, x0) + edge_aware_smoothness(k1, x1))

            elif base_method == "dense_photometric_ssim":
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
                loss = loss_rgb + 0.002 * (edge_aware_smoothness(k0, x0) + edge_aware_smoothness(k1, x1))

            elif base_method in ("dense_se3_360jepa", "dense_se3_conv3x3", "pure_rotation_control"):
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
                loss_tok = 0.50 * (masked_spatial_vicreg(e0, m0) + masked_spatial_vicreg(e1, m1))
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
                raise ValueError(f"Unknown method: {method}")

        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
        sched.step()

        if (step + 1) % max(1, args.steps // 4) == 0:
            print(f"    [{method:25s}|s={seed}] step {step+1:4d}/{args.steps} | loss={float(loss.item()):.4f} ({time.time()-t0:.1f}s)", flush=True)

    train_sec = round(time.time() - t0, 1)
    eval_dir = base_method != "so3_360jepa"
    metrics, vis_maps = eval_holo360d_gpu(
        net, tr_npz, te_npz, device=device, eval_direct=eval_dir, train_t_end=train_t_end, amp_dtype=amp_dtype
    )
    return {
        "method": method,
        "seed": seed,
        "train_sec": train_sec,
        "params": sum(p.numel() for p in net.parameters()),
        "metrics": metrics,
        "vis_maps": vis_maps,
    }


def save_unseen_figure(te_npz: dict, vis_maps: dict[str, np.ndarray], out_png: Path) -> None:
    """Save crisp visual comparison strictly on COMPLETELY UNSEEN official Holo360D test buildings."""
    S_te, T_te = te_npz["imgs"].shape[:2]
    H, W = te_npz["imgs"].shape[-2:]
    t_mid = T_te // 2
    n_cols = min(4, S_te)
    names = te_npz["names"] if "names" in te_npz else [f"Unseen_{i}" for i in range(S_te)]

    tw, th = 280, 140
    pad_x, pad_y = 12, 12
    label_w = 245
    top_h = 36
    bar_h = 56

    cand_rows = [
        ("Real 360-deg RGB (Unseen)", "rgb"),
        ("Real LiDAR GT Disp (1/d*)", "gt"),
        ("SO(3) 360-JEPA ViT (probe)", "so3_360jepa"),
        ("Photometric SfM ViT (RGB)", "dense_photometric_sfm"),
        ("Dense SE(3) ViT 1x1 (ours)", "dense_se3_360jepa"),
        ("Dense SE(3) ViT 3x3 (ours)", "dense_se3_conv3x3"),
        ("Dense SE(3) 3x3 + Exp (ours)", "dense_se3_conv3x3_exp"),
    ]
    row_specs = [r for r in cand_rows if r[1] in ("rgb", "gt") or r[1] in vis_maps]

    cw = label_w + n_cols * tw + (n_cols + 1) * pad_x
    ch = top_h + len(row_specs) * th + (len(row_specs) + 1) * pad_y + bar_h
    canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = font_b = font_s = ImageFont.load_default()
    for fp, fpb in (
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Helvetica.ttc"),
    ):
        if Path(fp).exists():
            font = ImageFont.truetype(fp, 15)
            font_b = ImageFont.truetype(fpb if Path(fpb).exists() else fp, 15)
            font_s = ImageFont.truetype(fp, 13)
            break

    vmax = 1.25
    for j in range(n_cols):
        x0 = label_w + pad_x + j * (tw + pad_x)
        draw.text((x0 + 18, 10), f"Unseen: {names[j]}", fill=(20, 24, 34), font=font_b)

    for r_i, (title, key) in enumerate(row_specs):
        y0 = top_h + pad_y + r_i * (th + pad_y)
        draw.text((12, y0 + th // 2 - 10), title, fill=(20, 24, 34), font=font_b if "ours" in title else font)
        for j in range(n_cols):
            x0 = label_w + pad_x + j * (tw + pad_x)
            msk = te_npz["masks"][j, t_mid] > 0
            if key == "rgb":
                arr = np.transpose(te_npz["imgs"][j, t_mid], (1, 2, 0))
            elif key == "gt":
                dep_j = te_npz["depths"][j, t_mid]
                valid = msk & np.isfinite(dep_j) & (dep_j > 0.30) & (dep_j < 50.0)
                kap = np.where(valid, 1.0 / np.clip(dep_j, 0.30, 100.0), 0.0)
                arr = colorize_disparity(kap, vmax=vmax)
                arr[~msk] = (28, 30, 36)
            else:
                arr = colorize_disparity(vis_maps[key][j], vmax=vmax)
                arr[~msk] = (28, 30, 36)
            tile = Image.fromarray(arr).resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(tile, (x0, y0))
            draw.rectangle([x0, y0, x0 + tw - 1, y0 + th - 1], outline=(70, 78, 92), width=2)

    by0 = ch - bar_h + 10
    by1 = by0 + 16
    bx0, bx1 = 300, cw - 120
    grad = np.linspace(0.0, vmax, bx1 - bx0, dtype=np.float32)[None, :].repeat(by1 - by0, axis=0)
    canvas.paste(Image.fromarray(colorize_disparity(grad, vmax=vmax)), (bx0, by0))
    draw.rectangle([bx0, by0, bx1 - 1, by1 - 1], outline=(70, 78, 92), width=1)
    draw.text((18, by0 + 1), "Metric Inverse Depth (1/d):", fill=(25, 30, 40), font=font_s)
    for frac, txt in [(0.0, "0.0 m^-1 (far/sky)"), (0.50, "0.63 m^-1"), (1.0, ">=1.25 m^-1 (0.8m)")]:
        tx = int(bx0 + frac * (bx1 - bx0))
        ax = tx - 35 if frac == 0.0 else (tx - 68 if frac == 1.0 else tx - 26)
        draw.text((ax, by1 + 6), txt, fill=(25, 30, 40), font=font_s)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, dpi=(240, 240))
    print(f"Saved unseen-building depth comparison -> {out_png}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU ViT-S/14 Dense SE(3)-Parallax 360-JEPA on Holo360D")
    ap.add_argument("--backbone", choices=["vit", "unet"], default="vit")
    ap.add_argument("--vit-model", type=str, default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--height", type=int, default=140, help="Must be divisible by 14 for ViT-S/14 (140 or 224)")
    ap.add_argument("--width", type=int, default=280, help="2:1 equirectangular width (280 or 448)")
    ap.add_argument("--n-train-scenes", type=int, default=24)
    ap.add_argument("--n-test-scenes", type=int, default=6)
    ap.add_argument("--n-seq-train", type=int, default=80)
    ap.add_argument("--n-depth-train", type=int, default=24)
    ap.add_argument("--n-seq-test", type=int, default=36)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--backbone-lr", type=float, default=5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--freeze-backbone-steps", type=int, default=120)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", type=str, nargs="+", default=[
        "supervised_lidar_oracle",
        "so3_360jepa",
        "pure_rotation_control",
        "dense_photometric_sfm",
        "dense_se3_360jepa",
        "dense_se3_conv3x3",
        "dense_photometric_sfm_exp",
        "dense_photometric_std_exp",
        "dense_photometric_ssim_exp",
        "dense_se3_conv3x3_exp",
    ])
    ap.add_argument("--train-npz", type=str, default=None, help="Optional prebuilt train .npz path")
    ap.add_argument("--test-npz", type=str, default=None, help="Optional prebuilt test .npz path")
    ap.add_argument("--data-dir", type=str, default=str(ROOT / "paper_se3_360jepa/data_gpu"))
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "paper_se3_360jepa/results_gpu"))
    ap.add_argument("--out-tag", type=str, default="vit_holo360d_gpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing JSON and restart from scratch")
    ap.add_argument("--prepare-only", action="store_true", help="Only stream & cache datasets, then exit")
    args = ap.parse_args()
    args.amp = not args.no_amp
    args.resume = not args.no_resume

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.train_npz and args.test_npz:
        tr_path, te_path = Path(args.train_npz), Path(args.test_npz)
    else:
        tr_path, te_path = prepare_gpu_datasets(
            out_dir=data_dir,
            H=args.height,
            W=args.width,
            n_train_scenes=args.n_train_scenes,
            n_test_scenes=args.n_test_scenes,
            n_seq_train=args.n_seq_train,
            n_depth_train=args.n_depth_train,
            n_seq_test=args.n_seq_test,
        )
    if args.prepare_only:
        print("Dataset preparation complete (--prepare-only).", flush=True)
        return

    tr_npz = dict(np.load(tr_path, allow_pickle=True))
    te_npz = dict(np.load(te_path, allow_pickle=True))
    print(
        f"Loaded Train {tr_npz['imgs'].shape} & Unseen Test {te_npz['imgs'].shape} | "
        f"backbone={args.backbone} ({args.vit_model if args.backbone == 'vit' else 'RealSphereUNet'})",
        flush=True,
    )

    t0 = time.time()
    results = []
    vis_maps: dict[str, np.ndarray] = {}
    out_json = out_dir / f"{args.out_tag}.json"
    vis_npz_path = out_dir / f"{args.out_tag}_vis.npz"
    done_pairs: set[tuple[str, int]] = set()
    prev_params = None

    # Auto-resume from existing incremental JSON + cached visual maps on Google Drive / disk!
    if args.resume and out_json.exists():
        try:
            prev = json.loads(out_json.read_text())
            prev_params = prev.get("params")
            for sm, rows in prev.get("per_seed", {}).items():
                for row in rows:
                    sd = int(row["seed"])
                    tsec = float(row.get("train_sec", 0.0))
                    mets = {k: v for k, v in row.items() if k not in ("seed", "train_sec")}
                    results.append({"method": sm, "seed": sd, "train_sec": tsec, "params": prev_params or 0, "metrics": mets, "vis_maps": None})
                    done_pairs.add((sm, sd))
            if vis_npz_path.exists():
                vz = np.load(vis_npz_path)
                for k in vz.files:
                    vis_maps[k] = vz[k]
            print(f"Resumed {len(done_pairs)} completed runs (+ {len(vis_maps)} vis maps) from {out_json}", flush=True)
        except Exception as exc:
            print(f"  [warn] Could not resume from {out_json} ({exc}); starting fresh.", flush=True)

    for seed in args.seeds:
        for meth in args.methods:
            if (meth, seed) in done_pairs:
                print(f"  SKIP [{meth:25s}|s={seed}] (already saved in {out_json.name})", flush=True)
                continue
            r = train_one_method_gpu(meth, seed, tr_npz, te_npz, args, device)
            results.append(r)
            if r["vis_maps"] is not None and meth not in vis_maps:
                vis_maps[meth] = r["vis_maps"]
                np.savez_compressed(vis_npz_path, **vis_maps)
            m = r["metrics"]
            d_str = (
                f"ho_dir R2={m['ho_direct_r2']:+.3f} r={m['ho_direct_corr']:+.3f} d1={m['ho_direct_delta1']*100:.1f}% | "
                f"UNSEEN R2={m['unseen_direct_r2']:+.3f} r={m['unseen_direct_corr']:+.3f} d1={m['unseen_direct_delta1']*100:.1f}%"
                if "ho_direct_r2" in m
                else f"ho_probe R2={m['ho_probe_r2']:+.3f} | UNSEEN probe R2={m['unseen_probe_r2']:+.3f}"
            )
            print(f"  DONE [{meth:25s}|s={seed}] {r['train_sec']:5.1f}s | {d_str}", flush=True)

            # Free GPU VRAM cleanly between sequential runs to prevent fragmentation across 10+ runs
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Incrementally persist JSON after every run so Colab disconnects never lose progress!
            summary, per_seed = {}, {}
            seen_meths = list(dict.fromkeys(x["method"] for x in results))
            for sm in seen_meths:
                rows = sorted([x for x in results if x["method"] == sm], key=lambda x: x["seed"])
                per_seed[sm] = [{"seed": x["seed"], "train_sec": x["train_sec"], **x["metrics"]} for x in rows]
                keys = list(rows[0]["metrics"].keys())
                summary[sm] = {
                    k: {
                        "mean": round(float(np.mean([x["metrics"][k] for x in rows])), 4),
                        "std": round(float(np.std([x["metrics"][k] for x in rows])), 4),
                        "min": round(float(np.min([x["metrics"][k] for x in rows])), 4),
                        "max": round(float(np.max([x["metrics"][k] for x in rows])), 4),
                    }
                    for k in keys
                }
                summary[sm]["train_sec_mean"] = round(float(np.mean([x["train_sec"] for x in rows])), 1)
            out_json.write_text(
                json.dumps(
                    {
                        "config": vars(args),
                        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                        "params": next((x["params"] for x in results if x.get("params")), prev_params or 0),
                        "total_wall_sec": round(time.time() - t0, 1),
                        "summary": summary,
                        "per_seed": per_seed,
                    },
                    indent=2,
                )
                + "\n"
            )
        if vis_maps:
            save_unseen_figure(te_npz, vis_maps, out_dir / f"fig_{args.out_tag}_unseen.png")

    if vis_maps:
        save_unseen_figure(te_npz, vis_maps, out_dir / f"fig_{args.out_tag}_unseen.png")
    print(f"All runs complete! Results saved -> {out_json} ({round(time.time() - t0, 1)}s)", flush=True)


if __name__ == "__main__":
    main()
