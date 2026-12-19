#!/usr/bin/env python3
"""Exhaustively identify the 100% exact Holo360D (pose, ERP ray) convention via LiDAR depth reprojection consistency."""

from __future__ import annotations

import io
import itertools
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paper_se3_360jepa.probe_holo360d import RemoteHTTPFile, decode_exr_float32_zip16, parse_pose


def sample_erp_scalar(img: np.ndarray, u_norm: np.ndarray, v_norm: np.ndarray) -> np.ndarray:
    """Nearest-neighbor / bilinear sample of HxW map at u_norm in [0,1), v_norm in [0,1]."""
    H, W = img.shape[:2]
    u = (u_norm % 1.0) * W - 0.5
    v = np.clip(v_norm, 0.0, 1.0) * H - 0.5
    u0 = np.floor(u).astype(np.int32) % W
    v0 = np.clip(np.round(v).astype(np.int32), 0, H - 1)
    return img[v0, u0]


def main():
    url = "https://huggingface.co/datasets/ouou123/Holo360D/resolve/main/test/Indoor_016.zip"
    rf = RemoteHTTPFile(url)
    with zipfile.ZipFile(rf, "r") as zf:
        names = zf.namelist()
        rgbs = sorted([n for n in names if "/rgb/" in n and n.endswith(".jpg")])
        poses = sorted([n for n in names if "/poses/" in n and n.endswith(".txt")])
        mdepths = sorted([n for n in names if "/mesh_depth/" in n and n.endswith(".exr")])
        masks = sorted([n for n in names if "/mask/" in n and n.endswith(".jpg")])
        pose_map = {Path(n).stem: n for n in poses}
        dep_map = {Path(n).stem: n for n in mdepths}
        mask_map = {Path(n).stem: n for n in masks}
        stems = [Path(n).stem for n in rgbs if Path(n).stem in pose_map and Path(n).stem in dep_map]

        H_out, W_out = 72, 144

        def load(idx):
            st = stems[idx]
            rgb = np.asarray(Image.open(io.BytesIO(zf.read(f"Indoor_016/rgb/{st}.jpg"))).convert("RGB").resize((W_out, H_out), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            dep_f = decode_exr_float32_zip16(zf.read(dep_map[st]))
            dep = np.asarray(Image.fromarray(dep_f).resize((W_out, H_out), Image.Resampling.NEAREST), dtype=np.float32)
            msk = np.asarray(Image.open(io.BytesIO(zf.read(mask_map[st]))).convert("L").resize((W_out, H_out), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
            t, R = parse_pose(zf.read(pose_map[st]).decode("utf-8"))
            return rgb, dep, msk, t, R

        pairs = [(load(20), load(24)), (load(50), load(56))]

    # Standard base spherical ray grid: d_base = [cos(th)*cos(ph), cos(th)*sin(ph), sin(th)]
    jj, ii = np.meshgrid((np.arange(W_out) + 0.5) / W_out, (np.arange(H_out) + 0.5) / H_out)
    theta = (0.5 - ii) * np.pi
    phi = (jj - 0.5) * 2.0 * np.pi
    d_base = np.stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), np.sin(theta)], axis=-1)

    # All 48 signed permutation matrices C in O(3) mapping d_base -> d_cam = C @ d_base
    # Plus 2 pose conventions (c2w vs w2c) x 2 transpose options (R row vs col) -> 192 total checks!
    perms = list(itertools.permutations([0, 1, 2]))
    signs = list(itertools.product([-1.0, 1.0], repeat=3))
    C_list = []
    for p in perms:
        for sg in signs:
            C = np.zeros((3, 3), dtype=np.float64)
            for row, (col, s) in enumerate(zip(p, sg)):
                C[row, col] = s
            C_list.append((p, sg, C))

    results = []
    for pose_mode in ["c2w", "w2c", "c2w_RT", "w2c_RT"]:
        for p, sg, C in C_list:
            dep_errs = []
            rgb_errs_se3 = []
            rgb_errs_so3 = []
            for (rgb0, dep0, msk0, t0, R0), (rgb1, dep1, msk1, t1, R1) in pairs:
                valid = (dep0 > 0.25) & (dep0 < 30.0) & (msk0 > 0.5) & np.isfinite(dep0)
                if pose_mode == "c2w":
                    dR = R1.T @ R0
                    dt = R0.T @ (t1 - t0)
                elif pose_mode == "c2w_RT":
                    dR = R1 @ R0.T
                    dt = R0 @ (t1 - t0)
                elif pose_mode == "w2c":
                    dR = R1 @ R0.T
                    dt = R0 @ (R0.T @ t0 - R1.T @ t1)
                else:
                    dR = R1.T @ R0
                    dt = R0.T @ (R0 @ t0 - R1 @ t1)

                # Rotate dR and dt into d_base coordinates via C^T dR C and C^T dt!
                dR_b = C.T @ dR @ C
                dt_b = C.T @ dt

                # SE(3) point transform in d_base coords: P1 = dR_b @ (dep0 * d_base - dt_b)
                P1 = np.einsum("ij,hwj->hwi", dR_b, dep0[..., None] * d_base - dt_b[None, None, :])
                r1_pred = np.linalg.norm(P1, axis=-1)
                u1 = P1 / np.maximum(r1_pred[..., None], 1e-6)
                ph1 = np.arctan2(u1[..., 1], u1[..., 0])
                th1 = np.arcsin(np.clip(u1[..., 2], -1.0, 1.0))
                un1 = (ph1 / (2.0 * np.pi)) + 0.5
                vn1 = 0.5 - th1 / np.pi

                dep1_s = sample_erp_scalar(dep1, un1, vn1)
                msk1_s = sample_erp_scalar(msk1, un1, vn1)
                vboth = valid & (dep1_s > 0.25) & (dep1_s < 30.0) & (msk1_s > 0.5)
                if vboth.sum() < 500:
                    dep_errs.append(99.0)
                    rgb_errs_se3.append(1.0)
                    rgb_errs_so3.append(1.0)
                    continue
                dep_errs.append(float(np.median(np.abs(r1_pred[vboth] - dep1_s[vboth]))))
                # RGB SE(3) vs SO(3)
                rgb1_s = sample_erp_scalar(rgb1, un1, vn1)
                rgb_errs_se3.append(float(np.mean(np.abs(rgb0[vboth] - rgb1_s[vboth]))))

                u1_so3 = np.einsum("ij,hwj->hwi", dR_b, d_base)
                ph_s = np.arctan2(u1_so3[..., 1], u1_so3[..., 0])
                th_s = np.arcsin(np.clip(u1_so3[..., 2], -1.0, 1.0))
                rgb1_so3 = sample_erp_scalar(rgb1, (ph_s / (2.0 * np.pi)) + 0.5, 0.5 - th_s / np.pi)
                rgb_errs_so3.append(float(np.mean(np.abs(rgb0[vboth] - rgb1_so3[vboth]))))

            results.append((float(np.mean(dep_errs)), float(np.mean(rgb_errs_se3)), float(np.mean(rgb_errs_so3)), pose_mode, p, sg))

    results.sort(key=lambda x: x[0])
    print("Top 10 exact Holo360D conventions by LiDAR median depth reprojection error (meters):")
    for de, r_se3, r_so3, pm, p, sg in results[:10]:
        print(f"  dep_med_err={de:.4f}m | rgb_SE3={r_se3:.4f} vs rgb_SO3={r_so3:.4f} (gain={r_so3-r_se3:+.4f}) | {pm:6s} perm={p} sign={sg}")


if __name__ == "__main__":
    main()
