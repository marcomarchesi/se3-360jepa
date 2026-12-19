#!/usr/bin/env python3
"""Experiment 5: Noisy Odometry Drift & Uncalibrated Translation Scale Robustness (Task C).

Tests graceful degradation and Theorem 2 Part 2 (scale-invariant metric recovery) of our
single-pass all-pairs world-frame SE(3)-JEPA (`se3_cauchy_world_sym`, 58,299 params, 160 epochs)
on the occluded 360-deg pixel benchmark (`taskC_train_val.npz` -> untouched `taskC_test.npz`):

Conditions (7 conditions x 3 seeds = 21 runs):
  1. clean_0deg_0pct   : Clean odometry reference (0 deg/step rot, 0% trans)
  2. noise_1deg_5pct   : Realistic IMU/VIO drift (1 deg/step rot + 5% trans, integrated over 32 steps)
  3. noise_2deg_10pct  : Moderate degraded odometry (2 deg/step rot + 10% trans, integrated)
  4. noise_5deg_20pct  : Severe odometry drift (5 deg/step rot + 20% trans, integrated)
  5. uncal_global_0.4x : Unknown constant global scale alpha=0.40 on dt (tests Theorem 2 Part 2)
  6. uncal_unit_dir    : Unit-direction translation only (dt / ||dt||, zero speed magnitude)
  7. uncal_ep_scale    : Per-episode random unknown scale alpha_e ~ U[0.5, 1.5] (monocular VO regime)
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
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_se3_360jepa.run_taskC_5seed_paper import (
    EPOCHS,
    EXPECTED_PARAMS,
    augment_o2_z2_exact,
    compute_world_cam_pos,
)
from scripts.eval_taskC_common_harness import PRIVATE_TEST_PATH, TRAIN_VAL_PATH, eval_taskC_encoder
from scripts.prepare_pixel360_data import H, W, Pixel360Encoder
from scripts.run_pixel360_se3_benchmark import K_STEP, load_regime_split


def integrate_noisy_odometry(
    R_clean: np.ndarray,
    dw_clean: np.ndarray,
    dt_clean: np.ndarray,
    condition: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Corrupt per-step (dw, dt) and integrate noisy (R_tilde, x_tilde) across each episode.

    Notice R_tilde_{t+1} = exp(dw_tilde_t) @ R_tilde_t and x_tilde_{t+1} = x_tilde_t + R_tilde_t^T dt_tilde_t,
    so per-step sensor noise accumulates as realistic multi-step odometry drift!
    """
    rng = np.random.default_rng(77000 + seed * 31)
    N, T = R_clean.shape[:2]
    dw = dw_clean.copy().astype(np.float64)
    dt = dt_clean.copy().astype(np.float64)

    rot_deg = 0.0
    trans_rel = 0.0
    if condition == "clean_0deg_0pct":
        pass
    elif condition == "noise_1deg_5pct":
        rot_deg, trans_rel = 1.0, 0.05
    elif condition == "noise_2deg_10pct":
        rot_deg, trans_rel = 2.0, 0.10
    elif condition == "noise_5deg_20pct":
        rot_deg, trans_rel = 5.0, 0.20
    elif condition == "uncal_global_0.4x":
        dt = 0.40 * dt
    elif condition == "uncal_unit_dir":
        norms = np.linalg.norm(dt, axis=-1, keepdims=True)
        # Keep mean step norm ~1 unitless direction (pure heading vector)
        dt = dt / np.maximum(norms, 1e-6)
    elif condition == "uncal_ep_scale":
        scales = rng.uniform(0.5, 1.5, size=(N, 1, 1))
        dt = dt * scales
    else:
        raise ValueError(f"Unknown condition: {condition}")

    if rot_deg > 0.0:
        # Per-step isotropic axis-angle perturbation with angular RMS = rot_deg
        rot_rad_per_axis = math.radians(rot_deg) / math.sqrt(3.0)
        dw = dw + rng.normal(0.0, rot_rad_per_axis, size=dw.shape)

    if trans_rel > 0.0:
        dt_rms = float(np.sqrt(np.mean(dt_clean.astype(np.float64) ** 2)))
        dt = dt + rng.normal(0.0, trans_rel * dt_rms, size=dt.shape)

    # Integrate R_tilde starting from R_clean[:, 0] (episode gauge origin)
    R_tilde = np.zeros_like(R_clean, dtype=np.float64)
    R_tilde[:, 0] = R_clean[:, 0].astype(np.float64)
    for t in range(T - 1):
        dR_t = Rotation.from_rotvec(dw[:, t]).as_matrix()  # (N, 3, 3)
        R_tilde[:, t + 1] = np.einsum("nij,njk->nik", dR_t, R_tilde[:, t])

    R_tilde_f32 = R_tilde.astype(np.float32)
    dt_f32 = dt.astype(np.float32)
    x_tilde = compute_world_cam_pos(R_tilde_f32, dt_f32)
    x_clean = compute_world_cam_pos(R_clean, dt_clean)

    # Measure integrated end-of-episode drift (t = T-1)
    R_err = np.einsum("nij,nkj->nik", R_tilde[:, -1], R_clean[:, -1].astype(np.float64))
    tr = np.clip((np.trace(R_err, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
    rot_drift_deg = float(np.degrees(np.mean(np.arccos(tr))))
    pos_drift_m = float(np.mean(np.linalg.norm(x_tilde[:, -1] - x_clean[:, -1], axis=-1)))
    drift_stats = {
        "end_rot_drift_deg": round(rot_drift_deg, 2),
        "end_pos_drift_m": round(pos_drift_m, 3),
    }
    return R_tilde_f32, x_tilde, drift_stats


def train_and_eval_condition(job: dict) -> dict:
    torch.set_num_threads(job["threads"])
    t0 = time.time()
    cond = job["condition"]
    seed = job["seed"]
    epochs = job["epochs"]

    tv_npz = np.load(TRAIN_VAL_PATH)
    te_npz = np.load(PRIVATE_TEST_PATH)

    torch.manual_seed(seed)
    np.random.seed(seed)

    enc = Pixel360Encoder(latent_dim=3)
    assert sum(p.numel() for p in enc.parameters()) == EXPECTED_PARAMS

    imgs = torch.from_numpy(tv_npz["tp_tr_imgs"].astype(np.float32) / 255.0)
    R_noisy, x_noisy, drift_stats = integrate_noisy_odometry(
        tv_npz["tp_tr_R"],
        tv_npz["tp_tr_dw"],
        tv_npz["tp_tr_dt"],
        condition=cond,
        seed=seed,
    )
    R = torch.from_numpy(R_noisy)
    x_w = torch.from_numpy(x_noisy)
    N, T = imgs.shape[:2]

    # Exact same single-pass Cauchy world-frame recipe as Experiment 3 (zero retuning!)
    lr = 2e-3
    warmup = 10
    K_sub = job["k_sub"]
    ep_batch = job["ep_batch"]
    # Self-supervised scale-equivariant Cauchy schedule normalized by observed trajectory displacement RMS
    # (uses ONLY observed noisy/uncalibrated x_noisy; identical to (1.2 -> 0.35) on clean metric odometry!)
    x_disp_rms = float(torch.sqrt(torch.mean((x_w[:, 1:] - x_w[:, :-1]).pow(2))))
    scale_x = max(x_disp_rms / 0.2183, 0.05)
    s_start, s_end = 1.2 * scale_x, 0.35 * scale_x
    lam_c = 0.002

    # Scale Cauchy sigma proportionally if dt magnitude is dramatically rescaled (e.g. unit_dir has ~2.8x larger steps)
    # Wait: keep s_start/s_end strictly FIXED so we test uncalibrated scale with ZERO hyperparameter knowledge!
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)

    for ep in range(epochs):
        if ep < warmup:
            cur_lr = lr * (0.1 + 0.9 * (ep + 1) / warmup)
        else:
            prog = (ep - warmup) / max(epochs - warmup, 1)
            cur_lr = lr * (0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        frac = ep / max(epochs - 1, 1)
        cur_s = s_start * (1.0 - frac) + s_end * frac

        enc.train()
        perm = torch.randperm(N)
        for i in range(0, N, ep_batch):
            idx = perm[i : i + ep_batch]
            B_ep = len(idx)
            t_idx = torch.randperm(T)[:K_sub]
            x_in = imgs[idx][:, t_idx].reshape(-1, 3, H, W)
            x_aug, M = augment_o2_z2_exact(x_in)
            z_aug = enc(x_aug)
            z = torch.bmm(M.transpose(1, 2), z_aug.unsqueeze(-1)).squeeze(-1).reshape(B_ep, K_sub, 3)

            R_b = R[idx][:, t_idx]
            xw_b = x_w[idx][:, t_idx]
            u = torch.matmul(R_b.transpose(-1, -2), z.unsqueeze(-1)).squeeze(-1)
            w = u + xw_b
            diff = w.unsqueeze(2) - w.unsqueeze(1)
            dist_sq = (diff ** 2).sum(dim=-1)
            loss = (0.5 * (cur_s ** 2) * torch.log1p(dist_sq / (cur_s ** 2))).mean()
            loss = loss + lam_c * (u.mean(dim=(0, 1)) ** 2).sum()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
            opt.step()

    train_sec = round(time.time() - t0, 1)

    # Evaluate frozen encoder on UNTOUCHED PRIVATE TEST SPLIT
    tr = load_regime_split(tv_npz, "tp_tr", K_STEP)
    te = load_regime_split(te_npz, "tp_te", K_STEP)
    qd_tr = tv_npz["tp_tr_q_dyn"]
    qd_te = te_npz["tp_te_q_dyn"]
    test_metrics = eval_taskC_encoder(enc, tr, te, qd_tr, qd_te, False, eval_seed=1400 + seed)

    # Direct Theorem 2 scale-aligned geometric check: fit ONLY scalar alpha and 3D origin offset c0
    # z_t ≈ alpha * p_t + R_t c0  =>  R_t^T z_t ≈ alpha * (R_t^T p_t) + c0
    enc.eval()
    with torch.no_grad():
        imgs_te_f = torch.from_numpy(te["imgs"].astype(np.float32) / 255.0)
        Nte, Tte = imgs_te_f.shape[:2]
        z_te = torch.cat([enc(imgs_te_f[i : i + 16].reshape(-1, 3, H, W)) for i in range(0, Nte, 16)]).numpy().reshape(Nte, Tte, 3)

    u_z = np.einsum("ntij,ntj->nti", te["R"].transpose(0, 1, 3, 2), z_te).reshape(-1, 3)
    u_p = np.einsum("ntij,ntj->nti", te["R"].transpose(0, 1, 3, 2), te["p"]).reshape(-1, 3)
    u_zc = u_z - u_z.mean(axis=0, keepdims=True)
    u_pc = u_p - u_p.mean(axis=0, keepdims=True)
    alpha_hat = float(np.sum(u_zc * u_pc) / max(np.sum(u_pc * u_pc), 1e-8))
    c0_hat = (u_z - alpha_hat * u_p).mean(axis=0)
    p_hat = (z_te - np.einsum("ntij,j->nti", te["R"], c0_hat)) / max(abs(alpha_hat), 1e-4)
    if alpha_hat < 0:
        p_hat = -p_hat
    ss_res = float(np.sum((te["p"] - p_hat) ** 2))
    ss_tot = float(np.sum((te["p"] - te["p"].mean(axis=(0, 1), keepdims=True)) ** 2))
    direct_scale_aligned_r2 = 1.0 - ss_res / max(ss_tot, 1e-8)

    test_metrics["learned_scale_alpha"] = round(alpha_hat, 4)
    test_metrics["direct_scale_aligned_pos_r2"] = round(direct_scale_aligned_r2, 4)
    test_metrics["end_rot_drift_deg"] = drift_stats["end_rot_drift_deg"]
    test_metrics["end_pos_drift_m"] = drift_stats["end_pos_drift_m"]

    return {
        "condition": cond,
        "seed": seed,
        "train_sec": train_sec,
        "test_metrics": test_metrics,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--k-sub", type=int, default=16)
    ap.add_argument("--ep-batch", type=int, default=6)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--conditions", type=str, nargs="+", default=None)
    ap.add_argument("--out-name", type=str, default="odometry_robustness_test.json")
    args = ap.parse_args()

    all_conditions = [
        "clean_0deg_0pct",
        "noise_1deg_5pct",
        "noise_2deg_10pct",
        "noise_5deg_20pct",
        "uncal_global_0.4x",
        "uncal_unit_dir",
        "uncal_ep_scale",
    ]
    conditions = args.conditions if args.conditions is not None else all_conditions
    jobs = [
        {
            "condition": c,
            "seed": s,
            "epochs": args.epochs,
            "k_sub": args.k_sub,
            "ep_batch": args.ep_batch,
            "threads": args.threads,
        }
        for c in conditions
        for s in args.seeds
    ]

    t0 = time.time()
    print(f"Launching {len(jobs)} odometry-robustness runs ({args.epochs} ep) on {args.workers} workers...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(train_and_eval_condition, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            tm = r["test_metrics"]
            print(
                f"  done [{r['condition']:18s}|s={r['seed']}] {r['train_sec']:5.1f}s | "
                f"pos={tm['r2_pos3d_lin']:+.4f} depth={tm['r2_depth_mlp']:+.4f} "
                f"zs_plan5={tm['plan5_se3_zero_shot_depth_r2']:+.3f} "
                f"alpha={tm['learned_scale_alpha']:.3f} dir_r2={tm['direct_scale_aligned_pos_r2']:+.3f} "
                f"(drift {tm['end_rot_drift_deg']:.1f}deg/{tm['end_pos_drift_m']:.2f}m)",
                flush=True,
            )

    summary = {}
    per_seed = {}
    for cond in conditions:
        rows = sorted([r for r in results if r["condition"] == cond], key=lambda x: x["seed"])
        per_seed[cond] = [{"seed": r["seed"], "train_sec": r["train_sec"], **r["test_metrics"]} for r in rows]
        keys = list(rows[0]["test_metrics"].keys())
        summary[cond] = {
            k: {
                "mean": round(float(np.mean([r["test_metrics"][k] for r in rows])), 4),
                "std": round(float(np.std([r["test_metrics"][k] for r in rows])), 4),
                "min": round(float(np.min([r["test_metrics"][k] for r in rows])), 4),
                "max": round(float(np.max([r["test_metrics"][k] for r in rows])), 4),
            }
            for k in keys
        }
        summary[cond]["train_sec_mean"] = round(float(np.mean([r["train_sec"] for r in rows])), 1)

    out_path = ROOT / "paper_se3_360jepa/data" / args.out_name
    out_path.write_text(
        json.dumps(
            {
                "config": vars(args),
                "encoder_params": EXPECTED_PARAMS,
                "total_wall_sec": round(time.time() - t0, 1),
                "summary": summary,
                "per_seed": per_seed,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nFinished {len(results)} robustness encoders in {round(time.time() - t0, 1)}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
