#!/usr/bin/env python3
"""Tier 2 Feasibility Pilot: Pixel-Level 360-degree Equirectangular JEPA (SE(3) Parallax vs SO(3) Rotation).

Tests whether the Task B geometric separation (ego_fwd_jepa failure vs ego_idm / ego_idm_fwd metric-depth
recovery) survives the jump from 12D ray vectors to raw 24x48 RGB equirectangular panoramas.

Uses:
  - Identical 58,689-param circular-padding spherical ConvNet encoder (latent_dim=9) across all 6 methods
  - Matched training budget (steps, batch_size, optimizer, cosine schedule) across all methods
  - Train-only fitting, Val-only evaluation here (Test split untouched; evaluated separately)
  - Multi-process CPU parallelism (1 thread/worker) for fast execution on Apple Silicon CPU.
"""

from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_pixel360_data import H, W, Pixel360Encoder, r2_score_np
from tools.nod_accel.reusable_eval_lib import (
    kl_whiten_loss,
    linear_r2,
    make_sigreg_grid,
    sample_unit_dirs,
    sigreg_loss,
)


def fit_mlp_callable(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    hidden: int = 96,
    steps: int = 400,
    lr: float = 4e-3,
    seed: int = 0,
):
    """Fit a standardized 2-layer GELU MLP regressor on Train and return a numpy callable."""
    torch.manual_seed(seed)
    mu_x = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd_x = (X_tr.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    mu_y = Y_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd_y = (Y_tr.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    Xt = torch.from_numpy(((X_tr - mu_x) / sd_x).astype(np.float32))
    Yt = torch.from_numpy(((Y_tr - mu_y) / sd_y).astype(np.float32))
    model = nn.Sequential(
        nn.Linear(X_tr.shape[1], hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, Y_tr.shape[1]),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    N = Xt.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, N, (min(512, N),))
        loss = F.mse_loss(model(Xt[idx]), Yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()

    def predict(X_ev: np.ndarray) -> np.ndarray:
        Xe = torch.from_numpy(((X_ev - mu_x) / sd_x).astype(np.float32))
        with torch.no_grad():
            pred_n = model(Xe).numpy()
        return pred_n * sd_y + mu_y

    return predict

LATENT_DIM = 9
TP_METHODS = [
    "passive_ray_jepa",
    "passive_sigreg",
    "ego_fwd_jepa",
    "ego_idm",
    "ego_idm_fwd",
    "ego_pred_ae",
]
PR_METHODS = [
    "passive_ray_jepa",
    "ego_fwd_jepa",
    "ego_idm_fwd",
]


class ResidualForwardHead(nn.Module):
    """Action-conditioned residual forward predictor: z_{t+1} = z_t + MLP(z_t, a_t)."""

    def __init__(self, d: int, a_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + a_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))


class PassiveLinearForwardHead(nn.Module):
    """Residual-identity linear 1-step forward predictor z_{t+1} = (I + W) z_t + b."""

    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(d, d)
        nn.init.eye_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.lin(z)


class MLPInverseHead(nn.Module):
    """Nonlinear inverse dynamics head predicting standardized ego-motion from (z_t, z_{t+1}, z_{t+1}-z_t)."""

    def __init__(self, d: int, a_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, a_dim),
        )

    def forward(self, z0: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z0, z1, z1 - z0], dim=-1))


class PixelNextDecoder(nn.Module):
    """Action-conditioned ConvTranspose2d decoder predicting next-frame RGB panorama I_{t+1}."""

    def __init__(self, d: int, a_dim: int):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d + a_dim, 64), nn.GELU(), nn.Linear(64, 32 * 3 * 6), nn.GELU())
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=4, stride=2, padding=1),  # 6x12
            nn.GELU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # 12x24
            nn.GELU(),
            nn.ConvTranspose2d(16, 3, kernel_size=4, stride=2, padding=1),  # 24x48
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h = self.fc(torch.cat([z, a], dim=-1)).view(-1, 32, 3, 6)
        return self.deconv(h)


def build_pairs_and_targets(data: np.lib.npyio.NpzFile, prefix: str, pure_rotation: bool):
    imgs = data[f"{prefix}_imgs"]  # (E, T, 3, H, W) uint8
    R = data[f"{prefix}_R"]  # (E, T, 3, 3)
    p = data[f"{prefix}_p"]  # (E, T, 3)
    c1 = data[f"{prefix}_c1"]  # (E, T, 3)
    c2 = data[f"{prefix}_c2"]  # (E, T, 3)
    dw = data[f"{prefix}_dw"]  # (E, T-1, 3)
    dt = data[f"{prefix}_dt"]  # (E, T-1, 3)
    act = dw if pure_rotation else np.concatenate([dw, dt], axis=-1)
    return {"imgs": imgs, "R": R, "p": p, "c1": c1, "c2": c2, "dw": dw, "dt": dt, "act": act}


def encode_episodes(enc: nn.Module, imgs_u8: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Encode (E, T, 3, H, W) uint8 array to (E, T, D) float32 numpy array."""
    E, T = imgs_u8.shape[:2]
    flat = imgs_u8.reshape(E * T, 3, H, W)
    zs = []
    enc.eval()
    with torch.no_grad():
        for i in range(0, E * T, batch_size):
            xb = torch.from_numpy(flat[i : i + batch_size]).float() / 255.0
            zs.append(enc(xb).numpy())
    return np.concatenate(zs, axis=0).reshape(E, T, -1).astype(np.float32)


def evaluate_frozen_encoder(
    enc: nn.Module,
    tr: dict[str, np.ndarray],
    ev: dict[str, np.ndarray],
    pure_rotation: bool,
    eval_seed: int = 777,
) -> dict[str, float]:
    """Fit linear & MLP probes + 5-step open-loop rollout predictor on Train latents, evaluate on Val/Test."""
    Z_tr_ep = encode_episodes(enc, tr["imgs"])  # (E_tr, T, D)
    Z_ev_ep = encode_episodes(enc, ev["imgs"])  # (E_ev, T, D)
    D = Z_tr_ep.shape[-1]

    Z_tr = Z_tr_ep.reshape(-1, D)
    Z_ev = Z_ev_ep.reshape(-1, D)

    # Covariance conditioning on eval split
    zc = Z_ev - Z_ev.mean(axis=0, keepdims=True)
    cov = (zc.T @ zc) / max(1, len(zc) - 1)
    eigvals = np.linalg.eigvalsh(cov)
    cov_cond = float(eigvals[-1] / max(eigvals[0], 1e-8))

    # Static targets
    p_tr, p_ev = tr["p"].reshape(-1, 3), ev["p"].reshape(-1, 3)
    r_tr = np.linalg.norm(p_tr, axis=-1, keepdims=True)
    r_ev = np.linalg.norm(p_ev, axis=-1, keepdims=True)
    ray_tr = p_tr / (r_tr + 1e-8)
    ray_ev = p_ev / (r_ev + 1e-8)
    rot_tr, rot_ev = tr["R"].reshape(-1, 9), ev["R"].reshape(-1, 9)
    cl_tr = np.concatenate([tr["c1"].reshape(-1, 3), tr["c2"].reshape(-1, 3)], axis=-1)
    cl_ev = np.concatenate([ev["c1"].reshape(-1, 3), ev["c2"].reshape(-1, 3)], axis=-1)

    r2_pos3d_lin = float(np.mean(linear_r2(Z_tr, p_tr, Z_ev, p_ev)))
    r2_depth_lin = float(np.mean(linear_r2(Z_tr, r_tr, Z_ev, r_ev)))
    r2_ray_lin = float(np.mean(linear_r2(Z_tr, ray_tr, Z_ev, ray_ev)))
    r2_skybox_rot_lin = float(np.mean(linear_r2(Z_tr, rot_tr, Z_ev, rot_ev)))
    r2_cloud_lin = float(np.mean(linear_r2(Z_tr, cl_tr, Z_ev, cl_ev)))

    # Nonlinear MLP probes for 3D position and metric depth
    pos_mlp = fit_mlp_callable(Z_tr, p_tr, hidden=96, steps=450, lr=4e-3, seed=eval_seed)
    depth_mlp = fit_mlp_callable(Z_tr, r_tr, hidden=96, steps=450, lr=4e-3, seed=eval_seed + 1)
    p_pred = pos_mlp(Z_ev)
    r_pred = depth_mlp(Z_ev)
    r2_pos3d_mlp = float(r2_score_np(p_ev, p_pred))
    r2_depth_mlp = float(r2_score_np(r_ev, r_pred))
    rmse_depth_mlp = float(np.sqrt(np.mean((r_ev - r_pred) ** 2)))

    # Frozen-encoder MLP IDM probes (dw and dt)
    Z0_tr = Z_tr_ep[:, :-1].reshape(-1, D)
    Z1_tr = Z_tr_ep[:, 1:].reshape(-1, D)
    Z0_ev = Z_ev_ep[:, :-1].reshape(-1, D)
    Z1_ev = Z_ev_ep[:, 1:].reshape(-1, D)
    pair_tr = np.concatenate([Z0_tr, Z1_tr, Z1_tr - Z0_tr], axis=-1)
    pair_ev = np.concatenate([Z0_ev, Z1_ev, Z1_ev - Z0_ev], axis=-1)

    dw_tr, dw_ev = tr["dw"].reshape(-1, 3), ev["dw"].reshape(-1, 3)
    idm_dw_mlp = fit_mlp_callable(pair_tr, dw_tr, hidden=96, steps=400, lr=4e-3, seed=eval_seed + 2)
    r2_idm_dw_mlp = float(r2_score_np(dw_ev, idm_dw_mlp(pair_ev)))

    out = {
        "r2_pos3d_lin": round(r2_pos3d_lin, 4),
        "r2_pos3d_mlp": round(r2_pos3d_mlp, 4),
        "r2_depth_lin": round(r2_depth_lin, 4),
        "r2_depth_mlp": round(r2_depth_mlp, 4),
        "rmse_depth_mlp": round(rmse_depth_mlp, 4),
        "r2_ray_lin": round(r2_ray_lin, 4),
        "r2_skybox_rot_lin": round(r2_skybox_rot_lin, 4),
        "r2_cloud_lin": round(r2_cloud_lin, 4),
        "r2_idm_dw_mlp": round(r2_idm_dw_mlp, 4),
        "cov_cond": round(cov_cond, 2),
    }

    if not pure_rotation:
        dt_tr, dt_ev = tr["dt"].reshape(-1, 3), ev["dt"].reshape(-1, 3)
        idm_dt_mlp = fit_mlp_callable(pair_tr, dt_tr, hidden=96, steps=400, lr=4e-3, seed=eval_seed + 3)
        out["r2_idm_dt_mlp"] = round(float(r2_score_np(dt_ev, idm_dt_mlp(pair_ev))), 4)

        # 5-step open-loop action-conditioned latent rollout (residual MLP dynamics fitted on Train latents)
        act_tr = tr["act"].reshape(-1, 6)
        act_mean = act_tr.mean(axis=0, keepdims=True)
        act_std = act_tr.std(axis=0, keepdims=True) + 1e-6
        in_dyn_tr = np.concatenate([Z0_tr, (act_tr - act_mean) / act_std], axis=-1)
        dz_tr = Z1_tr - Z0_tr
        dyn_mlp = fit_mlp_callable(in_dyn_tr, dz_tr, hidden=96, steps=450, lr=4e-3, seed=eval_seed + 4)

        E_ev, T = Z_ev_ep.shape[:2]
        z_roll = Z_ev_ep[:, : T - 5].reshape(-1, D).copy()
        for k in range(5):
            a_k = ev["act"][:, k : T - 5 + k].reshape(-1, 6)
            a_kn = (a_k - act_mean) / act_std
            z_roll = z_roll + dyn_mlp(np.concatenate([z_roll, a_kn], axis=-1))
        p_t5 = ev["p"][:, 5:].reshape(-1, 3)
        r_t5 = np.linalg.norm(p_t5, axis=-1, keepdims=True)
        out["plan5_pos3d_mlp_r2"] = round(float(r2_score_np(p_t5, pos_mlp(z_roll))), 4)
        out["plan5_depth_mlp_r2"] = round(float(r2_score_np(r_t5, depth_mlp(z_roll))), 4)

    return out


def train_single_job(job: dict) -> dict:
    """Worker function: train one (regime, method, seed) pixel encoder and evaluate on Val."""
    torch.set_num_threads(1)
    regime = job["regime"]
    method = job["method"]
    seed = job["seed"]
    steps = job["steps"]
    batch_size = job["batch_size"]
    lr = job["lr"]
    data_path = job["data_path"]
    pure_rotation = regime == "pure_rotation"
    pfx = "pr" if pure_rotation else "tp"

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(data_path)
    tr = build_pairs_and_targets(data, f"{pfx}_tr", pure_rotation)
    va = build_pairs_and_targets(data, f"{pfx}_va", pure_rotation)

    E_tr, T = tr["imgs"].shape[:2]
    imgs_f = torch.from_numpy(tr["imgs"]).float() / 255.0  # (E, T, 3, H, W)
    act_raw = tr["act"]  # (E, T-1, a_dim)
    a_dim = act_raw.shape[-1]
    a_mean = act_raw.reshape(-1, a_dim).mean(axis=0)
    a_std = act_raw.reshape(-1, a_dim).std(axis=0) + 1e-6
    act_n = torch.from_numpy((act_raw - a_mean) / a_std).float()  # (E, T-1, a_dim)

    enc = Pixel360Encoder(latent_dim=LATENT_DIM)
    aux_modules: list[nn.Module] = []

    if method == "passive_ray_jepa":
        fwd = PassiveLinearForwardHead(LATENT_DIM)
        aux_modules.append(fwd)
    elif method == "passive_sigreg":
        t_grid, w_grid = make_sigreg_grid()
    elif method == "ego_fwd_jepa":
        fwd = ResidualForwardHead(LATENT_DIM, a_dim)
        aux_modules.append(fwd)
    elif method == "ego_idm":
        idm = MLPInverseHead(LATENT_DIM, a_dim)
        aux_modules.append(idm)
    elif method == "ego_idm_fwd":
        idm = MLPInverseHead(LATENT_DIM, a_dim)
        fwd = ResidualForwardHead(LATENT_DIM, a_dim)
        aux_modules.extend([idm, fwd])
    elif method == "ego_pred_ae":
        dec = PixelNextDecoder(LATENT_DIM, a_dim)
        aux_modules.append(dec)
    else:
        raise ValueError(f"Unknown method: {method}")

    params = list(enc.parameters())
    for m in aux_modules:
        params.extend(m.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    # Pre-flatten transition index arrays
    n_trans = E_tr * (T - 1)
    ep_idx_all = np.repeat(np.arange(E_tr), T - 1)
    t_idx_all = np.tile(np.arange(T - 1), E_tr)

    gen = torch.Generator().manual_seed(seed + 1000)
    final_loss = 0.0

    enc.train()
    for step in range(steps):
        sel = torch.randint(0, n_trans, (batch_size,), generator=gen).numpy()
        ei = ep_idx_all[sel]
        ti = t_idx_all[sel]
        x0 = imgs_f[ei, ti]
        x1 = imgs_f[ei, ti + 1]
        ab = act_n[ei, ti]

        if method == "ego_pred_ae":
            z0 = enc(x0)
            x1_hat = dec(z0, ab)
            loss = F.mse_loss(x1_hat, x1) + 0.01 * kl_whiten_loss(z0)
        else:
            z_both = enc(torch.cat([x0, x1], dim=0))
            z0, z1 = z_both[:batch_size], z_both[batch_size:]

            if method == "passive_ray_jepa":
                loss = F.mse_loss(fwd(z0), z1) + 0.5 * kl_whiten_loss(z0)
            elif method == "passive_sigreg":
                dirs = sample_unit_dirs(LATENT_DIM, 24)
                loss = F.mse_loss(z1, z0) + 1.0 * sigreg_loss(z0, dirs, t_grid, w_grid)
            elif method == "ego_fwd_jepa":
                loss = F.mse_loss(fwd(z0, ab), z1) + 0.5 * kl_whiten_loss(z0)
            elif method == "ego_idm":
                loss = F.mse_loss(idm(z0, z1), ab) + 0.25 * kl_whiten_loss(z0)
            elif method == "ego_idm_fwd":
                loss_idm = F.mse_loss(idm(z0, z1), ab)
                loss_fwd = F.mse_loss(fwd(z0, ab), z1)
                loss = 1.0 * loss_idm + 0.5 * loss_fwd + 0.25 * kl_whiten_loss(z0)
            else:
                raise ValueError(method)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        final_loss = float(loss.item())

    train_sec = round(time.time() - t0, 2)
    val_metrics = evaluate_frozen_encoder(enc, tr, va, pure_rotation=pure_rotation, eval_seed=700 + seed)

    state_dict_np = {k: v.detach().cpu().numpy() for k, v in enc.state_dict().items()}
    return {
        "regime": regime,
        "method": method,
        "seed": seed,
        "train_sec": train_sec,
        "final_loss": round(final_loss, 5),
        "val_metrics": val_metrics,
        "state_dict_np": state_dict_np,
    }


def summarize_group(rows: list[dict]) -> dict[str, dict[str, float]]:
    keys = list(rows[0]["val_metrics"].keys())
    out = {}
    for k in keys:
        vals = [r["val_metrics"][k] for r in rows]
        out[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }
    out["train_sec_mean"] = round(float(np.mean([r["train_sec"] for r in rows])), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-tag", type=str, default="pilot3s")
    ap.add_argument("--skip-pr", action="store_true")
    args = ap.parse_args()

    out_dir = ROOT / "results/pixel360_pilot"
    data_path = str(out_dir / "shared_data/pixel360_train_val.npz")

    jobs = []
    for m in TP_METHODS:
        for s in args.seeds:
            jobs.append(
                {
                    "regime": "translation_parallax",
                    "method": m,
                    "seed": s,
                    "steps": args.steps,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "data_path": data_path,
                }
            )
    if not args.skip_pr:
        for m in PR_METHODS:
            for s in args.seeds:
                jobs.append(
                    {
                        "regime": "pure_rotation",
                        "method": m,
                        "seed": s,
                        "steps": args.steps,
                        "batch_size": args.batch_size,
                        "lr": args.lr,
                        "data_path": data_path,
                    }
                )

    t0 = time.time()
    print(f"Launching {len(jobs)} pixel-360 encoders on {args.workers} workers (steps={args.steps}, B={args.batch_size})...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(train_single_job, j) for j in jobs]
        for f in as_completed(futs):
            res = f.result()
            results.append(res)
            vm = res["val_metrics"]
            print(
                f"  done [{res['regime'][:5]}|{res['method']:17s}|s={res['seed']}] "
                f"{res['train_sec']:5.1f}s | pos3d={vm['r2_pos3d_mlp']:+.3f} "
                f"depth={vm['r2_depth_mlp']:+.3f} sky={vm['r2_skybox_rot_lin']:+.3f} "
                f"cloud={vm['r2_cloud_lin']:+.3f} cond={vm['cov_cond']:.1f}",
                flush=True,
            )

    total_wall = round(time.time() - t0, 2)

    # Save checkpoints and JSON summary
    ckpts = {"translation_parallax": {}, "pure_rotation": {}}
    per_seed = {"translation_parallax": {}, "pure_rotation": {}}
    summary = {"translation_parallax": {}, "pure_rotation": {}}

    for regime in ["translation_parallax", "pure_rotation"]:
        methods = TP_METHODS if regime == "translation_parallax" else PR_METHODS
        for m in methods:
            rows = sorted([r for r in results if r["regime"] == regime and r["method"] == m], key=lambda x: x["seed"])
            if not rows:
                continue
            ckpts[regime][m] = {
                f"seed_{r['seed']}": {k: torch.from_numpy(v) for k, v in r["state_dict_np"].items()}
                for r in rows
            }
            per_seed[regime][m] = [
                {"seed": r["seed"], "train_sec": r["train_sec"], "final_loss": r["final_loss"], **r["val_metrics"]}
                for r in rows
            ]
            summary[regime][m] = summarize_group(rows)

    ckpt_path = out_dir / f"checkpoints_{args.out_tag}.pt"
    torch.save(
        {
            "config": vars(args),
            "latent_dim": LATENT_DIM,
            "resolution": [3, H, W],
            "checkpoints": ckpts,
        },
        ckpt_path,
    )
    sum_obj = {
        "config": vars(args),
        "total_wall_sec": total_wall,
        "encoder_params": sum(p.numel() for p in Pixel360Encoder(LATENT_DIM).parameters()),
        "summary": summary,
        "per_seed": per_seed,
    }
    sum_path = out_dir / f"val_summary_{args.out_tag}.json"
    sum_path.write_text(json.dumps(sum_obj, indent=2) + "\n")
    print(f"\nFinished {len(results)} encoders in {total_wall:.1f}s -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
