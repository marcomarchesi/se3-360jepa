#!/usr/bin/env python3
"""Tier 2 Pixel-Level 360-degree Equirectangular Benchmark:
Comparing Passive JEPA, SIGReg, Ego-Forward JEPA, SO(3)-Equivariant 360-JEPA (arXiv:2612.22573v2),
Unstructured MLP IDM, Pixel Autoencoder, and Exact SE(3)-Equivariant Parallax JEPA.

All methods share:
  - Identical 58,301-param circular-padding equirectangular ConvNet encoder (latent_dim=3)
  - Identical k=4 multi-step transition pairs (2.28 px mean parallax)
  - Identical optimization budget (steps, batch_size, Adam + cosine schedule)
  - Strict Train/Val separation (Test split pixel360_test.npz untouched by this script).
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
from scripts.run_pixel360_pilot import (
    PassiveLinearForwardHead,
    PixelNextDecoder,
    ResidualForwardHead,
    encode_episodes,
    fit_mlp_callable,
)
from tools.nod_accel.reusable_eval_lib import (
    kl_whiten_loss,
    linear_r2,
    make_sigreg_grid,
    sample_unit_dirs,
    sigreg_loss,
)

LATENT_DIM = 3
K_STEP = 4

TP_METHODS = [
    "passive_ray_jepa",
    "passive_sigreg",
    "ego_fwd_jepa",
    "so3_equiv_jepa",
    "ego_idm_mlp",
    "se3_parallax_jepa",
    "ego_pred_ae",
]
PR_METHODS = [
    "so3_equiv_jepa",
]


def load_regime_split(data: np.lib.npyio.NpzFile, pfx: str, k: int = K_STEP) -> dict[str, np.ndarray]:
    imgs = data[f"{pfx}_imgs"]
    R = data[f"{pfx}_R"]
    p = data[f"{pfx}_p"]
    c1 = data[f"{pfx}_c1"]
    c2 = data[f"{pfx}_c2"]
    dw = data[f"{pfx}_dw"]
    dt = data[f"{pfx}_dt"]
    # Exact k-step relative SE(3) transform:
    # R_{t+k} = dR_k @ R_t => dR_k^T = R_t @ R_{t+k}^T
    # p_{t+k} = dR_k @ (p_t - dt_k) => dt_k = p_t - dR_k^T @ p_{t+k}
    dRT_k = np.einsum("etij,etkj->etik", R[:, :-k], R[:, k:]).astype(np.float32)
    dt_k = (p[:, :-k] - np.einsum("etij,etj->eti", dRT_k, p[:, k:])).astype(np.float32)
    return {
        "imgs": imgs,
        "R": R,
        "p": p,
        "c1": c1,
        "c2": c2,
        "dw": dw,
        "dt": dt,
        "dRT_k": dRT_k,
        "dt_k": dt_k,
    }


def evaluate_encoder_split(
    enc: nn.Module,
    tr: dict[str, np.ndarray],
    ev: dict[str, np.ndarray],
    pure_rotation: bool,
    eval_seed: int = 777,
) -> dict[str, float]:
    """Fit probes & 5-step rollout dynamics strictly on Train latents, evaluate on Val/Test."""
    Z_tr_ep = encode_episodes(enc, tr["imgs"])
    Z_ev_ep = encode_episodes(enc, ev["imgs"])
    D = Z_tr_ep.shape[-1]
    Z_tr = Z_tr_ep.reshape(-1, D)
    Z_ev = Z_ev_ep.reshape(-1, D)

    zc = Z_ev - Z_ev.mean(axis=0, keepdims=True)
    cov = (zc.T @ zc) / max(1, len(zc) - 1)
    eigvals = np.linalg.eigvalsh(cov)
    cov_cond = float(eigvals[-1] / max(eigvals[0], 1e-8))

    p_tr, p_ev = tr["p"].reshape(-1, 3), ev["p"].reshape(-1, 3)
    r_tr = np.linalg.norm(p_tr, axis=-1, keepdims=True)
    r_ev = np.linalg.norm(p_ev, axis=-1, keepdims=True)
    ray_tr = p_tr / (r_tr + 1e-8)
    ray_ev = p_ev / (r_ev + 1e-8)
    rot_tr, rot_ev = tr["R"].reshape(-1, 9), ev["R"].reshape(-1, 9)
    cl_tr = np.concatenate([tr["c1"].reshape(-1, 3), tr["c2"].reshape(-1, 3)], axis=-1)
    cl_ev = np.concatenate([ev["c1"].reshape(-1, 3), ev["c2"].reshape(-1, 3)], axis=-1)

    r2_pos3d_lin = float(np.mean(linear_r2(Z_tr, p_tr, Z_ev, p_ev)))
    r2_ray_lin = float(np.mean(linear_r2(Z_tr, ray_tr, Z_ev, ray_ev)))
    r2_skybox_rot_lin = float(np.mean(linear_r2(Z_tr, rot_tr, Z_ev, rot_ev)))
    r2_cloud_lin = float(np.mean(linear_r2(Z_tr, cl_tr, Z_ev, cl_ev)))

    pos_mlp = fit_mlp_callable(Z_tr, p_tr, hidden=96, steps=450, lr=4e-3, seed=eval_seed)
    depth_mlp = fit_mlp_callable(Z_tr, r_tr, hidden=96, steps=450, lr=4e-3, seed=eval_seed + 1)
    p_pred = pos_mlp(Z_ev)
    r_pred = depth_mlp(Z_ev)
    r2_pos3d_mlp = float(r2_score_np(p_ev, p_pred))
    r2_depth_mlp = float(r2_score_np(r_ev, r_pred))
    rmse_depth_mlp = float(np.sqrt(np.mean((r_ev - r_pred) ** 2)))
    r2_depth_direct_norm = float(r2_score_np(r_ev[:, 0], np.linalg.norm(Z_ev, axis=-1)))

    # Best-fit scalar-rescaled norm depth (checks scale-free metric norm fidelity)
    zn = np.linalg.norm(Z_tr, axis=-1)
    alpha_scale = float(np.dot(zn, r_tr[:, 0]) / (np.dot(zn, zn) + 1e-8))
    r2_depth_scaled_norm = float(r2_score_np(r_ev[:, 0], alpha_scale * np.linalg.norm(Z_ev, axis=-1)))

    out = {
        "r2_pos3d_lin": round(r2_pos3d_lin, 4),
        "r2_pos3d_mlp": round(r2_pos3d_mlp, 4),
        "r2_depth_mlp": round(r2_depth_mlp, 4),
        "rmse_depth_mlp": round(rmse_depth_mlp, 4),
        "r2_depth_direct_norm": round(r2_depth_direct_norm, 4),
        "r2_depth_scaled_norm": round(r2_depth_scaled_norm, 4),
        "r2_ray_lin": round(r2_ray_lin, 4),
        "r2_skybox_rot_lin": round(r2_skybox_rot_lin, 4),
        "r2_cloud_lin": round(r2_cloud_lin, 4),
        "cov_cond": round(cov_cond, 2),
    }

    if not pure_rotation:
        # 5-step open-loop action-conditioned latent rollout (learned residual MLP fitted on Train latents)
        Z0_tr = Z_tr_ep[:, :-1].reshape(-1, D)
        Z1_tr = Z_tr_ep[:, 1:].reshape(-1, D)
        act_tr = np.concatenate([tr["dw"], tr["dt"]], axis=-1).reshape(-1, 6)
        act_ev = np.concatenate([ev["dw"], ev["dt"]], axis=-1)
        a_mu = act_tr.mean(axis=0, keepdims=True)
        a_sd = act_tr.std(axis=0, keepdims=True) + 1e-6
        dyn_mlp = fit_mlp_callable(
            np.concatenate([Z0_tr, (act_tr - a_mu) / a_sd], axis=-1),
            Z1_tr - Z0_tr,
            hidden=96,
            steps=450,
            lr=4e-3,
            seed=eval_seed + 2,
        )
        T = Z_ev_ep.shape[1]
        z_roll = Z_ev_ep[:, : T - 5].reshape(-1, D).copy()
        for step_k in range(5):
            a_k = act_ev[:, step_k : T - 5 + step_k].reshape(-1, 6)
            z_roll = z_roll + dyn_mlp(np.concatenate([z_roll, (a_k - a_mu) / a_sd], axis=-1))
        p_t5 = ev["p"][:, 5:].reshape(-1, 3)
        r_t5 = np.linalg.norm(p_t5, axis=-1, keepdims=True)
        out["plan5_pos3d_mlp_r2"] = round(float(r2_score_np(p_t5, pos_mlp(z_roll))), 4)
        out["plan5_depth_mlp_r2"] = round(float(r2_score_np(r_t5, depth_mlp(z_roll))), 4)

        # Also evaluate zero-shot analytical SE(3) 5-step rollout (z_{t+1} = dR_1 (z_t - dt_1))
        # Using exact 1-step dR_1 = R_{t+1} R_t^T
        dR1_ev = np.einsum("etij,etkj->etik", ev["R"][:, 1:], ev["R"][:, :-1])
        z_se3 = Z_ev_ep[:, : T - 5].reshape(-1, D).copy()
        for step_k in range(5):
            dRk = dR1_ev[:, step_k : T - 5 + step_k].reshape(-1, 3, 3)
            dtk = ev["dt"][:, step_k : T - 5 + step_k].reshape(-1, 3)
            z_se3 = np.einsum("bij,bj->bi", dRk, z_se3 - dtk)
        out["plan5_se3_zero_shot_pos_r2"] = round(float(r2_score_np(p_t5, z_se3)), 4)
        out["plan5_se3_zero_shot_depth_r2"] = round(
            float(r2_score_np(r_t5[:, 0], alpha_scale * np.linalg.norm(z_se3, axis=-1))), 4
        )

    return out


def train_single_job(job: dict) -> dict:
    torch.set_num_threads(job["threads"])
    regime = job["regime"]
    method = job["method"]
    seed = job["seed"]
    steps = job["steps"]
    batch_size = job["batch_size"]
    lr = job["lr"]
    se3_lam = job["se3_lam"]
    data_path = job["data_path"]
    pure_rotation = regime == "pure_rotation"
    pfx = "pr" if pure_rotation else "tp"

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(data_path)
    tr = load_regime_split(data, f"{pfx}_tr", K_STEP)
    va = load_regime_split(data, f"{pfx}_va", K_STEP)

    E_tr, T = tr["imgs"].shape[:2]
    Tk = T - K_STEP
    imgs_f = torch.from_numpy(tr["imgs"]).float() / 255.0
    dRT_all = torch.from_numpy(tr["dRT_k"])
    dtk_all = torch.from_numpy(tr["dt_k"])

    # Standardized action conditioning for generic action-conditioned baselines
    dRT_flat = tr["dRT_k"].reshape(E_tr, Tk, 9)
    if pure_rotation:
        act_raw = dRT_flat
    else:
        act_raw = np.concatenate([dRT_flat, tr["dt_k"]], axis=-1)
    a_dim = act_raw.shape[-1]
    a_mu = act_raw.reshape(-1, a_dim).mean(axis=0)
    a_sd = act_raw.reshape(-1, a_dim).std(axis=0) + 1e-6
    act_n = torch.from_numpy(((act_raw - a_mu) / a_sd).astype(np.float32))

    dt_mu = tr["dt_k"].reshape(-1, 3).mean(axis=0)
    dt_sd = tr["dt_k"].reshape(-1, 3).std(axis=0) + 1e-6
    dt_n = torch.from_numpy(((tr["dt_k"] - dt_mu) / dt_sd).astype(np.float32))

    enc = Pixel360Encoder(latent_dim=LATENT_DIM)
    aux: list[nn.Module] = []

    if method == "passive_ray_jepa":
        fwd = PassiveLinearForwardHead(LATENT_DIM)
        aux.append(fwd)
    elif method == "passive_sigreg":
        t_grid, w_grid = make_sigreg_grid()
    elif method == "ego_fwd_jepa":
        fwd = ResidualForwardHead(LATENT_DIM, a_dim)
        aux.append(fwd)
    elif method == "so3_equiv_jepa":
        pass
    elif method == "ego_idm_mlp":
        idm = nn.Sequential(
            nn.Linear(2 * LATENT_DIM + 9, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )
        aux.append(idm)
    elif method == "se3_parallax_jepa":
        pass
    elif method == "ego_pred_ae":
        dec = PixelNextDecoder(LATENT_DIM, a_dim)
        aux.append(dec)
    else:
        raise ValueError(method)

    params = list(enc.parameters())
    for m in aux:
        params.extend(m.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    gen = torch.Generator().manual_seed(seed + 2026)
    final_loss = 0.0
    enc.train()

    for step in range(steps):
        ei = torch.randint(0, E_tr, (batch_size,), generator=gen)
        ti = torch.randint(0, Tk, (batch_size,), generator=gen)
        x0 = imgs_f[ei, ti]
        x1 = imgs_f[ei, ti + K_STEP]

        if method == "ego_pred_ae":
            z0 = enc(x0)
            loss = F.mse_loss(dec(z0, act_n[ei, ti]), x1) + 0.01 * kl_whiten_loss(z0)
        else:
            z_both = enc(torch.cat([x0, x1], dim=0))
            z0, z1 = z_both[:batch_size], z_both[batch_size:]

            if method == "passive_ray_jepa":
                loss = F.mse_loss(fwd(z0), z1) + 0.5 * kl_whiten_loss(z0)
            elif method == "passive_sigreg":
                dirs = sample_unit_dirs(LATENT_DIM, 24)
                loss = F.mse_loss(z1, z0) + 1.0 * sigreg_loss(z0, dirs, t_grid, w_grid)
            elif method == "ego_fwd_jepa":
                loss = F.mse_loss(fwd(z0, act_n[ei, ti]), z1) + 0.5 * kl_whiten_loss(z0)
            elif method == "so3_equiv_jepa":
                res = z0 - torch.einsum("bij,bj->bi", dRT_all[ei, ti], z1)
                loss = (res * res).mean() + 0.5 * kl_whiten_loss(z0)
            elif method == "ego_idm_mlp":
                dRT_f = dRT_all[ei, ti].reshape(batch_size, 9)
                loss = F.mse_loss(idm(torch.cat([z0, z1, dRT_f], dim=-1)), dt_n[ei, ti]) + 0.25 * kl_whiten_loss(z0)
            elif method == "se3_parallax_jepa":
                res = z0 - torch.einsum("bij,bj->bi", dRT_all[ei, ti], z1) - dtk_all[ei, ti]
                # Delay tiny minimum-norm gauge-fixing term until second half so z=0 saddle never traps early escape
                lam_cur = se3_lam if step >= (steps // 2) else 0.0
                loss = (res * res).mean() + lam_cur * z0.pow(2).mean()
            else:
                raise ValueError(method)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        final_loss = float(loss.item())

    train_sec = round(time.time() - t0, 2)
    val_metrics = evaluate_encoder_split(enc, tr, va, pure_rotation=pure_rotation, eval_seed=700 + seed)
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


def summarize_group(rows: list[dict]) -> dict:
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
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--se3-lam", type=float, default=0.002)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--only-methods", type=str, nargs="*", default=None)
    ap.add_argument("--skip-pr", action="store_true")
    ap.add_argument("--out-tag", type=str, default="se3_3s")
    args = ap.parse_args()

    out_dir = ROOT / "results/pixel360_pilot"
    data_path = str(out_dir / "shared_data/pixel360_train_val.npz")

    tp_list = args.only_methods if args.only_methods else TP_METHODS
    pr_list = [] if args.skip_pr else ([m for m in PR_METHODS if m in args.only_methods] if args.only_methods else PR_METHODS)

    jobs = []
    for m in tp_list:
        for s in args.seeds:
            jobs.append(
                {
                    "regime": "translation_parallax",
                    "method": m,
                    "seed": s,
                    "steps": args.steps,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "se3_lam": args.se3_lam,
                    "threads": args.threads,
                    "data_path": data_path,
                }
            )
    for m in pr_list:
        for s in args.seeds:
            jobs.append(
                {
                    "regime": "pure_rotation",
                    "method": m,
                    "seed": s,
                    "steps": args.steps,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "se3_lam": args.se3_lam,
                    "threads": args.threads,
                    "data_path": data_path,
                }
            )

    t0 = time.time()
    print(f"Launching {len(jobs)} jobs on {args.workers} workers (steps={args.steps}, B={args.batch_size}, k={K_STEP}, d={LATENT_DIM})...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(train_single_job, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            vm = r["val_metrics"]
            p5 = f" plan5_r={vm['plan5_depth_mlp_r2']:+.3f}" if "plan5_depth_mlp_r2" in vm else ""
            print(
                f"  done [{r['regime'][:5]}|{r['method']:17s}|s={r['seed']}] {r['train_sec']:5.1f}s | "
                f"pos_lin={vm['r2_pos3d_lin']:+.3f} depth_mlp={vm['r2_depth_mlp']:+.3f} "
                f"snorm={vm['r2_depth_scaled_norm']:+.3f} sky={vm['r2_skybox_rot_lin']:+.3f} "
                f"cloud={vm['r2_cloud_lin']:+.3f}{p5}",
                flush=True,
            )

    total_wall = round(time.time() - t0, 2)
    ckpts = {"translation_parallax": {}, "pure_rotation": {}}
    per_seed = {"translation_parallax": {}, "pure_rotation": {}}
    summary = {"translation_parallax": {}, "pure_rotation": {}}

    for regime in ["translation_parallax", "pure_rotation"]:
        mlist = tp_list if regime == "translation_parallax" else pr_list
        for m in mlist:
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
            "k_step": K_STEP,
            "resolution": [3, H, W],
            "checkpoints": ckpts,
        },
        ckpt_path,
    )
    sum_path = out_dir / f"val_summary_{args.out_tag}.json"
    sum_path.write_text(
        json.dumps(
            {
                "config": vars(args),
                "total_wall_sec": total_wall,
                "encoder_params": sum(p.numel() for p in Pixel360Encoder(LATENT_DIM).parameters()),
                "summary": summary,
                "per_seed": per_seed,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nFinished {len(results)} encoders in {total_wall:.1f}s -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
