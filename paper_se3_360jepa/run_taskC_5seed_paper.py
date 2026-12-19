#!/usr/bin/env python3
"""Unified 5-Seed Equal-Budget Single-Pass Benchmark for Paper Experiment 3 (Occluded 360-deg Pixels).

Addresses every peer-review hygiene requirement simultaneously:
  - 5 seeds [0, 1, 2, 3, 4] across ALL methods
  - Strictly equal epoch budget (160 epochs) and matched 58,299-param Pixel360Encoder(3) across ALL methods
  - Single-pass convergence (ZERO restarts, ZERO post-hoc patches)
  - Strictly self-supervised training on Train (`taskC_train_val.npz`); final metrics evaluated strictly
    on the untouched private withheld Test split (`taskC_test.npz`, 45 unseen episodes x 32 steps).

Methods (5 x 5 = 25 frozen encoders):
  1. tp / se3_cauchy_world_sym  : All-pairs world-frame SE(3) triangulation + Cauchy M-estimator +
                                  exact 192-fold O(2)_48 x Z_2 symmetry + unbiased world-origin gauge anchor
  2. tp / se3_mse_world_nosym   : Ablation removing Cauchy loss & dihedral symmetry (isolates both gains)
  3. tp / so3_equiv_jepa        : arXiv:2612.22573v2 SO(3)-equivariant baseline (equal 160 epochs)
  4. tp / ego_fwd_jepa          : Action-conditioned forward JEPA baseline (equal 160 epochs)
  5. pr / se3_cauchy_world_sym  : Pure-rotation (SO(3), dt=0) identifiability control (equal 160 epochs)
"""

from __future__ import annotations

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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_taskC_common_harness import PRIVATE_TEST_PATH, TRAIN_VAL_PATH, eval_taskC_encoder
from scripts.prepare_pixel360_data import H, W, Pixel360Encoder
from scripts.run_pixel360_se3_benchmark import K_STEP, load_regime_split

EXPECTED_PARAMS = 58299
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 160


def compute_world_cam_pos(R: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Self-supervised ego-motion integration x_{t+1} = x_t + R_t^T dt_t (uses ONLY R and dt)."""
    N, T = R.shape[:2]
    x = np.zeros((N, T, 3), dtype=np.float32)
    for t in range(T - 1):
        x[:, t + 1] = x[:, t] + np.einsum("nij,nj->ni", R[:, t].transpose(0, 2, 1), dt[:, t])
    return x


def augment_o2_z2_exact(imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pixel-exact 192-fold O(2)_48 x Z_2 equirectangular sphere symmetry (zero interpolation blur)."""
    B = imgs.shape[0]
    shifts = torch.randint(0, W, (B,))
    base = torch.arange(W).unsqueeze(0)
    w_idx = ((base - shifts.unsqueeze(1)) % W)[:, None, None, :].expand(B, 3, H, W)
    out = torch.gather(imgs, dim=-1, index=w_idx)

    ang = shifts.float() * (2.0 * math.pi / W)
    c, s = torch.cos(ang), torch.sin(ang)
    M = torch.zeros(B, 3, 3)
    M[:, 0, 0] = c
    M[:, 0, 1] = -s
    M[:, 1, 0] = s
    M[:, 1, 1] = c
    M[:, 2, 2] = 1.0

    hf = torch.rand(B) < 0.5
    vf = torch.rand(B) < 0.5
    if hf.any():
        out[hf] = torch.flip(out[hf], dims=[-1])
        M[hf, 1, :] *= -1.0
    if vf.any():
        out[vf] = torch.flip(out[vf], dims=[-2])
        M[vf, 2, :] *= -1.0
    return out, M


def vicreg_loss(z: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(len(z) - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return var_l + 0.5 * (off ** 2).mean()


def train_and_eval_job(job: dict) -> dict:
    torch.set_num_threads(1)
    t0 = time.time()
    regime = job["regime"]
    pfx = "pr" if regime == "pure_rotation" else "tp"
    method = job["method"]
    seed = job["seed"]
    pure_rot = regime == "pure_rotation"

    tv_npz = np.load(TRAIN_VAL_PATH)
    te_npz = np.load(PRIVATE_TEST_PATH)

    torch.manual_seed(seed)
    np.random.seed(seed)

    enc = Pixel360Encoder(latent_dim=3)
    assert sum(p.numel() for p in enc.parameters()) == EXPECTED_PARAMS

    imgs = torch.from_numpy(tv_npz[f"{pfx}_tr_imgs"].astype(np.float32) / 255.0)
    R = torch.from_numpy(tv_npz[f"{pfx}_tr_R"])
    dw = torch.from_numpy(tv_npz[f"{pfx}_tr_dw"])
    dt_np = tv_npz[f"{pfx}_tr_dt"]
    dt_t = torch.from_numpy(dt_np)
    x_w = torch.from_numpy(compute_world_cam_pos(tv_npz[f"{pfx}_tr_R"], dt_np))
    N, T = imgs.shape[:2]

    lr = 2e-3
    warmup = 10
    K_sub = 20
    ep_batch = 6
    s_start, s_end = 1.2, 0.35
    lam_c = 0.002

    aux = []
    if method == "ego_fwd_jepa":
        fwd = nn.Sequential(nn.Linear(3 + 6, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 3))
        nn.init.zeros_(fwd[-1].weight)
        nn.init.zeros_(fwd[-1].bias)
        aux.append(fwd)

    params = list(enc.parameters()) + [p for m in aux for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    for ep in range(EPOCHS):
        if ep < warmup:
            cur_lr = lr * (0.1 + 0.9 * (ep + 1) / warmup)
        else:
            prog = (ep - warmup) / max(EPOCHS - warmup, 1)
            cur_lr = lr * (0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        frac = ep / max(EPOCHS - 1, 1)
        cur_s = s_start * (1.0 - frac) + s_end * frac

        enc.train()
        perm = torch.randperm(N)
        for i in range(0, N, ep_batch):
            idx = perm[i : i + ep_batch]
            B_ep = len(idx)

            if method in ("se3_cauchy_world_sym", "se3_mse_world_nosym"):
                t_idx = torch.randperm(T)[:K_sub]
                x_in = imgs[idx][:, t_idx].reshape(-1, 3, H, W)
                if method == "se3_cauchy_world_sym":
                    x_aug, M = augment_o2_z2_exact(x_in)
                    z_aug = enc(x_aug)
                    z = torch.bmm(M.transpose(1, 2), z_aug.unsqueeze(-1)).squeeze(-1).reshape(B_ep, K_sub, 3)
                else:
                    z = enc(x_in).reshape(B_ep, K_sub, 3)

                R_b = R[idx][:, t_idx]
                xw_b = x_w[idx][:, t_idx]
                u = torch.matmul(R_b.transpose(-1, -2), z.unsqueeze(-1)).squeeze(-1)
                w = u + xw_b
                diff = w.unsqueeze(2) - w.unsqueeze(1)
                dist_sq = (diff ** 2).sum(dim=-1)
                if method == "se3_cauchy_world_sym":
                    loss = (0.5 * (cur_s ** 2) * torch.log1p(dist_sq / (cur_s ** 2))).mean()
                else:
                    loss = dist_sq.mean()
                loss = loss + lam_c * (u.mean(dim=(0, 1)) ** 2).sum()

            elif method == "so3_equiv_jepa":
                t_idx = torch.randperm(T)[:K_sub]
                x_in = imgs[idx][:, t_idx].reshape(-1, 3, H, W)
                z = enc(x_in).reshape(B_ep, K_sub, 3)
                R_b = R[idx][:, t_idx]
                u = torch.matmul(R_b.transpose(-1, -2), z.unsqueeze(-1)).squeeze(-1)
                loss = ((u - u.mean(dim=1, keepdim=True)) ** 2).mean() + 0.5 * vicreg_loss(z.reshape(-1, 3))

            elif method == "ego_fwd_jepa":
                # Sample K_sub consecutive pairs per episode (matched frame count per batch)
                t0_i = torch.randint(0, T - 1, (K_sub // 2,))
                x0 = imgs[idx][:, t0_i].reshape(-1, 3, H, W)
                x1 = imgs[idx][:, t0_i + 1].reshape(-1, 3, H, W)
                a = torch.cat([dw[idx][:, t0_i], dt_t[idx][:, t0_i]], dim=-1).reshape(-1, 6)
                z_both = enc(torch.cat([x0, x1], dim=0))
                M_b = x0.shape[0]
                z0, z1 = z_both[:M_b], z_both[M_b:]
                z1_hat = z0 + fwd(torch.cat([z0, a], dim=-1))
                loss = F.mse_loss(z1_hat, z1) + 0.5 * vicreg_loss(z0)
            else:
                raise ValueError(method)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()

    train_sec = round(time.time() - t0, 1)

    # Evaluate frozen encoder on UNTOUCHED PRIVATE TEST SPLIT
    tr = load_regime_split(tv_npz, f"{pfx}_tr", K_STEP)
    te = load_regime_split(te_npz, f"{pfx}_te", K_STEP)
    qd_tr = tv_npz[f"{pfx}_tr_q_dyn"]
    qd_te = te_npz[f"{pfx}_te_q_dyn"]
    test_metrics = eval_taskC_encoder(enc, tr, te, qd_tr, qd_te, pure_rot, eval_seed=1100 + seed)

    # Also compute clean (non-occluded) test depth R^2 & world-origin gauge c0_norm
    enc.eval()
    with torch.no_grad():
        imgs_te_f = torch.from_numpy(te["imgs"].astype(np.float32) / 255.0)
        Nte, Tte = imgs_te_f.shape[:2]
        z_te = torch.cat([enc(imgs_te_f[i : i + 16].reshape(-1, 3, H, W)) for i in range(0, Nte, 16)]).numpy().reshape(Nte, Tte, 3)
    diff_w = np.einsum("ntij,ntj->nti", te["R"].transpose(0, 1, 3, 2), z_te - te["p"])
    test_metrics["c0_norm"] = round(float(np.linalg.norm(diff_w.mean(axis=(0, 1)))), 4)
    test_metrics["direct_rmse_p"] = round(float(np.sqrt(np.mean((z_te - te["p"]) ** 2))), 4)

    sd_np = {k: v.detach().cpu().numpy() for k, v in enc.state_dict().items()}
    return {
        "regime": regime,
        "method": method,
        "seed": seed,
        "train_sec": train_sec,
        "test_metrics": test_metrics,
        "state_dict_np": sd_np,
    }


def main():
    out_dir = ROOT / "paper_se3_360jepa/data"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    specs = [
        ("translation_parallax", "se3_cauchy_world_sym"),
        ("translation_parallax", "se3_mse_world_nosym"),
        ("translation_parallax", "so3_equiv_jepa"),
        ("translation_parallax", "ego_fwd_jepa"),
        ("pure_rotation", "se3_cauchy_world_sym"),
    ]
    for reg, meth in specs:
        for s in SEEDS:
            jobs.append({"regime": reg, "method": meth, "seed": s})

    t0 = time.time()
    print(f"Launching {len(jobs)} equal-budget ({EPOCHS} ep) 5-seed Task C encoders on 6 workers...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(train_and_eval_job, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            tm = r["test_metrics"]
            p5 = f" plan5_r={tm['plan5_depth_mlp_r2']:+.3f} zs_r={tm['plan5_se3_zero_shot_depth_r2']:+.3f}" if "plan5_depth_mlp_r2" in tm else ""
            print(
                f"  done [{r['regime'][:5]}|{r['method']:20s}|s={r['seed']}] {r['train_sec']:5.1f}s | "
                f"pos={tm['r2_pos3d_lin']:+.4f} depth={tm['r2_depth_mlp']:+.4f} "
                f"qdyn={tm['r2_dyn_distractor_lin']:+.3f} sky={tm['r2_skybox_rot_lin']:+.3f}{p5}",
                flush=True,
            )

    summary = {"translation_parallax": {}, "pure_rotation": {}}
    per_seed = {"translation_parallax": {}, "pure_rotation": {}}
    ckpts = {"translation_parallax": {}, "pure_rotation": {}}

    for reg, meth in specs:
        rows = sorted([r for r in results if r["regime"] == reg and r["method"] == meth], key=lambda x: x["seed"])
        ckpts[reg][meth] = {f"seed_{r['seed']}": {k: torch.from_numpy(v) for k, v in r["state_dict_np"].items()} for r in rows}
        per_seed[reg][meth] = [{"seed": r["seed"], "train_sec": r["train_sec"], **r["test_metrics"]} for r in rows]
        keys = list(rows[0]["test_metrics"].keys())
        summary[reg][meth] = {
            k: {
                "mean": round(float(np.mean([r["test_metrics"][k] for r in rows])), 4),
                "std": round(float(np.std([r["test_metrics"][k] for r in rows])), 4),
                "min": round(float(np.min([r["test_metrics"][k] for r in rows])), 4),
                "max": round(float(np.max([r["test_metrics"][k] for r in rows])), 4),
            }
            for k in keys
        }
        summary[reg][meth]["train_sec_mean"] = round(float(np.mean([r["train_sec"] for r in rows])), 1)

    torch.save({"epochs": EPOCHS, "seeds": SEEDS, "checkpoints": ckpts}, out_dir / "taskC_5seed_paper_ckpts.pt")
    out = {
        "epochs": EPOCHS,
        "seeds": SEEDS,
        "encoder_params": EXPECTED_PARAMS,
        "total_wall_sec": round(time.time() - t0, 1),
        "summary": summary,
        "per_seed": per_seed,
    }
    out_path = out_dir / "taskC_5seed_paper_test.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nFinished {len(results)} encoders in {out['total_wall_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
