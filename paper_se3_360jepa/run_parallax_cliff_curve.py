#!/usr/bin/env python3
"""Generate exact k in {1, 2, 3, 4, 6} Sub-Pixel Parallax Cliff data on Pixel-360 (untouched test split).

Evaluates held-out test pos3d_lin R^2, depth_mlp R^2, and skybox R^2 vs mean angular parallax (in pixels)
for Figure 2 of the SE(3) 360-JEPA paper.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_pixel360_data import H, W, Pixel360Encoder, r2_score_np
from scripts.run_pixel360_pilot import encode_episodes, fit_mlp_callable
from tools.nod_accel.reusable_eval_lib import linear_r2

TRAIN_VAL = ROOT / "results/pixel360_pilot/shared_data/pixel360_train_val.npz"
TEST_NPZ = ROOT / "results/pixel360_pilot/shared_data/pixel360_test.npz"


def run_k_job(args: tuple[int, int]) -> dict:
    k, seed = args
    torch.set_num_threads(2)
    t0 = time.time()
    tv = np.load(TRAIN_VAL)
    te = np.load(TEST_NPZ)

    imgs_tr = torch.from_numpy(tv["tp_tr_imgs"]).float() / 255.0
    R_tr, p_tr = tv["tp_tr_R"], tv["tp_tr_p"]
    R_te, p_te = te["tp_te_R"], te["tp_te_p"]

    dRT_tr = np.einsum("etij,etkj->etik", R_tr[:, :-k], R_tr[:, k:]).astype(np.float32)
    dtk_tr = (p_tr[:, :-k] - np.einsum("etij,etj->eti", dRT_tr, p_tr[:, k:])).astype(np.float32)
    par_rad = np.linalg.norm(dtk_tr, axis=-1) / (np.linalg.norm(p_tr[:, :-k], axis=-1) + 1e-8)
    mean_parallax_px = float(np.mean(par_rad) / (2.0 * np.pi / float(W)))

    E_tr, T = imgs_tr.shape[:2]
    Tk = T - k
    dRT_t = torch.from_numpy(dRT_tr)
    dtk_t = torch.from_numpy(dtk_tr)

    torch.manual_seed(seed)
    enc = Pixel360Encoder(latent_dim=3)
    opt = torch.optim.Adam(enc.parameters(), lr=3e-3)
    steps = 700
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    gen = torch.Generator().manual_seed(seed + 100 * k)

    enc.train()
    for step in range(steps):
        ei = torch.randint(0, E_tr, (128,), generator=gen)
        ti = torch.randint(0, Tk, (128,), generator=gen)
        z = enc(torch.cat([imgs_tr[ei, ti], imgs_tr[ei, ti + k]], dim=0))
        z0, z1 = z[:128], z[128:]
        res = z0 - torch.einsum("bij,bj->bi", dRT_t[ei, ti], z1) - dtk_t[ei, ti]
        lam = 0.001 if step >= (steps // 2) else 0.0
        loss = (res * res).mean() + lam * z0.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0)
        opt.step()
        sched.step()

    Z_tr = encode_episodes(enc, tv["tp_tr_imgs"]).reshape(-1, 3)
    Z_te = encode_episodes(enc, te["tp_te_imgs"]).reshape(-1, 3)
    p_tr_f, p_te_f = p_tr.reshape(-1, 3), p_te.reshape(-1, 3)
    r_tr_f = np.linalg.norm(p_tr_f, axis=-1, keepdims=True)
    r_te_f = np.linalg.norm(p_te_f, axis=-1, keepdims=True)

    pos_lin = float(np.mean(linear_r2(Z_tr, p_tr_f, Z_te, p_te_f)))
    d_mlp_fn = fit_mlp_callable(Z_tr, r_tr_f, hidden=96, steps=450, lr=4e-3, seed=77)
    r_pred = d_mlp_fn(Z_te)
    depth_mlp = float(r2_score_np(r_te_f, r_pred))
    depth_rmse = float(np.sqrt(np.mean((r_te_f - r_pred) ** 2)))
    sky = float(np.mean(linear_r2(Z_tr, R_tr.reshape(-1, 9), Z_te, R_te.reshape(-1, 9))))

    return {
        "k": k,
        "seed": seed,
        "mean_parallax_px": round(mean_parallax_px, 3),
        "train_sec": round(time.time() - t0, 1),
        "test_pos3d_lin": round(pos_lin, 4),
        "test_depth_mlp": round(depth_mlp, 4),
        "test_depth_rmse": round(depth_rmse, 4),
        "test_skybox_lin": round(sky, 4),
    }


def main():
    out_dir = ROOT / "paper_se3_360jepa/data"
    out_dir.mkdir(parents=True, exist_ok=True)
    ks = [1, 2, 3, 4, 6]
    t0 = time.time()
    print(f"Running k in {ks} parallax cliff sweep on 5 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        rows = list(ex.map(run_k_job, [(k, 2) for k in ks]))
    for r in rows:
        print(
            f"  k={r['k']} (par={r['mean_parallax_px']:.2f} px, {r['train_sec']:.1f}s): "
            f"pos_lin={r['test_pos3d_lin']:+.4f} depth_mlp={r['test_depth_mlp']:+.4f} sky={r['test_skybox_lin']:+.3f}",
            flush=True,
        )
    out = {"wall_sec": round(time.time() - t0, 1), "rows": rows}
    (out_dir / "parallax_cliff_curve.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {out_dir / 'parallax_cliff_curve.json'}")


if __name__ == "__main__":
    main()
