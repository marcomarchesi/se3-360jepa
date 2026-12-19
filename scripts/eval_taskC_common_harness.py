#!/usr/bin/env python3
"""Common Independent Held-Out Evaluation Harness for Task C (Occluded 360-deg Pixel Parallax).

Evaluates any branch's frozen `checkpoints.pt` strictly against the private withheld test split
(`<scratch>/private_taskC_test/taskC_test.npz`, 45 unseen episodes x 32 steps).

Hard gate:
  - Must contain at least `best_method` (3 seeds) on `translation_parallax` and at least 1 baseline (3 seeds)
    on `translation_parallax` plus 1 `pure_rotation` control (3 seeds)
  - Every encoder must match exact `Pixel360Encoder(latent_dim=3)` (58,299 params) and have finite weights.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_pixel360_data import H, W, Pixel360Encoder, r2_score_np
from scripts.run_pixel360_pilot import encode_episodes, fit_mlp_callable
from scripts.run_pixel360_se3_benchmark import K_STEP, LATENT_DIM, load_regime_split
from tools.nod_accel.reusable_eval_lib import linear_r2

PRIVATE_TEST_PATH = Path(
    "/Users/marcomarchesi/.gemini/antigravity/brain/e32c74b9-d483-40ad-88bf-01198a904509/scratch/private_taskC_test/taskC_test.npz"
)
TRAIN_VAL_PATH = ROOT / "results/nod_v2_benchmark/taskC_occluded360/shared_data/taskC_train_val.npz"


def eval_taskC_encoder(enc, tr, te, q_dyn_tr, q_dyn_te, pure_rotation: bool, eval_seed: int) -> dict[str, float]:
    Z_tr_ep = encode_episodes(enc, tr["imgs"])
    Z_te_ep = encode_episodes(enc, te["imgs"])
    D = Z_tr_ep.shape[-1]
    Z_tr, Z_te = Z_tr_ep.reshape(-1, D), Z_te_ep.reshape(-1, D)

    zc = Z_te - Z_te.mean(axis=0, keepdims=True)
    cov = (zc.T @ zc) / max(1, len(zc) - 1)
    eigs = np.linalg.eigvalsh(cov)
    cov_cond = float(eigs[-1] / max(eigs[0], 1e-8))

    p_tr, p_te = tr["p"].reshape(-1, 3), te["p"].reshape(-1, 3)
    r_tr = np.linalg.norm(p_tr, axis=-1, keepdims=True)
    r_te = np.linalg.norm(p_te, axis=-1, keepdims=True)
    qd_tr, qd_te = q_dyn_tr.reshape(-1, 3), q_dyn_te.reshape(-1, 3)
    rot_tr, rot_te = tr["R"].reshape(-1, 9), te["R"].reshape(-1, 9)
    cl_tr = np.concatenate([tr["c1"].reshape(-1, 3), tr["c2"].reshape(-1, 3)], axis=-1)
    cl_te = np.concatenate([te["c1"].reshape(-1, 3), te["c2"].reshape(-1, 3)], axis=-1)

    r2_pos3d_lin = float(np.mean(linear_r2(Z_tr, p_tr, Z_te, p_te)))
    r2_dyn_dist_lin = float(np.mean(linear_r2(Z_tr, qd_tr, Z_te, qd_te)))
    r2_skybox_rot_lin = float(np.mean(linear_r2(Z_tr, rot_tr, Z_te, rot_te)))
    r2_cloud_lin = float(np.mean(linear_r2(Z_tr, cl_tr, Z_te, cl_te)))

    pos_mlp = fit_mlp_callable(Z_tr, p_tr, hidden=96, steps=450, lr=4e-3, seed=eval_seed)
    depth_mlp = fit_mlp_callable(Z_tr, r_tr, hidden=96, steps=450, lr=4e-3, seed=eval_seed + 1)
    p_pred = pos_mlp(Z_te)
    r_pred = depth_mlp(Z_te)
    r2_pos3d_mlp = float(r2_score_np(p_te, p_pred))
    r2_depth_mlp = float(r2_score_np(r_te, r_pred))
    rmse_depth_mlp = float(np.sqrt(np.mean((r_te - r_pred) ** 2)))

    zn = np.linalg.norm(Z_tr, axis=-1)
    alpha_scale = float(np.dot(zn, r_tr[:, 0]) / (np.dot(zn, zn) + 1e-8))
    r2_depth_scaled_norm = float(r2_score_np(r_te[:, 0], alpha_scale * np.linalg.norm(Z_te, axis=-1)))

    out = {
        "r2_pos3d_lin": round(r2_pos3d_lin, 4),
        "r2_pos3d_mlp": round(r2_pos3d_mlp, 4),
        "r2_depth_mlp": round(r2_depth_mlp, 4),
        "rmse_depth_mlp": round(rmse_depth_mlp, 4),
        "r2_depth_scaled_norm": round(r2_depth_scaled_norm, 4),
        "r2_dyn_distractor_lin": round(r2_dyn_dist_lin, 4),
        "r2_skybox_rot_lin": round(r2_skybox_rot_lin, 4),
        "r2_cloud_lin": round(r2_cloud_lin, 4),
        "cov_cond": round(cov_cond, 2),
    }

    if not pure_rotation:
        Z0_tr, Z1_tr = Z_tr_ep[:, :-1].reshape(-1, D), Z_tr_ep[:, 1:].reshape(-1, D)
        act_tr = np.concatenate([tr["dw"], tr["dt"]], axis=-1).reshape(-1, 6)
        act_te = np.concatenate([te["dw"], te["dt"]], axis=-1)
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
        T = Z_te_ep.shape[1]
        z_roll = Z_te_ep[:, : T - 5].reshape(-1, D).copy()
        for step_k in range(5):
            a_k = act_te[:, step_k : T - 5 + step_k].reshape(-1, 6)
            z_roll = z_roll + dyn_mlp(np.concatenate([z_roll, (a_k - a_mu) / a_sd], axis=-1))
        p_t5 = te["p"][:, 5:].reshape(-1, 3)
        r_t5 = np.linalg.norm(p_t5, axis=-1, keepdims=True)
        out["plan5_pos3d_mlp_r2"] = round(float(r2_score_np(p_t5, pos_mlp(z_roll))), 4)
        out["plan5_depth_mlp_r2"] = round(float(r2_score_np(r_t5, depth_mlp(z_roll))), 4)

        dR1_te = np.einsum("etij,etkj->etik", te["R"][:, 1:], te["R"][:, :-1])
        z_se3 = Z_te_ep[:, : T - 5].reshape(-1, D).copy()
        for step_k in range(5):
            dRk = dR1_te[:, step_k : T - 5 + step_k].reshape(-1, 3, 3)
            dtk = te["dt"][:, step_k : T - 5 + step_k].reshape(-1, 3)
            z_se3 = np.einsum("bij,bj->bi", dRk, z_se3 - dtk)
        out["plan5_se3_zero_shot_pos_r2"] = round(float(r2_score_np(p_t5, z_se3)), 4)
        out["plan5_se3_zero_shot_depth_r2"] = round(
            float(r2_score_np(r_t5[:, 0], alpha_scale * np.linalg.norm(z_se3, axis=-1))), 4
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    expected_params = sum(p.numel() for p in Pixel360Encoder(LATENT_DIM).parameters())

    tv_npz = np.load(TRAIN_VAL_PATH)
    te_npz = np.load(PRIVATE_TEST_PATH)

    tp_tr = load_regime_split(tv_npz, "tp_tr", K_STEP)
    tp_te = load_regime_split(te_npz, "tp_te", K_STEP)
    pr_tr = load_regime_split(tv_npz, "pr_tr", K_STEP)
    pr_te = load_regime_split(te_npz, "pr_te", K_STEP)

    gate_errors = []
    total_loaded = 0
    summary = {"translation_parallax": {}, "pure_rotation": {}}
    per_seed = {"translation_parallax": {}, "pure_rotation": {}}

    ck_root = ckpt.get("checkpoints", ckpt)
    for regime in ["translation_parallax", "pure_rotation"]:
        pure_rot = regime == "pure_rotation"
        tr = pr_tr if pure_rot else tp_tr
        te = pr_te if pure_rot else tp_te
        qd_tr = tv_npz["pr_tr_q_dyn"] if pure_rot else tv_npz["tp_tr_q_dyn"]
        qd_te = te_npz["pr_te_q_dyn"] if pure_rot else te_npz["tp_te_q_dyn"]
        for method, seeds_dict in ck_root.get(regime, {}).items():
            rows = []
            for skey, sd in sorted(seeds_dict.items()):
                seed_num = int(str(skey).split("_")[-1])
                enc = Pixel360Encoder(latent_dim=LATENT_DIM)
                try:
                    enc.load_state_dict(sd, strict=True)
                    n_p = sum(p.numel() for p in enc.parameters())
                    if n_p != expected_params:
                        gate_errors.append(f"{regime}/{method}/{skey}: param mismatch {n_p} != {expected_params}")
                    for kn, vt in sd.items():
                        if not torch.isfinite(vt).all():
                            gate_errors.append(f"{regime}/{method}/{skey}: non-finite {kn}")
                    total_loaded += 1
                except Exception as exc:
                    gate_errors.append(f"{regime}/{method}/{skey}: {exc}")
                    continue
                m = eval_taskC_encoder(enc, tr, te, qd_tr, qd_te, pure_rot, 950 + seed_num)
                rows.append({"seed": seed_num, **m})
            if len(rows) < 3:
                gate_errors.append(f"{regime}/{method}: expected >=3 seeds, got {len(rows)}")
            per_seed[regime][method] = rows
            if rows:
                keys = [k for k in rows[0] if k != "seed"]
                summary[regime][method] = {
                    k: {
                        "mean": round(float(np.mean([r[k] for r in rows])), 4),
                        "std": round(float(np.std([r[k] for r in rows])), 4),
                        "min": round(float(np.min([r[k] for r in rows])), 4),
                        "max": round(float(np.max([r[k] for r in rows])), 4),
                    }
                    for k in keys
                }

    if len(summary["translation_parallax"]) < 2:
        gate_errors.append("Need >=2 methods on translation_parallax (best + >=1 baseline)")
    if len(summary["pure_rotation"]) < 1:
        gate_errors.append("Need >=1 control method on pure_rotation")

    best_tp_method = None
    best_tp_depth = -999.0
    for m, stats in summary["translation_parallax"].items():
        d_val = stats["r2_depth_mlp"]["mean"]
        if d_val > best_tp_depth:
            best_tp_depth = d_val
            best_tp_method = m

    out = {
        "ckpt_path": args.ckpt,
        "eval_wall_sec": round(time.time() - t0, 2),
        "total_loaded": total_loaded,
        "expected_params": expected_params,
        "gate_passed": len(gate_errors) == 0 and total_loaded >= 9,
        "gate_errors": gate_errors,
        "best_tp_method": best_tp_method,
        "best_tp_depth_mlp_mean": round(best_tp_depth, 4),
        "summary": summary,
        "per_seed": per_seed,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"Task C Private Test Gate: passed={out['gate_passed']} ({total_loaded} encoders, best={best_tp_method} depth={best_tp_depth:+.4f}, {out['eval_wall_sec']}s)")
    for reg in ["translation_parallax", "pure_rotation"]:
        print(f"  -- {reg} --")
        for m, v in summary[reg].items():
            p5 = f" | plan5_r={v['plan5_depth_mlp_r2']['mean']:+.3f}" if "plan5_depth_mlp_r2" in v else ""
            print(
                f"    {m:20s} pos_lin={v['r2_pos3d_lin']['mean']:+.3f} (min {v['r2_pos3d_lin']['min']:+.3f}) | "
                f"depth_mlp={v['r2_depth_mlp']['mean']:+.3f} (min {v['r2_depth_mlp']['min']:+.3f}) | "
                f"dyn_dist={v['r2_dyn_distractor_lin']['mean']:+.3f} | sky={v['r2_skybox_rot_lin']['mean']:+.3f}{p5}"
            )


if __name__ == "__main__":
    main()
