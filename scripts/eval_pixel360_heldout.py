#!/usr/bin/env python3
"""Independent Held-Out Test Harness for Tier 2 Pixel-Level 360-degree SE(3) Parallax Benchmark.

Loads frozen encoder checkpoints (`checkpoints_se3_full3s.pt`), verifies exact parameter count
and finite weights on all 24 encoders, fits linear & MLP probes + 5-step rollout dynamics
strictly on Train (`pixel360_train_val.npz`), and evaluates ONLY on the untouched independent
held-out Test split (`pixel360_test.npz`, 55 episodes x 40 steps = 2,200 frames).

Also evaluates the Supervised Pixel CNN Oracle on the exact same untouched Test split for reference.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.prepare_pixel360_data import H, W, Pixel360Encoder, r2_score_np
from scripts.run_pixel360_se3_benchmark import (
    K_STEP,
    LATENT_DIM,
    evaluate_encoder_split,
    load_regime_split,
)


def eval_supervised_oracle_on_test(tr: dict, te: dict, seed: int = 0) -> dict[str, float]:
    torch.manual_seed(seed)
    enc = Pixel360Encoder(latent_dim=4)
    opt = torch.optim.Adam(enc.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600)

    x_tr = torch.from_numpy(tr["imgs"].reshape(-1, 3, H, W)).float() / 255.0
    p_tr = tr["p"].reshape(-1, 3)
    r_tr = np.linalg.norm(p_tr, axis=-1, keepdims=True)
    y_tr = torch.from_numpy(np.concatenate([p_tr, r_tr], axis=-1)).float()

    x_te = torch.from_numpy(te["imgs"].reshape(-1, 3, H, W)).float() / 255.0
    p_te = te["p"].reshape(-1, 3)
    r_te = np.linalg.norm(p_te, axis=-1)

    N = x_tr.shape[0]
    for _ in range(600):
        idx = torch.randint(0, N, (256,))
        loss = F.mse_loss(enc(x_tr[idx]), y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    enc.eval()
    with torch.no_grad():
        pred = enc(x_te).numpy()
    return {
        "test_pos3d_r2": round(r2_score_np(p_te, pred[:, :3]), 4),
        "test_depth_direct_r2": round(r2_score_np(r_te, pred[:, 3]), 4),
        "test_depth_rmse": round(float(np.sqrt(np.mean((r_te - pred[:, 3]) ** 2))), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="results/pixel360_pilot/checkpoints_se3_full3s.pt")
    ap.add_argument("--out", type=str, default="results/pixel360_pilot/heldout_test_se3_full3s.json")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(8)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    expected_params = sum(p.numel() for p in Pixel360Encoder(LATENT_DIM).parameters())

    tr_va_npz = np.load("results/pixel360_pilot/shared_data/pixel360_train_val.npz")
    te_npz = np.load("results/pixel360_pilot/shared_data/pixel360_test.npz")

    tp_tr = load_regime_split(tr_va_npz, "tp_tr", K_STEP)
    tp_te = load_regime_split(te_npz, "tp_te", K_STEP)
    pr_tr = load_regime_split(tr_va_npz, "pr_tr", K_STEP)
    pr_te = load_regime_split(te_npz, "pr_te", K_STEP)

    gate_errors = []
    total_loaded = 0
    summary = {"translation_parallax": {}, "pure_rotation": {}}
    per_seed = {"translation_parallax": {}, "pure_rotation": {}}

    for regime in ["translation_parallax", "pure_rotation"]:
        pure_rot = regime == "pure_rotation"
        tr = pr_tr if pure_rot else tp_tr
        te = pr_te if pure_rot else tp_te
        reg_ckpts = ckpt["checkpoints"].get(regime, {})
        for method, seeds_dict in reg_ckpts.items():
            rows = []
            for skey, sd in sorted(seeds_dict.items()):
                seed_num = int(skey.split("_")[-1])
                enc = Pixel360Encoder(latent_dim=LATENT_DIM)
                try:
                    enc.load_state_dict(sd, strict=True)
                    n_p = sum(p.numel() for p in enc.parameters())
                    if n_p != expected_params:
                        gate_errors.append(f"{regime}/{method}/{skey}: param mismatch {n_p} != {expected_params}")
                    for k_name, v_t in sd.items():
                        if not torch.isfinite(v_t).all():
                            gate_errors.append(f"{regime}/{method}/{skey}: non-finite {k_name}")
                    total_loaded += 1
                except Exception as exc:
                    gate_errors.append(f"{regime}/{method}/{skey}: {exc}")
                    continue

                metrics = evaluate_encoder_split(enc, tr, te, pure_rotation=pure_rot, eval_seed=900 + seed_num)
                rows.append({"seed": seed_num, **metrics})

            per_seed[regime][method] = rows
            if rows:
                keys = [k for k in rows[0].keys() if k != "seed"]
                summary[regime][method] = {
                    k: {
                        "mean": round(float(np.mean([r[k] for r in rows])), 4),
                        "std": round(float(np.std([r[k] for r in rows])), 4),
                        "min": round(float(np.min([r[k] for r in rows])), 4),
                        "max": round(float(np.max([r[k] for r in rows])), 4),
                    }
                    for k in keys
                }

    oracle_tp_te = eval_supervised_oracle_on_test(tp_tr, tp_te, seed=0)
    oracle_pr_te = eval_supervised_oracle_on_test(pr_tr, pr_te, seed=0)

    out = {
        "ckpt_path": args.ckpt,
        "eval_wall_sec": round(time.time() - t0, 2),
        "total_loaded": total_loaded,
        "expected_params": expected_params,
        "gate_passed": len(gate_errors) == 0 and total_loaded > 0,
        "gate_errors": gate_errors,
        "supervised_pixel_oracle_test": {
            "translation_parallax": oracle_tp_te,
            "pure_rotation": oracle_pr_te,
        },
        "summary": summary,
        "per_seed": per_seed,
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"Held-out test complete ({total_loaded} encoders, gate_passed={out['gate_passed']}, {out['eval_wall_sec']}s) -> {args.out}")
    print("\nSupervised Pixel Oracle on Untouched Test:")
    print("  translation_parallax:", oracle_tp_te)
    print("  pure_rotation:       ", oracle_pr_te)
    print("\n=== UNTOUCHED TEST SUMMARY: translation_parallax ===")
    for m, v in summary["translation_parallax"].items():
        print(
            f"  {m:18s} | pos_lin={v['r2_pos3d_lin']['mean']:+.3f} (min {v['r2_pos3d_lin']['min']:+.3f}) | "
            f"depth_mlp={v['r2_depth_mlp']['mean']:+.3f} (min {v['r2_depth_mlp']['min']:+.3f}, rmse {v['rmse_depth_mlp']['mean']:.3f}) | "
            f"snorm={v['r2_depth_scaled_norm']['mean']:+.3f} | "
            f"plan5_r={v['plan5_depth_mlp_r2']['mean']:+.3f} | "
            f"se3_zs_r={v['plan5_se3_zero_shot_depth_r2']['mean']:+.3f} | "
            f"sky={v['r2_skybox_rot_lin']['mean']:+.3f} | cloud={v['r2_cloud_lin']['mean']:+.3f}"
        )
    print("\n=== UNTOUCHED TEST SUMMARY: pure_rotation (SO(3), dt=0) ===")
    for m, v in summary["pure_rotation"].items():
        print(
            f"  {m:18s} | pos_lin={v['r2_pos3d_lin']['mean']:+.3f} | "
            f"depth_mlp={v['r2_depth_mlp']['mean']:+.3f} (min {v['r2_depth_mlp']['min']:+.3f}) | "
            f"sky={v['r2_skybox_rot_lin']['mean']:+.3f} | cloud={v['r2_cloud_lin']['mean']:+.3f}"
        )


if __name__ == "__main__":
    main()
