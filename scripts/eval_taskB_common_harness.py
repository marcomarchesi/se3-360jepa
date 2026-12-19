#!/usr/bin/env python3
"""Common Independent Held-Out Evaluation Harness for Task B (360-JEPA Translation & Parallax).

Evaluates any branch's exported checkpoints.pt strictly against the withheld private test split:
  - Condition 1 (`translation_parallax`, 6 methods x 5 seeds = 30 encoders):
      1. 3D near-field position p_t R^2 (Linear & MLP)
      2. Metric depth r_t = ||p_t|| R^2 & RMSE (Linear & MLP)
      3. Bearing unit ray u_hat_t R^2 (Linear & MLP)
      4. Multi-step open-loop 3D parallax rollout (k=1, 3, 5 steps in latent space using linear
         dynamics h_{t+1} = A h_t + B a_t + c fit on Train) -> k=3 & k=5 3D pos & depth R^2 (Linear & MLP)
      5. Far-field background leakage R^2(b1, b2) & slow-cloud leakage R^2(c)
      6. Ego-translation linear IDM R^2 from (h_t, h_{t+1}) -> dt_t
  - Condition 2 (`pure_rotation`, 3 methods x 5 seeds = 15 encoders):
      Depth R^2 (Linear & MLP), 3D pos R^2, bearing ray R^2, and far-field leakage R^2(b1, b2).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "nod_accel"))
from reusable_eval_lib import StandardEncoderMLP, fit_mlp_regressor, linear_r2, set_fast_cpu

CONDITIONS = {
    "translation_parallax": (
        "passive_ray_jepa",
        "passive_sigreg",
        "ego_fwd_jepa",
        "ego_idm",
        "ego_idm_fwd",
        "ego_pred_ae",
    ),
    "pure_rotation": (
        "passive_ray_jepa",
        "ego_fwd_jepa",
        "ego_idm_fwd",
    ),
}


def load_enc(entry: dict) -> StandardEncoderMLP:
    enc = StandardEncoderMLP(12, 48, 3)
    sd = entry["state_dict"]
    if "0.weight" in sd and "net.0.weight" not in sd:
        sd = {f"net.{k}": v for k, v in sd.items()}
    enc.load_state_dict(sd, strict=True)
    enc.eval()
    return enc


def encode(enc, x_np: np.ndarray) -> np.ndarray:
    if enc is None:
        return x_np.astype(np.float32)
    with torch.no_grad():
        return enc(torch.from_numpy(x_np.astype(np.float32))).numpy()


def r2_pooled(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / (np.sum((y_true - y_true.mean(0, keepdims=True)) ** 2) + 1e-12))


def eval_regime(enc, tr: dict, te: dict, tr_pfx: str, te_pfx: str, seed: int, include_plan: bool) -> dict:
    H0_tr = encode(enc, tr[f"{tr_pfx}_x0"])
    H1_tr = encode(enc, tr[f"{tr_pfx}_x1"])
    H0_te = encode(enc, te[f"{te_pfx}_x0"])
    H1_te = encode(enc, te[f"{te_pfx}_x1"])
    if not (np.all(np.isfinite(H0_tr)) and np.all(np.isfinite(H0_te))):
        raise ValueError("Non-finite encoder outputs")

    # 1. Linear probes
    r2_p_lin = float(np.mean(linear_r2(H0_tr, tr[f"{tr_pfx}_z0"], H0_te, te[f"{te_pfx}_z0"])))
    r2_r_lin = float(linear_r2(H0_tr, tr[f"{tr_pfx}_r0"], H0_te, te[f"{te_pfx}_r0"])[0])
    r2_ray_lin = float(np.mean(linear_r2(H0_tr, tr[f"{tr_pfx}_ray0"], H0_te, te[f"{te_pfx}_ray0"])))
    d_r2 = linear_r2(H0_tr, tr[f"{tr_pfx}_d0"], H0_te, te[f"{te_pfx}_d0"])
    r2_far_lin = float(np.mean(d_r2[:6]))
    r2_cloud_lin = float(np.mean(d_r2[6:]))

    # 2. MLP probes (separates nonlinear state capture from linear geometry)
    p_mlp = fit_mlp_regressor(H0_tr, tr[f"{tr_pfx}_z0"], H0_te, seed=seed + 101)
    r_mlp = fit_mlp_regressor(H0_tr, tr[f"{tr_pfx}_r0"], H0_te, seed=seed + 202)
    r2_p_mlp = r2_pooled(te[f"{te_pfx}_z0"], p_mlp)
    r2_r_mlp = r2_pooled(te[f"{te_pfx}_r0"], r_mlp)
    rmse_r_mlp = float(np.sqrt(np.mean((te[f"{te_pfx}_r0"] - r_mlp) ** 2)))

    out = dict(
        r2_pos3d_lin=r2_p_lin,
        r2_pos3d_mlp=r2_p_mlp,
        r2_depth_lin=r2_r_lin,
        r2_depth_mlp=r2_r_mlp,
        rmse_depth_mlp=rmse_r_mlp,
        r2_ray_lin=r2_ray_lin,
        r2_far_bg_lin=r2_far_lin,
        r2_cloud_lin=r2_cloud_lin,
    )

    if include_plan:
        # Linear IDM (h0, h1) -> dt_0
        r2_idm_dt = float(
            np.mean(
                linear_r2(
                    np.hstack([H0_tr, H1_tr]),
                    tr[f"{tr_pfx}_u0"],
                    np.hstack([H0_te, H1_te]),
                    te[f"{te_pfx}_u0"],
                )
            )
        )
        out["r2_idm_dt_lin"] = r2_idm_dt

        # Multi-step open-loop latent rollout (k=1, 3, 5) via linear dynamics h' = A h + B a + c
        d_lat = H0_tr.shape[1]
        X_dyn = np.column_stack([H0_tr, tr[f"{tr_pfx}_a0"], np.ones(len(H0_tr), dtype=np.float32)])
        reg = 1e-4 * np.eye(X_dyn.shape[1], dtype=np.float64)
        reg[-1, -1] = 0.0
        W_dyn = np.linalg.solve(X_dyn.T @ X_dyn + reg, X_dyn.T @ H1_tr).astype(np.float32)
        A_lat, B_lat, c_lat = W_dyn[:d_lat], W_dyn[d_lat : d_lat + 6], W_dyn[-1]

        R_tr = np.column_stack([H0_tr, np.ones(len(H0_tr), dtype=np.float32)])
        reg_r = 1e-4 * np.eye(R_tr.shape[1], dtype=np.float64)
        reg_r[-1, -1] = 0.0
        W_pos = np.linalg.solve(R_tr.T @ R_tr + reg_r, R_tr.T @ tr[f"{tr_pfx}_z0"]).astype(np.float32)

        a_seq = te[f"{te_pfx}_a_seq5"]
        h_roll = H0_te.copy()
        roll = {}
        for k in range(1, 6):
            h_roll = h_roll @ A_lat + a_seq[:, k - 1, :] @ B_lat + c_lat[None, :]
            if k in (1, 3, 5):
                roll[k] = h_roll.copy()

        for k in (1, 3, 5):
            pred_p_lin = np.column_stack([roll[k], np.ones(len(roll[k]), dtype=np.float32)]) @ W_pos
            out[f"plan{k}_pos3d_lin_r2"] = r2_pooled(te[f"{te_pfx}_z{k}"], pred_p_lin)

        pred5_r_mlp = fit_mlp_regressor(H0_tr, tr[f"{tr_pfx}_r0"], roll[5], seed=seed + 303)
        out["plan5_depth_mlp_r2"] = r2_pooled(te[f"{te_pfx}_r5"], pred5_r_mlp)

    Hc = H0_te - H0_te.mean(0, keepdims=True)
    svals = np.linalg.svd((Hc.T @ Hc) / len(Hc), compute_uv=False)
    out["cov_cond"] = float(svals[0] / max(float(svals[-1]), 1e-12))
    return out


def agg(runs: list[dict]) -> dict:
    keys = [k for k in runs[0].keys() if k != "seed"]
    return {
        k: dict(
            median=float(np.median([r[k] for r in runs])),
            mean=float(np.mean([r[k] for r in runs])),
            std=float(np.std([r[k] for r in runs])),
            min=float(min([r[k] for r in runs])),
            max=float(max([r[k] for r in runs])),
        )
        for k in keys
    }


def main() -> None:
    set_fast_cpu()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--train-val", required=True, type=Path)
    ap.add_argument("--private-test", required=True, type=Path)
    ap.add_argument("--seeds", default="10,11,12,13,14")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    t0 = time.perf_counter()
    seeds = [int(x.strip()) for x in args.seeds.split(",")]
    tr = dict(np.load(args.train_val))
    te = dict(np.load(args.private_test))
    bundle = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    expected_params = (12 * 48 + 48) + (48 * 48 + 48) + (48 * 3 + 3)  # 3,123
    gate_errors = []
    summary, per_seed = {}, {}
    total_loaded = 0
    expected_total = sum(len(ms) for ms in CONDITIONS.values()) * len(seeds)

    for cond_name, methods in CONDITIONS.items():
        cond_dict = bundle.get("conditions", {}).get(cond_name, {})
        summary[cond_name], per_seed[cond_name] = {}, {}
        tr_pfx, te_pfx = ("tr", "te") if cond_name == "translation_parallax" else ("rot_tr", "rot_te")
        inc_plan = cond_name == "translation_parallax"

        for m in methods:
            if m not in cond_dict:
                gate_errors.append(f"Missing {cond_name}/{m}")
                continue
            seeds_map = cond_dict[m].get("eval_seeds", {})
            runs = []
            for s in seeds:
                entry = seeds_map.get(str(s), seeds_map.get(s))
                if entry is None:
                    gate_errors.append(f"Missing {cond_name}/{m}/seed={s}")
                    continue
                try:
                    enc = load_enc(entry)
                    n_p = sum(p.numel() for p in enc.parameters())
                    if n_p != expected_params:
                        gate_errors.append(f"Param mismatch {cond_name}/{m}/seed={s}: {n_p} != {expected_params}")
                    res = eval_regime(enc, tr, te, tr_pfx, te_pfx, seed=s, include_plan=inc_plan)
                    res["seed"] = s
                    runs.append(res)
                    total_loaded += 1
                except Exception as exc:
                    gate_errors.append(f"Eval error {cond_name}/{m}/seed={s}: {exc}")
            if runs:
                per_seed[cond_name][m] = runs
                summary[cond_name][m] = agg(runs)

    out = dict(
        ckpt_path=str(args.ckpt),
        eval_wall_sec=time.perf_counter() - t0,
        total_loaded=total_loaded,
        expected_total=expected_total,
        gate_passed=(len(gate_errors) == 0 and total_loaded == expected_total),
        gate_errors=gate_errors,
        reference_raw_12d=dict(
            translation_parallax=eval_regime(None, tr, te, "tr", "te", seed=0, include_plan=True),
            pure_rotation=eval_regime(None, tr, te, "rot_tr", "rot_te", seed=0, include_plan=False),
        ),
        summary=summary,
        per_seed=per_seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f"Task B Harness: {total_loaded}/{expected_total} | gate_passed={out['gate_passed']} | wall={out['eval_wall_sec']:.1f}s")
    if gate_errors:
        print("Gate errors:", gate_errors)
    for cond_name, methods in CONDITIONS.items():
        print(f"--- {cond_name} ---")
        for m in methods:
            if m not in summary[cond_name]:
                continue
            sm = summary[cond_name][m]
            extra = (
                f" | plan5_p={sm['plan5_pos3d_lin_r2']['median']:+.3f} plan5_r={sm['plan5_depth_mlp_r2']['median']:+.3f}"
                if cond_name == "translation_parallax"
                else ""
            )
            print(
                f"  {m:18s} | pos3d={sm['r2_pos3d_lin']['median']:+.3f}/{sm['r2_pos3d_mlp']['median']:+.3f} "
                f"| depth={sm['r2_depth_lin']['median']:+.3f}/{sm['r2_depth_mlp']['median']:+.3f} (min={sm['r2_depth_mlp']['min']:+.3f}) "
                f"| far_bg={sm['r2_far_bg_lin']['median']:+.3f} cloud={sm['r2_cloud_lin']['median']:+.3f}{extra}"
            )


if __name__ == "__main__":
    main()
