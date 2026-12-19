#!/usr/bin/env python3
"""Generate frozen Train/Val (public) and strictly withheld Test splits for Task B
(Synthetic 360-JEPA Translation & Depth-Dependent Parallax, arXiv:2612.22573v2).

Two regimes with identical 12D nonlinearly mixed spherical-camera observations:
  1. `translation_parallax` (primary): 3D camera ego-translation dt ~ 0.35 + mild rotation dw ~ 0.05.
     Near-field 3D landmark p_t (depth r_t in [1.3, 4.6]) evolves as p_{t+1} = R(dw)^T (p_t - dt),
     while 2 far-field celestial background rays b1, b2 rotate rigidly with ZERO translational parallax
     (R(dw)^T b_k) and 2 slow OU clouds c_t (rho=[0.988, 0.982]) drift independently.
  2. `pure_rotation` (SO(3) diagnostic): dt = 0, dw ~ 0.08. Near-field rays and far-field rays
     both rotate rigidly by R(dw)^T with zero depth-dependent parallax (arXiv:2612.22573v2 limitation).

Observation (12D, standardized on Train):
  [u_hat_t (3D bearing ray), 1.0/r_t (1D subtle angular scale cue), b1_t (3D), b2_t (3D), c_t (2D)]
  mixed via fixed orthogonal Q12 and invertible warp m + 0.15 * tanh(m).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIR = REPO_ROOT / "results" / "nod_accel_benchmark" / "taskB_360parallax" / "shared_data"
PRIVATE_DIR = Path(
    "/Users/marcomarchesi/.gemini/antigravity/brain/e32c74b9-d483-40ad-88bf-01198a904509/scratch/private_taskB_test"
)

CLOUD_RHO = np.array([0.988, 0.982], dtype=np.float64)


def make_Q12(seed: int = 7360) -> np.ndarray:
    rng = np.random.default_rng(seed)
    M = rng.normal(0.0, 1.0, size=(12, 12))
    Q, R = np.linalg.qr(M)
    Q = Q * np.sign(np.diag(R))[None, :]
    return Q.astype(np.float32)


def mix_obs_12d(p: np.ndarray, b1: np.ndarray, b2: np.ndarray, c: np.ndarray, Q12: np.ndarray) -> np.ndarray:
    r = np.linalg.norm(p, axis=-1, keepdims=True)
    u_hat = p / np.maximum(r, 1e-6)
    ang_scale = 1.0 / np.maximum(r, 1e-6)  # subtle perspective scale cue (std ~ 0.10)
    raw = np.concatenate([u_hat, ang_scale, b1, b2, c], axis=-1).astype(np.float32)
    m = raw @ Q12.T
    return (m + 0.15 * np.tanh(m)).astype(np.float32)


def simulate_episodes(
    n_eps: int,
    ep_len: int,
    trans_scale: float,
    rot_scale: float,
    seed: int,
    Q12: np.ndarray,
) -> dict:
    rng = np.random.default_rng(seed)
    cloud_sd = np.sqrt(1.0 - CLOUD_RHO ** 2)
    T_ep = ep_len + 5  # supports k=1..5 open-loop lookahead

    P = np.zeros((n_eps, T_ep, 3), dtype=np.float32)
    B1 = np.zeros((n_eps, T_ep, 3), dtype=np.float32)
    B2 = np.zeros((n_eps, T_ep, 3), dtype=np.float32)
    C = np.zeros((n_eps, T_ep, 2), dtype=np.float32)
    DT = np.zeros((n_eps, T_ep - 1, 3), dtype=np.float32)
    DW = np.zeros((n_eps, T_ep - 1, 3), dtype=np.float32)

    for ep in range(n_eps):
        d0 = rng.normal(size=3)
        d0 /= np.linalg.norm(d0)
        p = d0 * rng.uniform(1.6, 3.8)
        b1 = rng.normal(size=3)
        b1 /= np.linalg.norm(b1)
        b2 = rng.normal(size=3)
        b2 /= np.linalg.norm(b2)
        c = rng.normal(size=2)

        # 5-step burn-in
        for _ in range(5):
            dt = (trans_scale * rng.normal(size=3) + 0.08 * (p - 2.6 * p / np.linalg.norm(p))) if trans_scale > 0 else np.zeros(3)
            dw = rot_scale * rng.normal(size=3)
            R = Rotation.from_rotvec(dw).as_matrix()
            pn = R.T @ (p - dt)
            rn = np.linalg.norm(pn)
            if rn < 1.25 or rn > 4.6:
                dt = 0.25 * (p - 2.6 * p / np.linalg.norm(p)) if trans_scale > 0 else np.zeros(3)
                pn = R.T @ (p - dt)
            p, b1, b2 = pn, R.T @ b1, R.T @ b2
            c = CLOUD_RHO * c + cloud_sd * rng.normal(size=2)

        P[ep, 0], B1[ep, 0], B2[ep, 0], C[ep, 0] = p, b1, b2, c

        for t in range(T_ep - 1):
            dt = (trans_scale * rng.normal(size=3) + 0.08 * (p - 2.6 * p / np.linalg.norm(p))) if trans_scale > 0 else np.zeros(3)
            dw = rot_scale * rng.normal(size=3)
            R = Rotation.from_rotvec(dw).as_matrix()
            pn = R.T @ (p - dt)
            rn = np.linalg.norm(pn)
            if rn < 1.25 or rn > 4.6:
                dt = 0.25 * (p - 2.6 * p / np.linalg.norm(p)) if trans_scale > 0 else np.zeros(3)
                pn = R.T @ (p - dt)
            b1n, b2n = R.T @ b1, R.T @ b2
            cn = CLOUD_RHO * c + cloud_sd * rng.normal(size=2)
            DT[ep, t] = dt
            DW[ep, t] = dw
            P[ep, t + 1], B1[ep, t + 1], B2[ep, t + 1], C[ep, t + 1] = pn, b1n, b2n, cn
            p, b1, b2, c = pn, b1n, b2n, cn

    X12 = mix_obs_12d(P, B1, B2, C, Q12)
    return dict(P=P, B1=B1, B2=B2, C=C, DT=DT, DW=DW, X12=X12)


def flatten_split(sp: dict, mu12: np.ndarray, sd12: np.ndarray, prefix: str) -> dict:
    P, B1, B2, C, DT, DW, X12 = sp["P"], sp["B1"], sp["B2"], sp["C"], sp["DT"], sp["DW"], sp["X12"]
    L = P.shape[1] - 5
    X12n = ((X12 - mu12) / sd12).astype(np.float32)
    R_depth = np.linalg.norm(P, axis=-1, keepdims=True).astype(np.float32)
    RAY = (P / np.maximum(R_depth, 1e-6)).astype(np.float32)
    D_all = np.concatenate([B1, B2, C], axis=-1).astype(np.float32)
    A_all = np.concatenate([DT, DW], axis=-1).astype(np.float32)
    return {
        f"{prefix}_z0": P[:, :L].reshape(-1, 3),
        f"{prefix}_z1": P[:, 1 : L + 1].reshape(-1, 3),
        f"{prefix}_z3": P[:, 3 : L + 3].reshape(-1, 3),
        f"{prefix}_z5": P[:, 5 : L + 5].reshape(-1, 3),
        f"{prefix}_r0": R_depth[:, :L].reshape(-1, 1),
        f"{prefix}_r1": R_depth[:, 1 : L + 1].reshape(-1, 1),
        f"{prefix}_r3": R_depth[:, 3 : L + 3].reshape(-1, 1),
        f"{prefix}_r5": R_depth[:, 5 : L + 5].reshape(-1, 1),
        f"{prefix}_ray0": RAY[:, :L].reshape(-1, 3),
        f"{prefix}_ray1": RAY[:, 1 : L + 1].reshape(-1, 3),
        f"{prefix}_ray3": RAY[:, 3 : L + 3].reshape(-1, 3),
        f"{prefix}_ray5": RAY[:, 5 : L + 5].reshape(-1, 3),
        f"{prefix}_d0": D_all[:, :L].reshape(-1, 8),
        f"{prefix}_d1": D_all[:, 1 : L + 1].reshape(-1, 8),
        f"{prefix}_x0": X12n[:, :L].reshape(-1, 12),
        f"{prefix}_x1": X12n[:, 1 : L + 1].reshape(-1, 12),
        f"{prefix}_x2": X12n[:, 2 : L + 2].reshape(-1, 12),
        f"{prefix}_u0": DT[:, :L].reshape(-1, 3),
        f"{prefix}_w0": DW[:, :L].reshape(-1, 3),
        f"{prefix}_a0": A_all[:, :L].reshape(-1, 6),
        f"{prefix}_a_seq5": np.stack([A_all[:, k : L + k] for k in range(5)], axis=2).reshape(-1, 5, 6),
    }


def main() -> None:
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    Q12 = make_Q12(7360)

    # Regime 1: translation_parallax (primary)
    tr = simulate_episodes(160, 48, trans_scale=0.35, rot_scale=0.05, seed=41001, Q12=Q12)
    va = simulate_episodes(50, 48, trans_scale=0.35, rot_scale=0.05, seed=42002, Q12=Q12)
    te = simulate_episodes(100, 48, trans_scale=0.35, rot_scale=0.05, seed=43003, Q12=Q12)
    mu12 = tr["X12"][:, :-5].reshape(-1, 12).mean(axis=0).astype(np.float32)
    sd12 = (tr["X12"][:, :-5].reshape(-1, 12).std(axis=0) + 1e-8).astype(np.float32)

    # Regime 2: pure_rotation (SO(3) diagnostic, dt=0)
    rtr = simulate_episodes(120, 48, trans_scale=0.0, rot_scale=0.08, seed=51001, Q12=Q12)
    rva = simulate_episodes(40, 48, trans_scale=0.0, rot_scale=0.08, seed=52002, Q12=Q12)
    rte = simulate_episodes(80, 48, trans_scale=0.0, rot_scale=0.08, seed=53003, Q12=Q12)
    rmu12 = rtr["X12"][:, :-5].reshape(-1, 12).mean(axis=0).astype(np.float32)
    rsd12 = (rtr["X12"][:, :-5].reshape(-1, 12).std(axis=0) + 1e-8).astype(np.float32)

    pub = {}
    pub.update(flatten_split(tr, mu12, sd12, "tr"))
    pub.update(flatten_split(va, mu12, sd12, "va"))
    pub.update(flatten_split(rtr, rmu12, rsd12, "rot_tr"))
    pub.update(flatten_split(rva, rmu12, rsd12, "rot_va"))
    pub["mu12"], pub["sd12"], pub["Q12"] = mu12, sd12, Q12
    pub["rot_mu12"], pub["rot_sd12"] = rmu12, rsd12
    pub["cloud_rho"] = CLOUD_RHO.astype(np.float32)

    priv = {}
    priv.update(flatten_split(te, mu12, sd12, "te"))
    priv.update(flatten_split(rte, rmu12, rsd12, "rot_te"))
    priv["mu12"], priv["sd12"], priv["Q12"] = mu12, sd12, Q12
    priv["rot_mu12"], priv["rot_sd12"] = rmu12, rsd12

    pub_path = PUBLIC_DIR / "taskB_train_val.npz"
    priv_path = PRIVATE_DIR / "taskB_test.npz"
    np.savez_compressed(pub_path, **pub)
    np.savez_compressed(priv_path, **priv)

    meta = dict(
        task="Task B: Synthetic 360-JEPA Translation & Depth-Dependent Parallax (arXiv:2612.22573v2)",
        obs_dim=12,
        latent_dim=3,
        regimes={
            "translation_parallax": dict(
                trans_scale=0.35,
                rot_scale=0.05,
                n_train=int(len(pub["tr_x0"])),
                n_val=int(len(pub["va_x0"])),
                methods=["passive_ray_jepa", "passive_sigreg", "ego_fwd_jepa", "ego_idm", "ego_idm_fwd", "ego_pred_ae"],
            ),
            "pure_rotation": dict(
                trans_scale=0.0,
                rot_scale=0.08,
                n_train=int(len(pub["rot_tr_x0"])),
                n_val=int(len(pub["rot_va_x0"])),
                methods=["passive_ray_jepa", "ego_fwd_jepa", "ego_idm_fwd"],
            ),
        },
        val_model_seeds=[0, 1],
        eval_model_seeds=[10, 11, 12, 13, 14],
        public_file=str(pub_path),
    )
    (PUBLIC_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
