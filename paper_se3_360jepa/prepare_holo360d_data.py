#!/usr/bin/env python3
"""Build Real-World Holo360D (ECCV 2026) Multi-Scene 360-deg Benchmark via HTTP Range Streaming.

Streams ONLY the required sequential RGB/pose/mask frames + LiDAR mesh_depth EXRs directly from
Hugging Face (`ouou123/Holo360D`) without downloading multi-GB archives:
  - Official Train Split (6 real scenes: 4 Indoor + 2 Outdoor):
      100 sequential frames/scene of (RGB, mask, canonical SE(3) pose) -> 600 real panoramas
      30 strided frames/scene also include LiDAR mesh_depth (for probe fit & supervised oracle)
  - Official Unseen Test Split (3 real scenes: 2 Indoor + 1 Outdoor):
      40 frames/scene with full (RGB, mask, canonical SE(3) pose, LiDAR mesh_depth) -> 120 unseen real panoramas

Saves compact ~20 MB `.npz` files at 64x128 resolution + scene preview figure + warp verification.
"""

from __future__ import annotations

import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_se3_360jepa.prepare_dense360_data import colorize_disparity
from paper_se3_360jepa.probe_holo360d import RemoteHTTPFile, decode_exr_float32_zip16, parse_pose

H, W = 64, 128
HF_BASE = "https://huggingface.co/datasets/ouou123/Holo360D/resolve/main"

# Two exact Holo360D pose-file rig conventions (both verified to 0.8-8 cm median LiDAR error):
# - Per-frame `poses/<stem>.txt`: S_PER_FRAME = swap(x, y)
# - Unified `poses/pose.txt`:     S_POSE_TXT  = diag(-1, 1, 1)
S_PER_FRAME = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
S_POSE_TXT = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

TRAIN_SCENES = [
    "train/Indoor_012.zip",
    "train/Indoor_013.zip",
    "train/Indoor_014.zip",
    "train/Indoor_017.zip",
    "train/Outdoor_008.zip",
    "train/Outdoor_010.zip",
]
TEST_SCENES = [
    "test/Indoor_001.zip",
    "test/Indoor_016.zip",
    "test/Outdoor_004.zip",
]


def load_pose_table(zf: zipfile.ZipFile, names: list[str]) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Support both Holo360D pose layouts and return (pose_table, canonical_S_matrix)."""
    pose_files = [n for n in names if "/poses/" in n and n.endswith(".txt")]
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if len(pose_files) == 1 and Path(pose_files[0]).name == "pose.txt":
        txt = zf.read(pose_files[0]).decode("utf-8", errors="replace")
        for line in txt.splitlines():
            parts = line.strip().split()
            if len(parts) == 13 and parts[0] != "image":
                stem = Path(parts[0]).stem
                vals = [float(v) for v in parts[1:]]
                out[stem] = (np.array(vals[:3], dtype=np.float64), np.array(vals[3:], dtype=np.float64).reshape(3, 3))
        return out, S_POSE_TXT
    else:
        for pf in pose_files:
            stem = Path(pf).stem
            if stem == "pose":
                continue
            out[stem] = parse_pose(zf.read(pf).decode("utf-8", errors="replace"))
        return out, S_PER_FRAME


def fetch_scene(zip_rel_path: str, n_seq: int, n_depth: int, is_test: bool) -> dict:
    t0 = time.time()
    scene_name = Path(zip_rel_path).stem
    cache_dir = ROOT / "paper_se3_360jepa/data/holo_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{scene_name}_{n_seq}_{n_depth}.npz"
    if cache_path.exists():
        c = np.load(cache_path, allow_pickle=True)
        stats = json.loads(str(c["stats_json"]))
        print(f"  cached   {scene_name:12s} | warp L1 SO3={stats['warp_l1_so3']:.4f} -> SE3={stats['warp_l1_se3']:.4f}", flush=True)
        return {
            "name": scene_name,
            "imgs": c["imgs"],
            "masks": c["masks"],
            "depths": c["depths"],
            "has_depth": c["has_depth"],
            "R": c["R"],
            "x": c["x"],
            "stats": stats,
        }

    url = f"{HF_BASE}/{zip_rel_path}"
    rf = RemoteHTTPFile(url)
    with zipfile.ZipFile(rf, "r") as zf:
        names = zf.namelist()
        rgb_map = {Path(n).stem: n for n in names if "/rgb/" in n and n.endswith((".jpg", ".png"))}
        pose_table, S_mat = load_pose_table(zf, names)
        dep_map = {Path(n).stem: n for n in names if "/mesh_depth/" in n and n.endswith(".exr")}
        mask_map = {Path(n).stem: n for n in names if "/mask/" in n and n.endswith((".jpg", ".png"))}

        common = sorted(set(rgb_map) & set(pose_table) & set(dep_map))
        total_avail = len(common)
        assert total_avail >= n_seq, f"{scene_name}: only {total_avail} matched frames (< {n_seq})"

        stride = 2 if total_avail >= 2 * n_seq + 20 else 1
        start = max(0, (total_avail - stride * n_seq) // 2)
        sel_stems = [common[start + i * stride] for i in range(n_seq)]

        if is_test or n_depth >= n_seq:
            depth_idx_set = set(range(n_seq))
        else:
            depth_idx_set = set(np.linspace(0, n_seq - 1, n_depth, dtype=int).tolist())

        imgs = np.zeros((n_seq, 3, H, W), dtype=np.uint8)
        masks = np.ones((n_seq, H, W), dtype=np.uint8)
        depths = np.full((n_seq, H, W), np.nan, dtype=np.float32)
        has_depth = np.zeros((n_seq,), dtype=np.bool_)
        R_canon = np.zeros((n_seq, 3, 3), dtype=np.float32)
        x_canon = np.zeros((n_seq, 3), dtype=np.float32)

        for i, stem in enumerate(sel_stems):
            rgb_im = Image.open(io.BytesIO(zf.read(rgb_map[stem]))).convert("RGB").resize((W, H), Image.Resampling.BILINEAR)
            imgs[i] = np.transpose(np.asarray(rgb_im, dtype=np.uint8), (2, 0, 1))
            if stem in mask_map:
                m_im = Image.open(io.BytesIO(zf.read(mask_map[stem]))).convert("L").resize((W, H), Image.Resampling.NEAREST)
                masks[i] = (np.asarray(m_im, dtype=np.uint8) > 127).astype(np.uint8)
            t_raw, R_raw = pose_table[stem]
            R_canon[i] = (S_mat @ R_raw @ S_mat).astype(np.float32)
            x_canon[i] = (S_mat @ t_raw).astype(np.float32)
            if i in depth_idx_set:
                dep_full = decode_exr_float32_zip16(zf.read(dep_map[stem]))
                dep_rs = np.asarray(Image.fromarray(dep_full).resize((W, H), Image.Resampling.NEAREST), dtype=np.float32)
                depths[i] = dep_rs
                has_depth[i] = True

    # Quick geometric sanity check: SE(3) vs SO(3) RGB warp L1 on a depth-bearing frame pair
    from scripts.prepare_pixel360_data import make_sphere_rays
    rays = make_sphere_rays(H, W)
    d_idx = np.where(has_depth)[0]
    i0 = int(d_idx[len(d_idx) // 3])
    i1 = min(n_seq - 1, i0 + 3)
    dR = R_canon[i1] @ R_canon[i0].T
    dt = R_canon[i0] @ (x_canon[i1] - x_canon[i0])
    dep0 = depths[i0]
    valid = (dep0 > 0.25) & (dep0 < 80.0) & (masks[i0] > 0) & np.isfinite(dep0)
    kap0 = np.where(valid, 1.0 / np.clip(dep0, 0.25, 100.0), 0.0)
    rgb0 = np.transpose(imgs[i0].astype(np.float32) / 255.0, (1, 2, 0))
    rgb1 = np.transpose(imgs[i1].astype(np.float32) / 255.0, (1, 2, 0))

    def warp_l1(kap_m):
        v = np.einsum("ij,hwj->hwi", dR, rays - kap_m[..., None] * dt[None, None, :])
        u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
        ph = np.arctan2(u[..., 1], u[..., 0])
        th = np.arcsin(np.clip(u[..., 2], -1.0, 1.0))
        ux = (((ph / (2.0 * np.pi)) + 0.5) % 1.0) * W - 0.5
        vy = (0.5 - th / np.pi) * H - 0.5
        u0 = np.floor(ux).astype(np.int32) % W
        v0 = np.clip(np.round(vy).astype(np.int32), 0, H - 1)
        return float(np.mean(np.abs(rgb0[valid] - rgb1[v0, u0][valid])))

    l_so3 = warp_l1(np.zeros_like(kap0))
    l_se3 = warp_l1(kap0)
    med_step = float(np.median(np.linalg.norm(np.diff(x_canon, axis=0), axis=-1)))
    med_dep = float(np.median(dep0[valid])) if valid.any() else 0.0
    sec = round(time.time() - t0, 1)
    print(
        f"  streamed {scene_name:12s} ({total_avail:4d} avail, stride={stride}, n={n_seq}, exr={int(has_depth.sum())}) "
        f"in {sec:5.1f}s | step={med_step:.3f}m med_d={med_dep:.2f}m | warp L1 SO3={l_so3:.4f} -> SE3={l_se3:.4f} (gain={l_so3-l_se3:+.4f})",
        flush=True,
    )
    stats = {
        "total_avail": total_avail,
        "stride": stride,
        "med_step_m": round(med_step, 4),
        "med_depth_m": round(med_dep, 3),
        "warp_l1_so3": round(l_so3, 4),
        "warp_l1_se3": round(l_se3, 4),
    }
    np.savez_compressed(
        cache_path,
        imgs=imgs,
        masks=masks,
        depths=depths,
        has_depth=has_depth,
        R=R_canon,
        x=x_canon,
        stats_json=np.array(json.dumps(stats)),
    )
    return {
        "name": scene_name,
        "imgs": imgs,
        "masks": masks,
        "depths": depths,
        "has_depth": has_depth,
        "R": R_canon,
        "x": x_canon,
        "stats": stats,
    }


def save_scene_preview(scenes: list[dict], out_png: Path) -> None:
    scale = 2
    tw, th = W * scale, H * scale  # 256 x 128
    pad = 10
    cols = 3
    rows = len(scenes) // cols
    canvas = Image.new("RGB", (cols * (2 * tw + pad) + pad, rows * (th + 24) + pad), (255, 255, 255))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    for idx, sc in enumerate(scenes):
        r, c = divmod(idx, cols)
        x0 = pad + c * (2 * tw + pad)
        y0 = pad + r * (th + 24)
        d_idx = int(np.where(sc["has_depth"])[0][len(np.where(sc["has_depth"])[0]) // 2])
        rgb = np.transpose(sc["imgs"][d_idx], (1, 2, 0))
        dep = sc["depths"][d_idx]
        msk = sc["masks"][d_idx]
        valid = (dep > 0.25) & (dep < 80.0) & (msk > 0) & np.isfinite(dep)
        kap = np.where(valid, 1.0 / np.clip(dep, 0.25, 100.0), 0.0)
        vis_d = colorize_disparity(kap, vmax=0.8)
        canvas.paste(Image.fromarray(rgb).resize((tw, th), Image.Resampling.BILINEAR), (x0, y0 + 18))
        canvas.paste(Image.fromarray(vis_d).resize((tw, th), Image.Resampling.NEAREST), (x0 + tw, y0 + 18))
        tag = "TEST" if sc["name"] in ("Indoor_001", "Indoor_016", "Outdoor_004") else "TRAIN"
        draw.text((x0 + 4, y0 + 2), f"[{tag}] {sc['name']} (SO3={sc['stats']['warp_l1_so3']:.3f}->SE3={sc['stats']['warp_l1_se3']:.3f})", fill=(20, 24, 34))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print("Saved scene preview:", out_png, canvas.size)


def main():
    t0 = time.time()
    print("Streaming 9 real Holo360D scenes (6 Train + 3 Unseen Test, Indoor + Outdoor) via HTTP Range...", flush=True)
    tr_res, te_res = {}, {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {}
        for p in TRAIN_SCENES:
            futs[ex.submit(fetch_scene, p, 100, 30, False)] = ("train", p)
        for p in TEST_SCENES:
            futs[ex.submit(fetch_scene, p, 45, 45, True)] = ("test", p)
        for f in as_completed(futs):
            split, p = futs[f]
            r = f.result()
            (tr_res if split == "train" else te_res)[p] = r

    tr_list = [tr_res[p] for p in TRAIN_SCENES]
    te_list = [te_res[p] for p in TEST_SCENES]

    out_dir = ROOT / "paper_se3_360jepa/data"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "holo360d_real_train.npz",
        scene_names=np.array([s["name"] for s in tr_list]),
        imgs=np.stack([s["imgs"] for s in tr_list]),
        masks=np.stack([s["masks"] for s in tr_list]),
        depths=np.stack([s["depths"] for s in tr_list]),
        has_depth=np.stack([s["has_depth"] for s in tr_list]),
        R=np.stack([s["R"] for s in tr_list]),
        x=np.stack([s["x"] for s in tr_list]),
    )
    np.savez_compressed(
        out_dir / "holo360d_real_test.npz",
        scene_names=np.array([s["name"] for s in te_list]),
        imgs=np.stack([s["imgs"] for s in te_list]),
        masks=np.stack([s["masks"] for s in te_list]),
        depths=np.stack([s["depths"] for s in te_list]),
        has_depth=np.stack([s["has_depth"] for s in te_list]),
        R=np.stack([s["R"] for s in te_list]),
        x=np.stack([s["x"] for s in te_list]),
    )
    stats = {
        "resolution": [H, W],
        "wall_sec": round(time.time() - t0, 1),
        "train_scenes": {s["name"]: s["stats"] for s in tr_list},
        "test_scenes": {s["name"]: s["stats"] for s in te_list},
    }
    (out_dir / "holo360d_real_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    save_scene_preview(tr_list + te_list, ROOT / "paper_se3_360jepa/figures/holo360d_scenes_preview.png")
    print(f"Done in {stats['wall_sec']}s -> holo360d_real_train.npz & holo360d_real_test.npz", flush=True)


if __name__ == "__main__":
    main()
