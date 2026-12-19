#!/usr/bin/env python3
"""Verify pure-Python OpenEXR ZIP16 float32 decoder and exact Holo360D pose/ERP SE(3) warp convention."""

from __future__ import annotations

import io
import struct
import zlib
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import urllib.request

class RemoteHTTPFile(io.RawIOBase):
    def __init__(self, url: str):
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.url = resp.geturl()
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if (size is None or size < 0) else min(self.size - 1, self.pos + size - 1)
        if end < self.pos:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def inspect_exr_header(buf: bytes) -> dict:
    magic, _ = struct.unpack_from("<II", buf, 0)
    assert magic == 20000630, f"Not an EXR file: magic={magic}"
    off = 8
    attrs = {}
    while True:
        end_name = buf.index(b"\x00", off)
        name = buf[off:end_name].decode("ascii")
        off = end_name + 1
        if not name:
            break
        end_type = buf.index(b"\x00", off)
        atype = buf[off:end_type].decode("ascii")
        off = end_type + 1
        alen = struct.unpack_from("<I", buf, off)[0]
        off += 4
        val = buf[off : off + alen]
        off += alen
        if atype == "compression":
            attrs[name] = val[0]
        elif atype == "box2i":
            attrs[name] = struct.unpack("<4i", val)
        elif atype == "chlist":
            chans = []
            co = 0
            while co < len(val) and val[co] != 0:
                ce = val.index(b"\x00", co)
                cname = val[co:ce].decode("ascii")
                co = ce + 1
                ptype, plin, _, xs, ys = struct.unpack_from("<iB3sii", val, co)
                co += 16
                chans.append((cname, ptype, xs, ys))
            attrs[name] = chans
        elif atype == "lineOrder":
            attrs[name] = val[0]
    attrs["header_end"] = off
    return attrs


def decode_exr_float32_zip16(buf: bytes) -> np.ndarray:
    """Exact pure-Python decoder for single-channel float32 ZIP16 (compression=3) OpenEXR."""
    hdr = inspect_exr_header(buf)
    assert hdr["compression"] in (0, 2, 3), f"Unsupported EXR compression: {hdr['compression']}"
    chans = hdr["channels"]
    assert len(chans) == 1 and chans[0][1] == 2, f"Expected 1-ch float32, got {chans}"
    x0, y0, x1, y1 = hdr["dataWindow"]
    W, H = x1 - x0 + 1, y1 - y0 + 1
    lines_per_block = 16 if hdr["compression"] == 3 else 1
    n_blocks = (H + lines_per_block - 1) // lines_per_block

    off = hdr["header_end"]
    offsets = struct.unpack_from(f"<{n_blocks}Q", buf, off)
    img = np.zeros((H, W), dtype=np.float32)

    for b_idx, boff in enumerate(offsets):
        y_coord, psize = struct.unpack_from("<ii", buf, boff)
        raw = buf[boff + 8 : boff + 8 + psize]
        if hdr["compression"] in (2, 3):
            expected_lines = min(lines_per_block, H - (y_coord - y0))
            expected_bytes = expected_lines * W * 4
            if len(raw) < expected_bytes:
                raw = zlib.decompress(raw)
            # Undo OpenEXR horizontal byte predictor + reorder (interleave)
            t = np.frombuffer(raw, dtype=np.uint8).copy()
            # Predictor: t[i] = (t[i] + t[i-1] - 128) & 0xFF
            # Vectorized cumulative sum mod 256!
            if len(t) > 1:
                deltas = t[1:].astype(np.int32) - 128
                t[1:] = ((int(t[0]) + np.cumsum(deltas)) & 0xFF).astype(np.uint8)
            # Reorder: first half goes to even bytes, second half goes to odd bytes
            half = (len(t) + 1) // 2
            out_bytes = np.empty_like(t)
            out_bytes[0::2] = t[:half]
            out_bytes[1::2] = t[half:]
            arr = np.frombuffer(out_bytes.tobytes(), dtype=np.float32).reshape(expected_lines, W)
        else:
            expected_lines = min(lines_per_block, H - (y_coord - y0))
            arr = np.frombuffer(raw, dtype=np.float32).reshape(expected_lines, W)
        y_rel = y_coord - y0
        img[y_rel : y_rel + expected_lines] = arr
    return img


def parse_pose(txt: str) -> tuple[np.ndarray, np.ndarray]:
    vals = [float(x) for x in txt.strip().split()]
    assert len(vals) == 12
    t = np.array(vals[:3], dtype=np.float64)
    R = np.array(vals[3:], dtype=np.float64).reshape(3, 3)
    return t, R


def bilinear_sample_erp(img: np.ndarray, phi: np.ndarray, theta: np.ndarray, phi_mode: str) -> np.ndarray:
    """Sample HxWx3 equirectangular image at spherical angles (phi in [-pi, pi], theta in [-pi/2, pi/2])."""
    H, W = img.shape[:2]
    if phi_mode == "plus":
        u = ((phi + np.pi) / (2.0 * np.pi)) * W - 0.5
    elif phi_mode == "minus":
        u = ((-phi + np.pi) / (2.0 * np.pi)) * W - 0.5
    elif phi_mode == "zero_left":
        u = ((phi % (2.0 * np.pi)) / (2.0 * np.pi)) * W - 0.5
    elif phi_mode == "minus_zero_left":
        u = (((-phi) % (2.0 * np.pi)) / (2.0 * np.pi)) * W - 0.5
    elif phi_mode == "plus_half":
        u = (((phi + 0.5 * np.pi) % (2.0 * np.pi)) / (2.0 * np.pi)) * W - 0.5
    elif phi_mode == "minus_half":
        u = (((-phi + 0.5 * np.pi) % (2.0 * np.pi)) / (2.0 * np.pi)) * W - 0.5
    v = (0.5 - theta / np.pi) * H - 0.5

    u0 = np.floor(u).astype(np.int32) % W
    u1 = (u0 + 1) % W
    v0 = np.clip(np.floor(v).astype(np.int32), 0, H - 1)
    v1 = np.clip(v0 + 1, 0, H - 1)
    du = (u - np.floor(u))[..., None]
    dv = np.clip(v - np.floor(v), 0.0, 1.0)[..., None]

    c00 = img[v0, u0]
    c01 = img[v0, u1]
    c10 = img[v1, u0]
    c11 = img[v1, u1]
    return (1 - dv) * ((1 - du) * c00 + du * c01) + dv * ((1 - du) * c10 + du * c11)


def main():
    url = "https://huggingface.co/datasets/ouou123/Holo360D/resolve/main/test/Indoor_016.zip"
    rf = RemoteHTTPFile(url)
    with zipfile.ZipFile(rf, "r") as zf:
        names = zf.namelist()
        rgbs = sorted([n for n in names if "/rgb/" in n and n.endswith(".jpg")])
        poses = sorted([n for n in names if "/poses/" in n and n.endswith(".txt")])
        mdepths = sorted([n for n in names if "/mesh_depth/" in n and n.endswith(".exr")])
        masks = sorted([n for n in names if "/mask/" in n and n.endswith(".jpg")])

        # Match by timestamp stem
        pose_map = {Path(n).stem: n for n in poses}
        dep_map = {Path(n).stem: n for n in mdepths}
        mask_map = {Path(n).stem: n for n in masks}
        stems = [Path(n).stem for n in rgbs if Path(n).stem in pose_map and Path(n).stem in dep_map]
        print(f"Matched {len(stems)} frames in Indoor_016")

        # Grab frames 20 and 24 (good translation parallax!)
        i0, i1 = 20, 24
        s0, s1 = stems[i0], stems[i1]
        H_out, W_out = 96, 192

        def load_frame(stem):
            rgb = np.asarray(Image.open(io.BytesIO(zf.read(f"Indoor_016/rgb/{stem}.jpg"))).convert("RGB").resize((W_out, H_out), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            dep_full = decode_exr_float32_zip16(zf.read(dep_map[stem]))
            dep = np.asarray(Image.fromarray(dep_full).resize((W_out, H_out), Image.Resampling.NEAREST), dtype=np.float32)
            msk = np.asarray(Image.open(io.BytesIO(zf.read(mask_map[stem]))).convert("L").resize((W_out, H_out), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
            t, R = parse_pose(zf.read(pose_map[stem]).decode("utf-8"))
            return rgb, dep, msk, t, R

        rgb0, dep0, msk0, t0, R0 = load_frame(s0)
        rgb1, dep1, msk1, t1, R1 = load_frame(s1)

        valid = (dep0 > 0.2) & (dep0 < 50.0) & (msk0 > 0.5) & np.isfinite(dep0)
        print(f"Depth stats frame {i0}: valid={valid.mean()*100:.1f}%, p5={np.percentile(dep0[valid],5):.2f}m, med={np.median(dep0[valid]):.2f}m, p95={np.percentile(dep0[valid],95):.2f}m")
        print(f"Pose diff |t1-t0|={np.linalg.norm(t1-t0):.3f}m, det(R0)={np.linalg.det(R0):.4f}")

        # Save visual check of RGB + decoded LiDAR depth!
        from paper_se3_360jepa.prepare_dense360_data import colorize_disparity
        kap0 = np.where(valid, 1.0 / np.clip(dep0, 0.3, 50.0), 0.0)
        vis = np.concatenate([(rgb0 * 255).astype(np.uint8), colorize_disparity(kap0, vmax=0.8)], axis=0)
        out_p = Path("paper_se3_360jepa/figures/holo360d_probe_check.png")
        Image.fromarray(vis).resize((W_out * 3, H_out * 6), Image.Resampling.NEAREST).save(out_p)
        print("Saved probe check:", out_p)

        # Exhaustively test pose & ERP ray conventions to find the EXACT zero-bug SE(3) warp!
        jj, ii = np.meshgrid((np.arange(W_out) + 0.5) / W_out, (np.arange(H_out) + 0.5) / H_out)
        theta = (0.5 - ii) * np.pi  # +pi/2 top, -pi/2 bottom
        best = []
        for pose_mode in ["c2w", "w2c"]:
            if pose_mode == "c2w":
                # X_w = R_c2w @ X_c + t_c2w  =>  X_c1 = R1^T (R0 X_c0 + t0 - t1) = (R1^T R0) (X_c0 - R0^T (t1 - t0))
                dR = R1.T @ R0
                dt = R0.T @ (t1 - t0)
            else:
                # X_c = R_w2c @ X_w + t_w2c  =>  X_w = R0^T (X_c0 - t0) => X_c1 = R1 R0^T X_c0 + (t1 - R1 R0^T t0)
                dR = R1 @ R0.T
                dt = R0 @ (-R1.T @ t1 + R0.T @ t0)
            for phi_mode in ["plus", "minus", "zero_left", "minus_zero_left", "plus_half", "minus_half"]:
                if phi_mode == "plus":
                    phi = (jj - 0.5) * 2.0 * np.pi
                elif phi_mode == "minus":
                    phi = -(jj - 0.5) * 2.0 * np.pi
                elif phi_mode == "zero_left":
                    phi = jj * 2.0 * np.pi
                elif phi_mode == "minus_zero_left":
                    phi = -jj * 2.0 * np.pi
                elif phi_mode == "plus_half":
                    phi = jj * 2.0 * np.pi - 0.5 * np.pi
                elif phi_mode == "minus_half":
                    phi = -jj * 2.0 * np.pi + 0.5 * np.pi
                for up_axis in ["z_up", "y_up_neg", "y_up_pos"]:
                    ct, st = np.cos(theta), np.sin(theta)
                    cp, sp = np.cos(phi), np.sin(phi)
                    if up_axis == "z_up":
                        rays = np.stack([ct * cp, ct * sp, st], axis=-1)
                    elif up_axis == "y_up_pos":
                        rays = np.stack([ct * cp, st, ct * sp], axis=-1)
                    else:
                        rays = np.stack([ct * cp, -st, ct * sp], axis=-1)

                    # Compare SO(3) (kap=0) vs SE(3) (+dt, gt kap) vs SE(3) (-dt, gt kap)
                    def eval_warp(kap_map, sign=1.0):
                        v = np.einsum("ij,hwj->hwi", dR, rays - sign * kap_map[..., None] * dt[None, None, :])
                        vn = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8
                        u = v / vn
                        if up_axis == "z_up":
                            ph = np.arctan2(u[..., 1], u[..., 0])
                            th = np.arcsin(np.clip(u[..., 2], -1.0, 1.0))
                        elif up_axis == "y_up_pos":
                            ph = np.arctan2(u[..., 2], u[..., 0])
                            th = np.arcsin(np.clip(u[..., 1], -1.0, 1.0))
                        else:
                            ph = np.arctan2(u[..., 2], u[..., 0])
                            th = np.arcsin(np.clip(-u[..., 1], -1.0, 1.0))
                        w_rgb = bilinear_sample_erp(rgb1, ph, th, phi_mode)
                        return float(np.mean(np.abs(rgb0[valid] - w_rgb[valid])))

                    l_so3 = eval_warp(np.zeros_like(kap0), 1.0)
                    l_se3 = eval_warp(kap0, 1.0)
                    l_neg = eval_warp(kap0, -1.0)
                    best.append((l_se3, l_so3, l_neg, pose_mode, phi_mode, up_axis))

        best.sort(key=lambda x: x[0])
        print("\nTop 8 exact SE(3) warp conventions (lower L1 is better):")
        for l_se3, l_so3, l_neg, pm, phm, ua in best[:8]:
            print(f"  SE3={l_se3:.4f} | SO3={l_so3:.4f} | SE3(-dt)={l_neg:.4f} | gain={l_so3-l_se3:+.4f} | {pm:4s} {phm:15s} {ua}")


if __name__ == "__main__":
    main()
