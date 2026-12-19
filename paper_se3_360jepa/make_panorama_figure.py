#!/usr/bin/env python3
"""Render publication-grade Figure 1: 360-deg Equirectangular Panorama Comparison (Exp 2 vs Exp 3)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent


def load_font(size: int):
    for p in [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial.ttf",
    ]:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def main():
    p360 = np.load(ROOT / "results/pixel360_pilot/shared_data/pixel360_train_val.npz")
    pC = np.load(ROOT / "results/nod_v2_benchmark/taskC_occluded360/shared_data/taskC_train_val.npz")

    out_dir = ROOT / "paper_se3_360jepa/figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick an episode in Task C with visible close-pass / occlusion frames
    steps_a = [0, 8, 16, 24]
    steps_c = [0, 8, 16, 24]

    scale = 6
    H, W = 24, 48
    tw, th = W * scale, H * scale  # 288 x 144 per panel
    pad_x, pad_y = 18, 44
    margin_l, margin_r, margin_t, margin_b = 24, 24, 52, 22
    row_gap = 56

    canvas_w = margin_l + 4 * tw + 3 * pad_x + margin_r
    canvas_h = margin_t + th + row_gap + th + margin_b + 36
    img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = load_font(21)
    f_sub = load_font(16)

    # Row 1: Exp 2 (Single-Landmark Pixel-360)
    draw.text(
        (margin_l, 14),
        "A. Single-Landmark 360° Panoramas (Exp. 2): 97.4% skybox+clouds, 2.6% static red/gold landmark",
        fill=(20, 24, 34),
        font=f_title,
    )
    for j, t in enumerate(steps_a):
        frame = np.transpose(p360["tp_va_imgs"][0, t], (1, 2, 0))
        r = float(np.linalg.norm(p360["tp_va_p"][0, t]))
        tile = Image.fromarray(frame).resize((tw, th), Image.Resampling.NEAREST)
        x0 = margin_l + j * (tw + pad_x)
        y0 = margin_t
        img.paste(tile, (x0, y0))
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + th - 1], outline=(70, 78, 92), width=2)
        draw.text((x0 + 4, y0 + th + 6), f"t = {t}   |   depth r = {r:.2f} m", fill=(45, 52, 64), font=f_sub)

    # Row 2: Exp 3 (Occluded Task C + Moving Foreground Distractor)
    y_row2_title = margin_t + th + row_gap - 12
    draw.text(
        (margin_l, y_row2_title),
        "B. Occluded Dynamic-Distractor 360° Panoramas (Exp. 3): adds moving cyan/emerald distractor + z-buffer occlusion",
        fill=(20, 24, 34),
        font=f_title,
    )
    y_row2 = y_row2_title + 34
    for j, t in enumerate(steps_c):
        frame = np.transpose(pC["tp_va_imgs"][0, t], (1, 2, 0))
        r = float(np.linalg.norm(pC["tp_va_p"][0, t]))
        rq = float(np.linalg.norm(pC["tp_va_q_dyn"][0, t]))
        tile = Image.fromarray(frame).resize((tw, th), Image.Resampling.NEAREST)
        x0 = margin_l + j * (tw + pad_x)
        img.paste(tile, (x0, y_row2))
        draw.rectangle([x0, y_row2, x0 + tw - 1, y_row2 + th - 1], outline=(70, 78, 92), width=2)
        draw.text((x0 + 4, y_row2 + th + 6), f"t = {t}   |   r_stat = {r:.2f} m, r_dyn = {rq:.2f} m", fill=(45, 52, 64), font=f_sub)

    out_path = out_dir / "fig1_panoramas.png"
    img.save(out_path, dpi=(300, 300))
    print("Saved:", out_path, img.size)


if __name__ == "__main__":
    main()
