# occlusion_engine/occluders.py
import os
import random
import cv2
import numpy as np

from occlusion_engine.overlay_utils import load_png_rgba, rotate_scale_rgba, overlay_rgba


def _find_pngs_for_kind(assets_dir: str, kind: str):
    """
    Looks for PNG overlays under assets_dir recursively.
    Filters by 'kind' appearing in folder/file name.
    """
    assets_dir = str(assets_dir)
    kind_l = kind.lower()

    pngs = []
    for root, _, files in os.walk(assets_dir):
        root_l = root.lower()
        for f in files:
            if not f.lower().endswith(".png"):
                continue
            full = os.path.join(root, f)
            name_l = f.lower()
            # match by folder or filename
            if kind_l in root_l or kind_l in name_l:
                pngs.append(full)

    # fallback: any png if none matched
    if not pngs:
        for root, _, files in os.walk(assets_dir):
            for f in files:
                if f.lower().endswith(".png"):
                    pngs.append(os.path.join(root, f))

    return pngs


def apply_blackout(bgr, strength=0.55):
    """
    Simple blackout rectangle occlusion.
    strength controls area size.
    """
    out = bgr.copy()
    H, W = out.shape[:2]

    strength = float(np.clip(strength, 0.15, 0.90))
    rw = int(W * (0.35 + 0.45 * strength))
    rh = int(H * (0.20 + 0.35 * strength))

    cx = int(W * np.random.uniform(0.35, 0.65))
    cy = int(H * np.random.uniform(0.35, 0.75))

    x1 = max(0, cx - rw // 2)
    y1 = max(0, cy - rh // 2)
    x2 = min(W, x1 + rw)
    y2 = min(H, y1 + rh)

    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 0), thickness=-1)
    return out


def _default_center(kind: str, W: int, H: int):
    """
    Heuristic centers for aligned faces (works well for 128x128 too).
    """
    k = kind.lower()
    if k in ("glasses", "sunglasses"):
        return (int(0.50 * W), int(0.42 * H))
    if k in ("mask", "facemask"):
        return (int(0.50 * W), int(0.66 * H))
    if k in ("scarf",):
        return (int(0.50 * W), int(0.78 * H))
    if k in ("hair", "bangs"):
        return (int(0.50 * W), int(0.18 * H))
    # generic
    return (int(0.50 * W), int(0.55 * H))


def apply_overlay_kind(
    bgr,
    assets_dir: str,
    kind: str,
    angle_deg=None,
    scale=None,
    alpha=None,
    center_xy=None,
):
    """
    Applies a PNG overlay (RGBA) chosen from assets_dir based on 'kind'.
    """
    H, W = bgr.shape[:2]
    pngs = _find_pngs_for_kind(assets_dir, kind)
    if not pngs:
        return bgr

    path = random.choice(pngs)
    rgba = load_png_rgba(path)
    if rgba is None:
        return bgr

    # randomize if not provided
    if angle_deg is None:
        angle_deg = float(np.random.uniform(-12, 12))
    if scale is None:
        # tuned for aligned face crops
        k = kind.lower()
        if k in ("glasses", "sunglasses"):
            scale = float(np.random.uniform(0.55, 0.85))
        elif k in ("mask", "facemask"):
            scale = float(np.random.uniform(0.75, 1.05))
        elif k in ("scarf",):
            scale = float(np.random.uniform(0.85, 1.20))
        elif k in ("hair", "bangs"):
            scale = float(np.random.uniform(0.75, 1.15))
        else:
            scale = float(np.random.uniform(0.70, 1.10))
    if alpha is None:
        alpha = float(np.random.uniform(0.70, 1.00))
    if center_xy is None:
        center_xy = _default_center(kind, W, H)

    rgba2 = rotate_scale_rgba(rgba, angle_deg=angle_deg, scale=scale)
    out = overlay_rgba(bgr, rgba2, center_xy=center_xy, alpha_scale=alpha)
    return out


def apply_occlusion(bgr, assets_dir: str, occlusion: str):
    """
    Unified entry point used by weakness_detection + dataset_builder.
    """
    occ = str(occlusion).lower().strip()

    if occ in ("none", "", "clean"):
        return bgr

    if occ in ("blackout", "block", "rectangle"):
        return apply_blackout(bgr)

    # all other occlusions treated as overlays
    return apply_overlay_kind(bgr, assets_dir, occ)
