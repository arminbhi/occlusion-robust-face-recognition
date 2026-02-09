import cv2
import numpy as np

def load_png_rgba(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.shape[2] == 3:
        a = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
        img = np.concatenate([img, a], axis=2)
    return img

def rotate_scale_rgba(rgba, angle_deg=0.0, scale=1.0):
    h, w = rgba.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle_deg, scale)
    return cv2.warpAffine(rgba, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)

def overlay_rgba(bgr, rgba, center_xy, alpha_scale=1.0):
    if rgba is None:
        return bgr
    out = bgr.copy()
    H, W = out.shape[:2]
    h, w = rgba.shape[:2]
    cx, cy = center_xy
    x1 = int(cx - w/2); y1 = int(cy - h/2)
    x2 = x1 + w; y2 = y1 + h

    ox1 = max(0, x1); oy1 = max(0, y1)
    ox2 = min(W, x2); oy2 = min(H, y2)
    if ox1 >= ox2 or oy1 >= oy2:
        return out

    rx1 = ox1 - x1; ry1 = oy1 - y1
    rx2 = rx1 + (ox2 - ox1); ry2 = ry1 + (oy2 - oy1)

    patch = rgba[ry1:ry2, rx1:rx2]
    rgb = patch[:, :, :3].astype(np.float32)
    a = (patch[:, :, 3:4].astype(np.float32) / 255.0) * float(alpha_scale)

    base = out[oy1:oy2, ox1:ox2].astype(np.float32)
    out[oy1:oy2, ox1:ox2] = (base * (1 - a) + rgb * a).astype(np.uint8)
    return out
