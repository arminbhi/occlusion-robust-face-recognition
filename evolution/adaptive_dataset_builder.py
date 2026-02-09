import os
import cv2
import json
import time
from tqdm import tqdm

from alignment.aligner import FaceAligner
from occlusion_engine.occluders import apply_occlusion
from evolution.metrics import weakness_level
from utils.paths import ensure_dir

def build_hard_samples(raw_dir, hard_dir, assets_dir, weakness_json,
                      severe_lt=0.40, medium_lt=0.70,
                      n_severe=40, n_medium=30, n_low=25,
                      input_size=128):
    ensure_dir(hard_dir)
    with open(weakness_json, "r", encoding="utf-8") as f:
        wk = json.load(f)

    aligner = FaceAligner(input_size=input_size)

    for person, info in tqdm(wk.items(), desc="Generating hard samples"):
        worst = info["worst"]
        sim = float(info.get("worst_sim", 0.0))
        lvl = weakness_level(sim, severe_lt=severe_lt, medium_lt=medium_lt)
        n = n_severe if lvl == "severe" else (n_medium if lvl == "medium" else n_low)

        src = os.path.join(raw_dir, person)
        imgs = [os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp"))]
        if not imgs:
            continue

        out_dir = os.path.join(hard_dir, person)
        ensure_dir(out_dir)

        for i in range(n):
            p = imgs[i % len(imgs)]
            bgr = cv2.imread(p)
            if bgr is None:
                continue
            bgr = aligner.align(bgr)
            occ_bgr = apply_occlusion(bgr, assets_dir, worst)
            out_path = os.path.join(out_dir, f"{worst}_{int(time.time()*1000)}_{i}.jpg")
            cv2.imwrite(out_path, occ_bgr)
    return True
