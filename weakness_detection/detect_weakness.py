import os
import cv2
import json
import numpy as np
import torch
from tqdm import tqdm

from arcface_model.model import ArcFaceNet
from alignment.aligner import FaceAligner
from utils.emb_utils import cosine
try:
    from occlusion_engine.occluders import apply_occlusion
except ImportError:
    from occlusion_engine.occluders import apply_overlay_kind as apply_occlusion


def _load_model(ckpt_path, num_classes, device, input_size=128):
    model = ArcFaceNet(num_classes=num_classes, input_size=input_size).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    state = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    model.load_state_dict(state, strict=False)
    model.eval()
    return model

@torch.no_grad()
def _embed(model, bgr, device):
    rgb = bgr[:, :, ::-1].astype("float32") / 255.0
    x = torch.tensor(np.transpose(rgb, (2,0,1))).unsqueeze(0).to(device)
    emb = model(x)
    return emb[0].detach().cpu().numpy()

def detect_weakness(raw_dir, assets_dir, ckpt_path, occlusions, device="cuda", input_size=128, out_json="weakness.json"):
    ids = sorted([d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))])
    if not ids:
        raise RuntimeError(f"No identities found in {raw_dir}")

    model = _load_model(ckpt_path, num_classes=len(ids), device=device, input_size=input_size)
    aligner = FaceAligner(input_size=input_size)

    results = {}
    for person in tqdm(ids, desc="Weakness detection"):
        folder = os.path.join(raw_dir, person)
        imgs = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp"))]
        if not imgs:
            continue

        base_embs = []
        for p in imgs:
            bgr = cv2.imread(p)
            if bgr is None:
                continue
            bgr = aligner.align(bgr)
            base_embs.append(_embed(model, bgr, device))
        if not base_embs:
            continue
        base = np.mean(base_embs, axis=0)

        scores = {}
        for occ in occlusions:
            sims = []
            for p in imgs:
                bgr = cv2.imread(p)
                if bgr is None:
                    continue
                bgr = aligner.align(bgr)
                occ_bgr = apply_occlusion(bgr, assets_dir, occ)
                sims.append(cosine(base, _embed(model, occ_bgr, device)))
            scores[occ] = float(np.mean(sims)) if sims else 0.0

        worst = min(scores, key=lambda k: scores[k])
        results[person] = {"worst": worst, "scores": scores, "worst_sim": scores[worst]}

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results
