import os
import cv2
import yaml
import json
import argparse
import numpy as np
import torch

from arcface_model.model import ArcFaceNet
from alignment.aligner import FaceAligner
from utils.emb_utils import cosine

DB_FILE = "face_db.json"

def load_cfg():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_model(ckpt_path, num_classes, device, input_size=128):
    model = ArcFaceNet(num_classes=num_classes, input_size=input_size).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    state = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    model.load_state_dict(state, strict=False)
    model.eval()
    return model

@torch.no_grad()
def embed(model, bgr, device):
    rgb = bgr[:, :, ::-1].astype("float32")/255.0
    x = torch.tensor(np.transpose(rgb,(2,0,1))).unsqueeze(0).to(device)
    emb = model(x)
    return emb[0].detach().cpu().numpy()

def build_db(raw_dir, ckpt, device, input_size):
    ids = sorted([d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir,d))])
    if not ids:
        raise RuntimeError("No identities in data/raw")
    model = load_model(ckpt, num_classes=len(ids), device=device, input_size=input_size)
    aligner = FaceAligner(input_size=input_size)

    db = {}
    for person in ids:
        folder = os.path.join(raw_dir, person)
        imgs = [os.path.join(folder,f) for f in os.listdir(folder) if f.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp"))]
        embs = []
        for p in imgs:
            bgr = cv2.imread(p)
            if bgr is None:
                continue
            bgr = aligner.align(bgr)
            embs.append(embed(model, bgr, device))
        if embs:
            db[person] = np.mean(embs, axis=0).tolist()

    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(db, f)
    print("✅ Saved DB:", DB_FILE)

def recognize(img_path, ckpt, device, input_size, unknown_th=0.45):
    cfg = load_cfg()
    raw_dir = cfg["data"]["raw_dir"]
    if not os.path.exists(DB_FILE):
        build_db(raw_dir, ckpt, device, input_size)

    with open(DB_FILE, "r", encoding="utf-8") as f:
        db = json.load(f)

    model = load_model(ckpt, num_classes=max(2, len(db)), device=device, input_size=input_size)
    aligner = FaceAligner(input_size=input_size)

    bgr = cv2.imread(img_path)
    if bgr is None:
        raise RuntimeError("Cannot read image")
    bgr = aligner.align(bgr)
    q = embed(model, bgr, device)

    best_name, best_score = "Unknown", -1.0
    for name, vec in db.items():
        score = cosine(q, np.array(vec, dtype=np.float32))
        if score > best_score:
            best_score = score
            best_name = name

    if best_score < unknown_th:
        best_name = "Unknown"
    print(f"🎯 Identity: {best_name} | similarity: {best_score:.4f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint path, e.g. checkpoints/arcface_round_7.pth")
    ap.add_argument("--build_db", action="store_true")
    ap.add_argument("--img", default=None)
    args = ap.parse_args()

    cfg = load_cfg()
    device = cfg["project"]["device"]
    input_size = cfg["project"]["input_size"]

    if args.build_db:
        build_db(cfg["data"]["raw_dir"], args.ckpt, device, input_size)
    if args.img:
        recognize(args.img, args.ckpt, device, input_size, unknown_th=cfg["mining"]["unknown_threshold"])
