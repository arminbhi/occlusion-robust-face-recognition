import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from arcface_model.model import ArcFaceNet
from datasets.face_dataset import FaceFolderDataset
from utils.seed import seed_all
from utils.paths import ensure_dir

def train_arcface(cfg, out_ckpt, resume=None, epochs=10):
    seed_all(cfg["project"]["seed"])
    device_str = str(cfg["project"].get("device", "cpu"))
    # Robust device selection: supports "cuda", "cuda:0", etc.
    if device_str.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(device_str)
    else:
        device = torch.device("cpu")
    input_size = cfg["project"]["input_size"]

    roots = [cfg["data"]["raw_dir"], cfg["data"]["hard_dir"]]
    ds = FaceFolderDataset(roots=roots, input_size=input_size, augment=True)
    if len(ds) == 0:
        raise RuntimeError("Dataset is empty. Put images under data/raw/<person>/...")

    num_classes = len(ds.class_to_idx)
    model = ArcFaceNet(num_classes=num_classes, input_size=input_size).to(device)

    if resume and os.path.exists(resume):
        sd = torch.load(resume, map_location=device)
        state = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
        model.load_state_dict(state, strict=False)

    loader = DataLoader(
        ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=str(device).startswith("cuda"),
        drop_last=True,
    )

    opt = torch.optim.SGD(
        model.parameters(),
        lr=cfg["training"]["lr"],
        momentum=cfg["training"]["momentum"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    use_amp = bool(cfg["training"].get("amp", False)) and str(device).startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    crit = nn.CrossEntropyLoss()

    model.train()
    for ep in range(1, epochs + 1):
        pbar = tqdm(loader, desc=f"Train {ep}/{epochs}")
        running = 0.0
        for i, (x, y) in enumerate(pbar, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                _, logits = model(x, y)
                loss = crit(logits, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            running += float(loss.item())
            pbar.set_postfix(loss=running / i)

    ensure_dir(os.path.dirname(out_ckpt))
    torch.save({"model": model.state_dict(), "num_classes": num_classes}, out_ckpt)
    return out_ckpt
