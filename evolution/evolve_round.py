import os
from weakness_detection.detect_weakness import detect_weakness
from evolution.adaptive_dataset_builder import build_hard_samples
from scripts.train import train_arcface

def run_round(cfg, round_idx, ckpt_in, ckpt_out):
    raw_dir = cfg["data"]["raw_dir"]
    hard_dir = cfg["data"]["hard_dir"]
    assets_dir = cfg["data"]["assets_dir"]
    occlusions = cfg["mining"]["occlusions"]
    input_size = cfg["project"]["input_size"]
    device = cfg["project"]["device"]
    ckpt_dir = cfg["checkpoints"]["dir"]

    weakness_json = os.path.join(ckpt_dir, f"weakness_round_{round_idx}.json")
    detect_weakness(
        raw_dir=raw_dir,
        assets_dir=assets_dir,
        ckpt_path=ckpt_in,
        occlusions=occlusions,
        device=device,
        input_size=input_size,
        out_json=weakness_json,
    )

    build_hard_samples(
        raw_dir=raw_dir,
        hard_dir=hard_dir,
        assets_dir=assets_dir,
        weakness_json=weakness_json,
        severe_lt=cfg["mining"]["severe_sim_lt"],
        medium_lt=cfg["mining"]["medium_sim_lt"],
        n_severe=cfg["mining"]["n_severe"],
        n_medium=cfg["mining"]["n_medium"],
        n_low=cfg["mining"]["n_low"],
        input_size=input_size,
    )

    train_arcface(cfg, out_ckpt=ckpt_out, resume=ckpt_in, epochs=cfg["training"]["round_epochs"])
