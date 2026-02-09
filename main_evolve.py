import os
import yaml
from utils.paths import ensure_dir
from scripts.train import train_arcface
from evolution.evolve_round import run_round

def main():
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ckpt_dir = ensure_dir(cfg["checkpoints"]["dir"])
    base_ckpt = os.path.join(ckpt_dir, "arcface_base.pth")

    if not os.path.exists(base_ckpt):
        print("==> Training base model...")
        train_arcface(cfg, out_ckpt=base_ckpt, resume=None, epochs=cfg["training"]["base_epochs"])
    else:
        print("==> Base checkpoint exists:", base_ckpt)

    prev = base_ckpt
    rounds = int(cfg["project"]["rounds"])
    for r in range(1, rounds + 1):
        out_ckpt = os.path.join(ckpt_dir, f"arcface_round_{r}.pth")
        print(f"\n===== ROUND {r}/{rounds} =====")
        run_round(cfg, round_idx=r, ckpt_in=prev, ckpt_out=out_ckpt)
        prev = out_ckpt

    print("\n✅ Done. Final model:", prev)

if __name__ == "__main__":
    main()
