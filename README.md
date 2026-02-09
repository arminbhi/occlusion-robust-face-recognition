# ArcFace Robust Evolution (ResNet100, 128×128)

This repository implements an *error-driven synthetic occlusion* workflow to improve ArcFace robustness under common face occlusions (mask, glasses, hair, scarf, and blackout-style regions).

## Installation
```bash
pip install -r requirements.txt
```

**ONNX Runtime note (InsightFace):**
- If you use a GPU: `pip install onnxruntime-gpu`
- CPU-only: `pip install onnxruntime`

## Dataset layout
Place identities under `data/raw/`:
```
data/raw/
  person_01/
    1.jpg
    2.jpg
  person_02/
    a.jpg
```

## Data note (CASIA-WebFace subset)
Experiments in the accompanying manuscript were conducted on a **selected subset** of the **cropped CASIA-WebFace** dataset 
(Kaggle mirror:  https://www.kaggle.com/datasets/debarghamitraroy/casia-webface ).  
**Not all identities/images from the full dataset were used**, so reported results may not represent performance on the entire CASIA-WebFace corpus.


## Run the evolution loop
```bash
python main_evolve.py
```

## Recognition (optional)
Build a face database:
```bash
python recognize_robust.py --build_db --ckpt checkpoints/arcface_round_7.pth
```

Identify a query image:
```bash
python recognize_robust.py --img path/to/test.jpg --ckpt checkpoints/arcface_round_7.pth
```

## Practical note
With very small datasets, training from scratch may overfit quickly. Prefer fine-tuning from a base checkpoint when possible.
