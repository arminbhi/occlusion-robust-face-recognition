import numpy as np

def l2norm(x: np.ndarray, eps: float = 1e-12):
    n = np.linalg.norm(x) + eps
    return x / n

def cosine(a: np.ndarray, b: np.ndarray):
    a = l2norm(a)
    b = l2norm(b)
    return float(np.dot(a, b))
