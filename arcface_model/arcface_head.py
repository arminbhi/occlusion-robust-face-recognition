import torch
import torch.nn as nn
import torch.nn.functional as F

class ArcMarginProduct(nn.Module):
    """ArcFace head (logits with additive angular margin for GT class)."""

    def __init__(self, in_features=512, out_features=10, s=64.0, m=0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s = float(s)
        self.m = float(m)

    def forward(self, embeddings, labels):
        emb = F.normalize(embeddings)
        W = F.normalize(self.weight)
        cosine = F.linear(emb, W).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        theta = torch.acos(cosine)
        target = torch.cos(theta + self.m)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)

        logits = one_hot * target + (1.0 - one_hot) * cosine
        return logits * self.s
