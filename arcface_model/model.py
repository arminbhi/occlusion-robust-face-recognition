import torch.nn as nn
from .backbone_resnet100 import Backbone
from .arcface_head import ArcMarginProduct

class ArcFaceNet(nn.Module):
    def __init__(self, num_classes, input_size=128):
        super().__init__()
        self.backbone = Backbone(input_size=input_size)
        self.head = ArcMarginProduct(in_features=512, out_features=num_classes, s=64.0, m=0.5)

    def forward(self, x, labels=None):
        emb = self.backbone(x)
        if labels is None:
            return emb
        logits = self.head(emb, labels)
        return emb, logits
