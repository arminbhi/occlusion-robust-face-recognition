import torch
import torch.nn as nn
import torch.nn.functional as F

class SEModule(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, 1, bias=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        w = self.avg(x)
        w = self.relu(self.fc1(w))
        w = self.sig(self.fc2(w))
        return x * w


class BottleneckIRSE(nn.Module):
    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        if in_ch == out_ch:
            self.short = nn.MaxPool2d(1, stride)
        else:
            self.short = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self.res = nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.PReLU(out_ch),
            nn.Conv2d(out_ch, out_ch, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            SEModule(out_ch),
        )

    def forward(self, x):
        return self.res(x) + self.short(x)


class Backbone(nn.Module):
    def __init__(self, input_size=128, drop_ratio=0.4):
        super().__init__()
        self.input_size = input_size

        # ******** STEM ********
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )

        # ******** BODY (ResNet100 blocks) ********
        self.body = nn.Sequential(
            self._make_layer(64, 64, 3, stride=1),
            self._make_layer(64, 128, 13, stride=2),
            self._make_layer(128, 256, 30, stride=2),
            self._make_layer(256, 512, 3, stride=2),
        )

        # ******** HEAD (Dynamic) ********
        self.post_bn = nn.BatchNorm2d(512)
        self.dropout = nn.Dropout(drop_ratio)
        self.flatten = nn.Flatten()

        # Lazily initialize the FC layer to infer input dimensionality.
        self.fc = None
        self.out_bn = nn.BatchNorm1d(512)

    def _make_layer(self, in_ch, out_ch, n, stride):
        layers = [BottleneckIRSE(in_ch, out_ch, stride)]
        for _ in range(n - 1):
            layers.append(BottleneckIRSE(out_ch, out_ch, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        # STEM
        x = self.stem(x)

        # BODY
        x = self.body(x)

        # HEAD
        x = self.post_bn(x)
        x = self.dropout(x)
        x = self.flatten(x)

        # ****** Dynamic FC Layer ******
        if self.fc is None:
            in_features = x.shape[1]
            self.fc = nn.Linear(in_features, 512).to(x.device)

        x = self.fc(x)
        x = self.out_bn(x)

        # L2 Normalize
        return F.normalize(x, p=2, dim=1)
