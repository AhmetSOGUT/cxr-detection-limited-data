"""CBAM and SimAM blocks, registered with Ultralytics at import time.

Ultralytics resolves module names in model YAML files through the globals of
``ultralytics.nn.tasks``. Importing this module adds ``SimAM`` and ``CBAMBlock``
there (and to ``ultralytics.nn.modules.conv``, so that checkpoints saved by the
original Colab notebooks, which patched that file, can still be unpickled).
Nothing inside the installed package is modified.
"""

import torch
import torch.nn as nn


class SimAM(nn.Module):
    """Parameter-free attention (Yang et al., ICML 2021)."""

    def __init__(self, e_lambda: float = 1e-4):
        super().__init__()
        self.act = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        _, _, h, w = x.shape
        n = w * h - 1
        d = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        v = d.sum(dim=[2, 3], keepdim=True) / n
        e_inv = d / (4 * (v + self.e_lambda)) + 0.5
        return x * self.act(e_inv)


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018).

    Channel attention (shared 1x1-conv MLP over avg- and max-pooled descriptors)
    followed by spatial attention (7x7 conv over channel-wise mean and max).
    Passing ``reduction=channels`` gives a one-unit bottleneck ("minimal" CBAM).
    """

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = x * self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))
        s = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], 1)
        return x * self.sigmoid(self.conv_spatial(s))


def register() -> None:
    """Make SimAM and CBAMBlock visible to the Ultralytics YAML parser."""
    import ultralytics.nn.modules.conv as conv
    import ultralytics.nn.tasks as tasks

    for cls in (SimAM, CBAMBlock):
        cls.__module__ = "ultralytics.nn.modules.conv"
        setattr(conv, cls.__name__, cls)
        setattr(tasks, cls.__name__, cls)


register()
