"""Lightweight patch-wise CNN branch.

A 32x32 convolution with stride 32 splits a 384x384 image into a 12x12 grid of
non-overlapping patches. Each of the 200 output channels is tied to one CUB-200
class, so the output can be read as a per-patch class score map.
"""

import torch.nn as nn


class CNNFeatureExtractor(nn.Module):
    def __init__(self, num_classes=200):
        super().__init__()
        self.conv1 = nn.Conv2d(3, num_classes, kernel_size=32, stride=32)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(num_classes, num_classes, kernel_size=1)

    def forward(self, x):
        x = self.conv1(x)   # (B, 200, 12, 12) for a 384x384 input
        x = self.relu(x)
        x = self.conv2(x)   # (B, 200, 12, 12)
        return x
