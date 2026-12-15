"""Swin Transformer backbone (feature map output, no classifier head)."""

import timm
import torch.nn as nn

SWIN_NAME = "swin_large_patch4_window12_384.ms_in22k_ft_in1k"


class SwinTransformerFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        # Swin-L pretrained on ImageNet-22k, fine-tuned on ImageNet-1k, 384x384 input
        self.model = timm.create_model(SWIN_NAME, pretrained=pretrained)
        # Remove the classification head so the final stage feature map is returned
        self.model.head = nn.Identity()

    def forward(self, x):
        return self.model(x)  # (B, 12, 12, 1536), channels last


class SwinTransformer(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.features = SwinTransformerFeatureExtractor(pretrained=pretrained)

    def forward(self, x):
        return self.features(x)
