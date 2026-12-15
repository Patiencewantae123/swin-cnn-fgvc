"""Swin Transformer backbone (feature map output, no classifier head)."""

import timm
import torch.nn as nn

# Pretrained on ImageNet-22k, fine-tuned on ImageNet-1k, 384x384 input
SWIN_MODELS = {
    "swin_l": "swin_large_patch4_window12_384.ms_in22k_ft_in1k",  # 1536 channels (default)
    "swin_b": "swin_base_patch4_window12_384.ms_in22k_ft_in1k",   # 1024 channels
}
SWIN_NAME = SWIN_MODELS["swin_l"]


class SwinTransformerFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True, name=SWIN_NAME):
        super().__init__()
        self.model = timm.create_model(name, pretrained=pretrained)
        # Remove the classification head so the final stage feature map is returned
        self.model.head = nn.Identity()

    def forward(self, x):
        return self.model(x)  # (B, 12, 12, C), channels last


class SwinTransformer(nn.Module):
    """Returns the last-stage feature map as (B, C, H, W)."""

    stride = 32  # total downsampling of the last stage

    def __init__(self, pretrained=True, name=SWIN_NAME):
        super().__init__()
        self.features = SwinTransformerFeatureExtractor(pretrained=pretrained, name=name)
        self.out_channels = self.features.model.num_features

    def forward(self, x):
        return self.features(x).permute(0, 3, 1, 2)  # (B, C, 12, 12)
