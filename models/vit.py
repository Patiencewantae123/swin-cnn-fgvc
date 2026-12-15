"""Vision Transformer backbone for the ablation study (patch tokens as a feature map)."""

import timm
import torch.nn as nn

# ViT-B/16 pretrained on ImageNet-21k, fine-tuned on ImageNet-1k, 384x384 input:
# 24 x 24 patch tokens with 768 channels.
VIT_MODELS = {
    "vit_b": "vit_base_patch16_384.augreg_in21k_ft_in1k",
}


class ViTFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True, name=VIT_MODELS["vit_b"]):
        super().__init__()
        self.model = timm.create_model(name, pretrained=pretrained, num_classes=0)

    def forward(self, x):
        tokens = self.model.forward_features(x)            # (B, prefix + H*W, C), normalized
        tokens = tokens[:, self.model.num_prefix_tokens:]   # drop the class token
        stride = self.model.patch_embed.patch_size[0]
        h, w = x.shape[2] // stride, x.shape[3] // stride
        return tokens.transpose(1, 2).reshape(x.shape[0], -1, h, w)  # (B, C, 24, 24)


class ViT(nn.Module):
    """Returns the patch tokens of the last block as (B, C, H, W)."""

    def __init__(self, pretrained=True, name=VIT_MODELS["vit_b"]):
        super().__init__()
        self.features = ViTFeatureExtractor(pretrained=pretrained, name=name)
        self.out_channels = self.features.model.num_features
        self.stride = self.features.model.patch_embed.patch_size[0]

    def forward(self, x):
        return self.features(x)
