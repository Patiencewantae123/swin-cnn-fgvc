"""SwinCNN: backbone features guided by a patch-wise CNN class map.

The backbone is Swin-L by default. Swin-B and ViT-B/16 are available, and the patch-wise
module and the fusion convolution can be switched off, for the ablation study.

Note: the attribute names (swin_base_model, cnn_model, out_conv, classifier, tanh, tanh_2)
are kept unchanged so that checkpoints trained with the original code load without any key
remapping. swin_base_model holds whichever backbone is selected.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cnn import CNNFeatureExtractor
from models.swin import SWIN_MODELS, SwinTransformer
from models.vit import VIT_MODELS, ViT

# backbone key -> (wrapper class, timm model name)
BACKBONES = {
    **{key: (SwinTransformer, name) for key, name in SWIN_MODELS.items()},
    **{key: (ViT, name) for key, name in VIT_MODELS.items()},
}


def build_backbone(key, pretrained=True):
    cls, timm_name = BACKBONES[key]
    return cls(pretrained=pretrained, name=timm_name)


class SwinCNN(nn.Module):
    def __init__(self, num_classes=200, top_k=50, pretrained=True, backbone="swin_l",
                 use_patch_module=True, use_fusion_conv=True):
        super().__init__()
        self.swin_base_model = build_backbone(backbone, pretrained=pretrained)
        channels = self.swin_base_model.out_channels
        # The CNN patch size equals the backbone stride, so both branches give the same grid
        self.cnn_model = (CNNFeatureExtractor(num_classes=num_classes, patch_size=self.swin_base_model.stride)
                          if use_patch_module else None)
        self.out_conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2) if use_fusion_conv else None
        self.classifier = nn.Linear(channels, num_classes)
        self.tanh = nn.Tanh()
        self.tanh_2 = nn.Tanh()
        self.top_k = min(top_k, num_classes)

    def forward(self, image):
        """Return (main logits, CNN logits, backbone spatial map, CNN spatial map).

        Both heads return raw logits, so they go straight into nn.CrossEntropyLoss.
        Without the patch-wise module the last three are None.
        """
        # Backbone feature map (B, C, H, W): (B, 1536, 12, 12) for Swin-L
        swin_feature_maps = self.swin_base_model(image)
        fused = swin_feature_maps
        cnn_logits = average_swin_feature_maps = average_cnn_feature_maps = None

        if self.cnn_model is not None:
            # CNN branch: per-patch class score maps (B, num_classes, H, W)
            cnn_feature_maps = self.cnn_model(image)

            # Auxiliary CNN head: the globally pooled class maps are its logits
            cnn_logits = F.adaptive_avg_pool2d(cnn_feature_maps, (1, 1)).flatten(1)

            # Keep the class maps of the top-k most confident classes
            # (softmax keeps the order, so ranking the logits picks the same classes)
            _, topk_indices = torch.topk(cnn_logits, k=self.top_k, dim=1)
            batch_indices = torch.arange(cnn_feature_maps.shape[0], device=image.device).unsqueeze(1)
            topk_feature_maps = cnn_feature_maps[batch_indices, topk_indices]  # (B, k, H, W)

            # Channel-averaged spatial maps, squashed with tanh
            average_swin_feature_maps = self.tanh_2(torch.mean(swin_feature_maps, dim=1))  # (B, H, W)
            average_cnn_feature_maps = self.tanh(torch.mean(topk_feature_maps, dim=1))     # (B, H, W)

            # Fusion by addition, the CNN map is broadcast over all backbone channels
            fused = swin_feature_maps + average_cnn_feature_maps.unsqueeze(1)

        if self.out_conv is not None:
            fused = self.out_conv(fused)  # (B, C, 5, 5) for a 12 x 12 map

        output = F.adaptive_avg_pool2d(fused, (1, 1))
        logits = torch.flatten(output, 1)
        prediction = self.classifier(logits)

        return prediction, cnn_logits, average_swin_feature_maps, average_cnn_feature_maps
