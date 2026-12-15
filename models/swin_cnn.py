"""SwinCNN: Swin Transformer features guided by a patch-wise CNN class map.

Note: the attribute names (swin_base_model, cnn_model, out_conv, classifier,
tanh, tanh_2) are kept unchanged so that checkpoints trained with the original
code load without any key remapping.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cnn import CNNFeatureExtractor
from models.swin import SwinTransformer


class SwinCNN(nn.Module):
    def __init__(self, num_classes=200, top_k=50, pretrained=True):
        super().__init__()
        self.swin_base_model = SwinTransformer(pretrained=pretrained)
        self.cnn_model = CNNFeatureExtractor(num_classes=num_classes)
        self.out_conv = nn.Conv2d(1536, 1536, kernel_size=3, stride=2)
        self.classifier = nn.Linear(1536, num_classes)
        self.tanh = nn.Tanh()
        self.tanh_2 = nn.Tanh()
        self.top_k = top_k

    def forward(self, image):
        """Return (main logits, CNN logits, Swin spatial map, CNN spatial map).

        Both heads return raw logits, so they go straight into nn.CrossEntropyLoss.
        """
        # Swin branch: (B, 12, 12, 1536) -> (B, 1536, 12, 12)
        swin_feature_maps = self.swin_base_model(image).permute(0, 3, 1, 2)

        # CNN branch: per-patch class score maps (B, 200, 12, 12)
        cnn_feature_maps = self.cnn_model(image)

        # Auxiliary CNN head: the globally pooled class maps are its logits
        cnn_logits = F.adaptive_avg_pool2d(cnn_feature_maps, (1, 1)).flatten(1)

        # Keep the class maps of the top-k most confident classes
        # (softmax keeps the order, so ranking the logits picks the same classes)
        _, topk_indices = torch.topk(cnn_logits, k=self.top_k, dim=1)
        batch_indices = torch.arange(cnn_feature_maps.shape[0], device=image.device).unsqueeze(1)
        topk_feature_maps = cnn_feature_maps[batch_indices, topk_indices]  # (B, k, 12, 12)

        # Channel-averaged spatial maps, squashed with tanh
        average_swin_feature_maps = self.tanh_2(torch.mean(swin_feature_maps, dim=1))  # (B, 12, 12)
        average_cnn_feature_maps = self.tanh(torch.mean(topk_feature_maps, dim=1))     # (B, 12, 12)

        # Fusion by addition, the CNN map is broadcast over all 1536 Swin channels
        selected_features = swin_feature_maps + average_cnn_feature_maps.unsqueeze(1)
        selected_features = self.out_conv(selected_features)  # (B, 1536, 5, 5)

        output = F.adaptive_avg_pool2d(selected_features, (1, 1))
        logits = torch.flatten(output, 1)
        prediction = self.classifier(logits)

        return prediction, cnn_logits, average_swin_feature_maps, average_cnn_feature_maps
