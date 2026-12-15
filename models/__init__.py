"""Model building and checkpoint loading shared by train.py, evaluate.py and visualize.py."""

import torch

from models.swin_cnn import BACKBONES, SwinCNN

# Settings for checkpoints saved before train.py stored its config: CUB, Swin-L, full model.
DEFAULT_CONFIG = {
    "dataset": "cub",
    "num_classes": 200,
    "backbone": "swin_l",
    "top_k": 50,
    "use_patch_module": True,
    "use_fusion_conv": True,
}


def build_model(config, pretrained=True):
    return SwinCNN(num_classes=config["num_classes"], top_k=config["top_k"], pretrained=pretrained,
                   backbone=config["backbone"], use_patch_module=config["use_patch_module"],
                   use_fusion_conv=config["use_fusion_conv"])


def load_checkpoint(path, device):
    """Rebuild the model a checkpoint was trained with and load its weights.

    Returns (model in eval mode, config, raw checkpoint dict).
    """
    # weights_only=False: checkpoints saved by the earlier train.py hold numpy floats in the
    # optimizer state, which torch>=2.6 refuses to load by default. Only load files you trust.
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config = {**DEFAULT_CONFIG, **ckpt.get("config", {})}
    model = build_model(config, pretrained=False).to(device)  # all weights come from the checkpoint
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, config, ckpt


__all__ = ["BACKBONES", "DEFAULT_CONFIG", "SwinCNN", "build_model", "load_checkpoint"]
