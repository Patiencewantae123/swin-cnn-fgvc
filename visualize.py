"""Patch-wise feature maps and Grad-CAM for trained checkpoints (Figs. 5 and 6 of the presentation).

Each image is resized and center-cropped like the test set. Grad-CAM uses the backbone feature
map and the predicted class. The patch-wise feature map is the averaged top-k CNN map, with the
strongest cell boxed in red.

Examples:
    # Fig. 5: input, patch-wise feature map and Grad-CAM of one model
    python visualize.py --checkpoints runs/cub_swin_cnn/best_model.pth --images a.jpg b.jpg c.jpg --output fig5.png

    # Fig. 6: Grad-CAM of the backbone-only baseline and of SwinCNN on the same images
    python visualize.py --checkpoints runs/cub_swin_only/best_model.pth runs/cub_swin_cnn/best_model.pth \
        --names Baseline Proposed --no-patch-maps --images a.jpg b.jpg c.jpg --output fig6.png
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from datasets.common import build_transform  # noqa: E402
from models import load_checkpoint  # noqa: E402


def grad_cam(model, image):
    """Return (Grad-CAM in [0, 1] at input size, patch-wise map or None) for one image (1, 3, H, W)."""
    store = {}
    handle = model.swin_base_model.register_forward_hook(lambda m, inp, out: store.__setitem__("feat", out))
    try:
        prediction, _, _, cnn_map = model(image)
    finally:
        handle.remove()

    feat = store["feat"]                                   # (1, C, h, w) backbone feature map
    score = prediction[0, prediction[0].argmax()]
    grad, = torch.autograd.grad(score, feat)
    weights = grad.mean(dim=(2, 3), keepdim=True)          # channel weights from pooled gradients
    cam = F.relu((weights * feat).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    patch_map = None if cnn_map is None else cnn_map[0].detach().cpu().numpy()
    return cam.detach().cpu().numpy(), patch_map


def main():
    p = argparse.ArgumentParser(description="Patch-wise feature maps and Grad-CAM")
    p.add_argument("--checkpoints", nargs="+", required=True, help="One row group per checkpoint")
    p.add_argument("--names", nargs="+", help="Row label per checkpoint (default: Model 1, Model 2, ...)")
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--output", default="gradcam.png")
    p.add_argument("--no-patch-maps", action="store_true", help="Only show Grad-CAM rows")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    names = args.names or [f"Model {i + 1}" for i in range(len(args.checkpoints))]
    if len(names) != len(args.checkpoints):
        p.error("--names needs one name per checkpoint")

    device = torch.device(args.device)
    to_input = build_transform(train=False)
    to_display = build_transform(train=False, normalize=False)
    pil_images = [Image.open(path).convert("RGB") for path in args.images]
    inputs = [to_input(im).unsqueeze(0).to(device) for im in pil_images]
    displays = [to_display(im).permute(1, 2, 0).numpy() for im in pil_images]

    rows = [("Input image", [("image", d) for d in displays])]
    for ckpt_path, name in zip(args.checkpoints, names):
        model, _, _ = load_checkpoint(ckpt_path, device)
        results = [grad_cam(model, x) for x in inputs]
        if not args.no_patch_maps and results[0][1] is not None:
            rows.append((f"{name}: patch-wise feature map", [("patch", pm) for _, pm in results]))
        rows.append((f"{name}: Grad-CAM", [("cam", (d, cam)) for d, (cam, _) in zip(displays, results)]))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fig, axes = plt.subplots(len(rows), len(inputs), figsize=(2.6 * len(inputs), 2.9 * len(rows)), squeeze=False)
    for r, (title, cells) in enumerate(rows):
        for c, (kind, data) in enumerate(cells):
            ax = axes[r, c]
            ax.axis("off")
            if kind == "image":
                ax.imshow(data)
            elif kind == "patch":
                ax.imshow(data, cmap="viridis")
                y, x = np.unravel_index(np.argmax(data), data.shape)
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2))
            else:
                img, cam = data
                ax.imshow(img)
                ax.imshow(cam, cmap="jet", alpha=0.5)
        axes[r, 0].set_title(title, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
