"""Evaluate a trained SwinCNN checkpoint on the CUB-200-2011 test split.

Example:
    python evaluate.py --data-root /path/to/data --checkpoint runs/swin_cnn/best_model.pth
"""

import argparse

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.cub import CUB
from models.swin_cnn import SwinCNN


def main():
    p = argparse.ArgumentParser(description="Evaluate SwinCNN on CUB-200-2011")
    p.add_argument("--data-root", required=True, help="Folder that contains CUB_200_2011/")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    device = torch.device(args.device)
    loader = DataLoader(CUB(root=args.data_root, train=False), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers)

    # pretrained=False because all weights come from the checkpoint
    model = SwinCNN(pretrained=False).to(device)
    # weights_only=False: checkpoints saved by the earlier train.py hold numpy floats in the
    # optimizer state, which torch>=2.6 refuses to load by default. Only load files you trust.
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    correct_1, correct_2, total = 0, 0, 0
    with torch.no_grad():
        for images, labels in tqdm(loader):
            images, labels = images.to(device), labels.to(device)
            prediction, cnn_logits, _, _ = model(images)
            total += labels.size(0)
            correct_1 += (prediction.argmax(1) == labels).sum().item()
            correct_2 += (cnn_logits.argmax(1) == labels).sum().item()

    print(f"Test accuracy (main head): {100 * correct_1 / total:.2f}%")
    print(f"Test accuracy (CNN head):  {100 * correct_2 / total:.2f}%")


if __name__ == "__main__":
    main()
