"""Evaluate a trained checkpoint on the test split of the dataset it was trained on.

Examples:
    python evaluate.py --data-root /path/to/data --checkpoint runs/cub_swin_cnn/best_model.pth

    # Table 3: precision, recall and F1 per generic bird category on CUB-200-2011
    python evaluate.py --data-root /path/to/data --checkpoint runs/cub_swin_cnn/best_model.pth --per-category
"""

import argparse

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import build_dataset
from models import load_checkpoint

# Generic CUB-200-2011 categories reported in Table 3 of the presentation
CUB_GROUPS = ["Flycatcher", "Gull", "Sparrow", "Tern", "Vireo", "Warbler", "Wren"]


def generic_category(class_name):
    """'037.Acadian_Flycatcher' -> 'flycatcher' (the last word of the species name)."""
    return class_name.split(".", 1)[-1].split("_")[-1].lower()


def per_category_report(preds, labels, class_names, groups):
    """Precision, recall and F1 (%) per generic category, micro-averaged over its classes.

    precision = correct predictions / test images predicted as any class of the category
    recall    = correct predictions / test images whose true class is in the category
    """
    rows = []
    for group in groups:
        ids = torch.tensor([i for i, n in enumerate(class_names) if generic_category(n) == group.lower()])
        if len(ids) == 0:
            print(f"No class name ends with '{group}', skipped")
            continue
        in_true = torch.isin(labels, ids)
        in_pred = torch.isin(preds, ids)
        correct = (in_true & (preds == labels)).sum().item()
        n_true, n_pred = in_true.sum().item(), in_pred.sum().item()
        precision = 100 * correct / n_pred if n_pred else 0.0
        recall = 100 * correct / n_true if n_true else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append((group, len(ids), n_true, precision, recall, f1))

    print(f"\n{'Category':<12}{'Classes':>8}{'Images':>8}{'Precision':>11}{'Recall':>9}{'F1':>8}")
    for group, n_cls, n_img, p, r, f1 in rows:
        print(f"{group:<12}{n_cls:>8}{n_img:>8}{p:>11.2f}{r:>9.2f}{f1:>8.2f}")
    if rows:
        mean = [sum(row[k] for row in rows) / len(rows) for k in range(2, 6)]
        print(f"{'Average':<12}{'':>8}{mean[0]:>8.0f}{mean[1]:>11.2f}{mean[2]:>9.2f}{mean[3]:>8.2f}")
        print("(Average: unweighted mean over the categories)")


def main():
    p = argparse.ArgumentParser(description="Evaluate a SwinCNN checkpoint")
    p.add_argument("--data-root", required=True, help="Folder that holds the dataset folders (see README)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--per-category", action="store_true",
                   help="Also report precision/recall/F1 per generic category (Table 3)")
    p.add_argument("--groups", nargs="+", default=CUB_GROUPS,
                   help="Generic categories for --per-category, matched to the last word of each class name")
    args = p.parse_args()

    device = torch.device(args.device)
    model, config, ckpt = load_checkpoint(args.checkpoint, device)
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}: {config}")

    dataset = build_dataset(config["dataset"], args.data_root, train=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    preds, cnn_preds, labels = [], [], []
    with torch.no_grad():
        for images, targets in tqdm(loader):
            prediction, cnn_logits, _, _ = model(images.to(device))
            preds.append(prediction.argmax(1).cpu())
            if cnn_logits is not None:
                cnn_preds.append(cnn_logits.argmax(1).cpu())
            labels.append(targets)
    preds, labels = torch.cat(preds), torch.cat(labels)

    print(f"Test accuracy (main head): {100 * (preds == labels).float().mean().item():.2f}%")
    if cnn_preds:
        cnn_preds = torch.cat(cnn_preds)
        print(f"Test accuracy (CNN head):  {100 * (cnn_preds == labels).float().mean().item():.2f}%")

    if args.per_category:
        per_category_report(preds, labels, dataset.class_names, args.groups)


if __name__ == "__main__":
    main()
