"""Train SwinCNN, or one of its ablation variants, on a fine-grained dataset.

Examples:
    # SwinCNN with Swin-L on CUB-200-2011
    python train.py --data-root /path/to/data --output-dir runs/cub_swin_cnn

    # Other datasets: nabirds, dogs, flowers
    python train.py --data-root /path/to/data --dataset dogs --output-dir runs/dogs_swin_cnn

    # Ablation (Tables 4 and 5): backbone only, and patch module with addition but no fusion conv
    python train.py --data-root /path/to/data --no-patch-module --no-fusion-conv --output-dir runs/cub_swin_only
    python train.py --data-root /path/to/data --no-fusion-conv --output-dir runs/cub_swin_add
    python train.py --data-root /path/to/data --backbone vit_b --output-dir runs/cub_vit_cnn
"""

import argparse
import csv
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import DATASETS, build_dataset
from models import BACKBONES, build_model


def parse_args():
    p = argparse.ArgumentParser(description="Train SwinCNN on a fine-grained dataset")
    p.add_argument("--data-root", required=True, help="Folder that holds the dataset folders (see README)")
    p.add_argument("--dataset", default="cub", choices=sorted(DATASETS))
    p.add_argument("--backbone", default="swin_l", choices=sorted(BACKBONES))
    p.add_argument("--no-patch-module", action="store_true", help="Ablation: drop the patch-wise CNN branch")
    p.add_argument("--no-fusion-conv", action="store_true", help="Ablation: drop the 3x3 conv of the fusion block")
    p.add_argument("--top-k", type=int, default=50, help="Number of class maps averaged into the patch-wise map")
    p.add_argument("--output-dir", default="runs/swin_cnn", help="Where logs and checkpoints are saved")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accum-steps", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_decay_with_warmup(initial_lr, max_epochs, steps_per_epoch, warmup_epochs=5):
    """Learning rate for every optimizer step: linear warmup, then cosine decay to 0."""
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch
    lrs = np.zeros(total_steps)
    for step in range(total_steps):
        if step < warmup_steps:
            lrs[step] = initial_lr * (step + 1) / warmup_steps
        else:
            lrs[step] = initial_lr * 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps)))
    return lrs


def compute_loss(outputs, labels, ce, mse):
    prediction, cnn_logits, swin_map, cnn_map = outputs
    loss = ce(prediction, labels)                # main classifier
    if cnn_logits is not None:
        loss = loss + ce(cnn_logits, labels)     # auxiliary CNN classifier
        loss = loss + mse(cnn_map, swin_map)     # CNN map vs backbone map alignment
    return loss


def count_correct(logits, labels):
    return 0 if logits is None else (logits.argmax(1) == labels).sum().item()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"Device: {device}")

    train_dataset = build_dataset(args.dataset, args.data_root, train=True)
    test_dataset = build_dataset(args.dataset, args.data_root, train=False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    print(f"Dataset: {args.dataset}, {train_dataset.num_classes} classes")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Stored in the checkpoint so evaluate.py and visualize.py rebuild the same model
    config = {
        "dataset": args.dataset,
        "num_classes": train_dataset.num_classes,
        "backbone": args.backbone,
        "top_k": args.top_k,
        "use_patch_module": not args.no_patch_module,
        "use_fusion_conv": not args.no_fusion_conv,
    }
    print(f"Model: {config}")
    model = build_model(config).to(device)
    has_cnn_head = config["use_patch_module"]

    criterion = nn.CrossEntropyLoss().to(device)
    criterion_2 = nn.MSELoss().to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-8)

    A = args.accum_steps
    total_batches = len(train_loader)
    steps_per_epoch = math.ceil(total_batches / A)  # optimizer steps, not batches
    lr_schedule = cosine_decay_with_warmup(args.lr, args.epochs, steps_per_epoch, args.warmup_epochs)
    global_step = 0

    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, "training_log.csv")
    ckpt_path = os.path.join(args.output_dir, "best_model.pth")
    best_val_acc = float("-inf")

    def fmt(acc):
        return f"{acc:.2f}%" if acc is not None else "n/a"

    with open(log_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train Loss", "Train Acc (main)", "Train Acc (CNN)",
                         "Val Loss", "Val Acc (main)", "Val Acc (CNN)"])

        for epoch in range(args.epochs):
            # ---------------- Training ----------------
            model.train()
            running_loss, correct_1, correct_2, total = 0.0, 0, 0, 0
            optimizer.zero_grad()
            for i, (images, labels) in tqdm(enumerate(train_loader), total=total_batches):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = compute_loss(outputs, labels, criterion, criterion_2)

                # Gradient accumulation: gradients of A batches add up before one optimizer
                # step. The last group of an epoch can hold fewer than A batches.
                group_size = min(A, total_batches - (i // A) * A)
                (loss / group_size).backward()

                if (i + 1) % A == 0 or (i + 1) == total_batches:
                    for g in optimizer.param_groups:
                        g["lr"] = float(lr_schedule[global_step])  # plain float keeps checkpoints loadable
                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1

                running_loss += loss.item()
                total += labels.size(0)
                correct_1 += count_correct(outputs[0], labels)
                correct_2 += count_correct(outputs[1], labels)

            train_loss = running_loss / total_batches
            train_acc_1 = 100 * correct_1 / total
            train_acc_2 = 100 * correct_2 / total if has_cnn_head else None
            print(f"[Epoch {epoch + 1}] Train Loss: {train_loss:.4f}, "
                  f"Acc (main): {fmt(train_acc_1)}, Acc (CNN): {fmt(train_acc_2)}")

            # ---------------- Validation ----------------
            model.eval()
            running_loss, correct_1, correct_2, total = 0.0, 0, 0, 0
            with torch.no_grad():
                for images, labels in tqdm(test_loader):
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = compute_loss(outputs, labels, criterion, criterion_2)
                    running_loss += loss.item()
                    total += labels.size(0)
                    correct_1 += count_correct(outputs[0], labels)
                    correct_2 += count_correct(outputs[1], labels)

            val_loss = running_loss / len(test_loader)
            val_acc_1 = 100 * correct_1 / total
            val_acc_2 = 100 * correct_2 / total if has_cnn_head else None
            print(f"[Epoch {epoch + 1}] Val Loss: {val_loss:.4f}, "
                  f"Acc (main): {fmt(val_acc_1)}, Acc (CNN): {fmt(val_acc_2)}")

            writer.writerow([epoch + 1, train_loss, train_acc_1, "" if train_acc_2 is None else train_acc_2,
                             val_loss, val_acc_1, "" if val_acc_2 is None else val_acc_2])
            f.flush()

            if val_acc_1 > best_val_acc:
                best_val_acc = val_acc_1
                torch.save({
                    "epoch": epoch + 1,
                    "config": config,
                    "train_loss": train_loss,
                    "train_accuracy": train_acc_1,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc_1,
                    "state_dict": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                }, ckpt_path)
                print(f"Saved new best model (val acc {best_val_acc:.2f}%) at epoch {epoch + 1}")


if __name__ == "__main__":
    main()
