"""Train SwinCNN on CUB-200-2011.

Example:
    python train.py --data-root /path/to/data --output-dir runs/swin_cnn --device cuda:0
"""

import argparse
import csv
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.cub import CUB
from models.swin_cnn import SwinCNN


def parse_args():
    p = argparse.ArgumentParser(description="Train SwinCNN on CUB-200-2011")
    p.add_argument("--data-root", required=True, help="Folder that contains CUB_200_2011/")
    p.add_argument("--output-dir", default="runs/swin_cnn", help="Where logs and checkpoints are saved")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accum-steps", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


def cosine_decay_with_warmup(initial_lr, max_epochs, num_batches, warmup_epochs=5):
    total_steps = max_epochs * num_batches
    warmup_steps = warmup_epochs * num_batches
    lrs = np.zeros(total_steps)
    for step in range(total_steps):
        if step < warmup_steps:
            lrs[step] = initial_lr * (step + 1) / warmup_steps
        else:
            lrs[step] = initial_lr * 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps)))
    return lrs


def compute_loss(outputs, labels, ce, mse, accum_steps):
    prediction, cnn_prediction, swin_map, cnn_map = outputs
    loss_1 = ce(prediction, labels) / accum_steps       # main classifier
    loss_2 = ce(cnn_prediction, labels) / accum_steps   # auxiliary CNN classifier
    loss_3 = mse(cnn_map, swin_map) / accum_steps       # CNN map vs Swin map alignment
    return loss_1 + loss_2 + loss_3


def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"Device: {device}")

    train_dataset = CUB(root=args.data_root, train=True)
    test_dataset = CUB(root=args.data_root, train=False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    print(f"Training samples: {len(train_dataset)}")  # 5994 for CUB-200-2011
    print(f"Test samples: {len(test_dataset)}")       # 5794 for CUB-200-2011

    model = SwinCNN(device=device).to(device)

    criterion = nn.CrossEntropyLoss().to(device)
    criterion_2 = nn.MSELoss().to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-8)

    total_batches = len(train_loader)
    lr_schedule = cosine_decay_with_warmup(args.lr, args.epochs, total_batches, args.warmup_epochs)

    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, "training_log.csv")
    ckpt_path = os.path.join(args.output_dir, "best_model.pth")
    best_val_acc = float("-inf")
    A = args.accum_steps

    with open(log_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train Loss", "Train Acc (main)", "Train Acc (CNN)",
                         "Val Loss", "Val Acc (main)", "Val Acc (CNN)"])

        for epoch in range(args.epochs):
            # ---------------- Training ----------------
            model.train()
            running_loss, correct_1, correct_2, total = 0.0, 0, 0, 0
            for i, (images, labels) in tqdm(enumerate(train_loader), total=total_batches):
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()  # kept as in the original experiments
                outputs = model(images)
                loss = compute_loss(outputs, labels, criterion, criterion_2, A)
                loss.backward()

                if (i + 1) % A == 0:  # gradient accumulation
                    optimizer.step()
                    current_step = epoch * (total_batches // A) + i // A
                    if current_step < len(lr_schedule):
                        for g in optimizer.param_groups:
                            g["lr"] = lr_schedule[current_step]
                    optimizer.zero_grad()

                running_loss += loss.item() * A
                prediction, cnn_prediction = outputs[0], outputs[1]
                total += labels.size(0)
                correct_1 += (prediction.argmax(1) == labels).sum().item()
                correct_2 += (cnn_prediction.argmax(1) == labels).sum().item()

            train_loss = running_loss / total_batches
            train_acc_1 = 100 * correct_1 / total
            train_acc_2 = 100 * correct_2 / total
            print(f"[Epoch {epoch + 1}] Train Loss: {train_loss:.4f}, "
                  f"Acc (main): {train_acc_1:.2f}%, Acc (CNN): {train_acc_2:.2f}%")

            # ---------------- Validation ----------------
            model.eval()
            running_loss, correct_1, correct_2, total = 0.0, 0, 0, 0
            with torch.no_grad():
                for images, labels in tqdm(test_loader):
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = compute_loss(outputs, labels, criterion, criterion_2, A)
                    running_loss += loss.item()
                    total += labels.size(0)
                    correct_1 += (outputs[0].argmax(1) == labels).sum().item()
                    correct_2 += (outputs[1].argmax(1) == labels).sum().item()

            val_loss = running_loss / len(test_loader)
            val_acc_1 = 100 * correct_1 / total
            val_acc_2 = 100 * correct_2 / total
            print(f"[Epoch {epoch + 1}] Val Loss: {val_loss:.4f}, "
                  f"Acc (main): {val_acc_1:.2f}%, Acc (CNN): {val_acc_2:.2f}%")

            writer.writerow([epoch + 1, train_loss, train_acc_1, train_acc_2, val_loss, val_acc_1, val_acc_2])
            f.flush()

            if val_acc_1 > best_val_acc:
                best_val_acc = val_acc_1
                torch.save({
                    "epoch": epoch + 1,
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
