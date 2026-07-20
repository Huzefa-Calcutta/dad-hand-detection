#!/usr/bin/env python3
"""
Fine-tune CLIP for hand presence detection using session-level labels only.
No per-frame annotation required.

Usage:
    python scripts/finetune.py \
        --dataset_dir /path/to/DAD_extracted \
        --out_dir     ./checkpoints \
        --epochs 10 \
        --batch_size 32
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import open_clip

from src.model import CLIPClassifier
from src.dataset import DADDataset
from src.utils import compute_metrics


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in tqdm(loader, desc="  train", leave=False):
        imgs   = imgs.to(device)
        labels = torch.tensor(labels).to(device) if not isinstance(labels, torch.Tensor) \
                 else labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += len(labels)
    return total_loss / total, correct / total


@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []
    for imgs, labels in tqdm(loader, desc="  val  ", leave=False):
        imgs   = imgs.to(device)
        labels = torch.tensor(labels).to(device) if not isinstance(labels, torch.Tensor) \
                 else labels.to(device)
        logits = model(imgs)
        loss   = criterion(logits, labels)
        probs  = F.softmax(logits, dim=1)[:, 1]
        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += len(labels)
        all_probs.extend(probs.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    preds   = [1 if p >= 0.5 else 0 for p in all_probs]
    metrics = compute_metrics(all_labels, preds, all_probs)
    return total_loss / total, correct / total, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir",      required=True)
    parser.add_argument("--out_dir",          required=True)
    parser.add_argument("--top_folder",       default="top_depth")
    parser.add_argument("--epochs",           type=int,   default=10)
    parser.add_argument("--batch_size",       type=int,   default=32)
    parser.add_argument("--lr",               type=float, default=1e-4)
    parser.add_argument("--frames_per_sess",  type=int,   default=50)
    parser.add_argument("--unfreeze_blocks",  type=int,   default=2)
    parser.add_argument("--depth_min",        type=int,   default=200)
    parser.add_argument("--depth_max",        type=int,   default=1500)
    parser.add_argument("--seed",             type=int,   default=42)
    parser.add_argument("--device",           default="auto")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = ("cuda" if torch.cuda.is_available() else "cpu") \
             if args.device == "auto" else args.device
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = Path(args.dataset_dir)
    all_subjects = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])

    def subject_id(name):
        digits = "".join(filter(str.isdigit, name))
        return int(digits) if digits else 0

    train_subj = [s for s in all_subjects if subject_id(s) <= 25]
    val_subj   = [s for s in all_subjects if 25 < subject_id(s) <= 28]
    test_subj  = [s for s in all_subjects if subject_id(s) > 28]
    print(f"Train: {len(train_subj)} | Val: {len(val_subj)} | Test: {len(test_subj)} subjects")

    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai")
    clip_model = clip_model.to(device)

    train_ds = DADDataset(dataset_dir, train_subj, preprocess,
                           top_folder=args.top_folder,
                           frames_per_session=args.frames_per_sess,
                           d_min=args.depth_min, d_max=args.depth_max,
                           seed=args.seed)
    val_ds   = DADDataset(dataset_dir, val_subj, preprocess,
                           top_folder=args.top_folder,
                           frames_per_session=args.frames_per_sess,
                           d_min=args.depth_min, d_max=args.depth_max,
                           seed=args.seed)

    print(f"Train samples: {train_ds.class_counts()}")
    print(f"Val   samples: {val_ds.class_counts()}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                               shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                               shuffle=False, num_workers=4, pin_memory=True)

    model     = CLIPClassifier(clip_model, unfreeze_last_n=args.unfreeze_blocks).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    best_auc = 0.0
    history  = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        tr_loss, tr_acc            = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, metrics = val_epoch(model, val_loader, criterion, device)
        scheduler.step()

        auc = metrics.get("auc", 0.0) or 0.0
        f1  = metrics.get("f1",  0.0)
        print(f"  train loss={tr_loss:.4f}  acc={tr_acc:.3f}")
        print(f"  val   loss={val_loss:.4f}  acc={val_acc:.3f}  AUC={auc:.4f}  F1={f1:.4f}")

        row = {"epoch": epoch,
               "tr_loss": round(tr_loss, 4), "tr_acc": round(tr_acc, 4),
               "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
               "auc": round(auc, 4), "f1": round(f1, 4)}
        history.append(row)

        if auc > best_auc:
            best_auc = auc
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "auc": auc, "args": vars(args)},
                       out_dir / "best_model.pt")
            print(f"  -> Saved best model (AUC={auc:.4f})")

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    print(f"\nDone. Best AUC: {best_auc:.4f} | Checkpoints: {out_dir}")
