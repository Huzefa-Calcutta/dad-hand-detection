#!/usr/bin/env python3
"""
Evaluate a fine-tuned checkpoint on the held-out test subjects.
Also runs zero-shot as a baseline for comparison.

Usage:
    python scripts/evaluate.py \
        --dataset_dir /path/to/DAD_extracted \
        --checkpoint  ./checkpoints/best_model.pt \
        --out_dir     ./eval_results
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F
import open_clip
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.model import CLIPClassifier
from src.dataset import DADDataset
from src.inference import encode_text_prompts, run_session
from src.utils import compute_metrics


def subject_id(name):
    digits = "".join(filter(str.isdigit, name))
    return int(digits) if digits else 0


@torch.no_grad()
def eval_finetuned(model, loader, device):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []
    for imgs, labels in tqdm(loader, desc="Evaluating", leave=False):
        imgs   = imgs.to(device)
        labels = torch.tensor(labels).to(device) if not isinstance(labels, torch.Tensor) \
                 else labels.to(device)
        logits = model(imgs)
        probs  = F.softmax(logits, dim=1)[:, 1]
        preds  = logits.argmax(1)
        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    return compute_metrics(all_labels, all_preds, all_probs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir",  required=True)
    parser.add_argument("--checkpoint",   required=True)
    parser.add_argument("--out_dir",      required=True)
    parser.add_argument("--top_folder",   default="top_depth")
    parser.add_argument("--batch_size",   type=int, default=32)
    parser.add_argument("--stride",       type=int, default=5)
    parser.add_argument("--depth_min",    type=int, default=200)
    parser.add_argument("--depth_max",    type=int, default=1500)
    parser.add_argument("--device",       default="auto")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") \
             if args.device == "auto" else args.device

    dataset_dir = Path(args.dataset_dir)
    out_dir     = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_subjects = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])
    test_subjects = [s for s in all_subjects if subject_id(s) > 28]
    print(f"Test subjects: {test_subjects}")

    # Load CLIP
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai")
    clip_model = clip_model.to(device)
    tokenizer  = open_clip.get_tokenizer("ViT-B-32")

    # Zero-shot baseline
    print("\n[1/2] Zero-shot baseline...")
    zs_model = clip_model.eval()
    text_on, text_off = encode_text_prompts(zs_model, tokenizer, device)
    all_zs_records = []
    for subj_name in tqdm(test_subjects):
        subj_dir = dataset_dir / subj_name
        for sess in sorted(subj_dir.iterdir()):
            frames_dir = sess / args.top_folder
            if not frames_dir.exists():
                continue
            df = run_session(frames_dir, zs_model, preprocess,
                              text_on, text_off, device,
                              d_min=args.depth_min, d_max=args.depth_max,
                              stride=args.stride, smooth_window=15)
            if df.empty:
                continue
            name = sess.name.lower()
            true_label = 1 if "normal" in name else 0 if "anomal" in name else -1
            if true_label == -1:
                continue
            df["true_label"] = true_label
            df.insert(0, "session", sess.name)
            df.insert(0, "subject", subj_name)
            all_zs_records.append(df)

    if all_zs_records:
        zs_df    = pd.concat(all_zs_records, ignore_index=True)
        valid_zs = zs_df[zs_df["label"] >= 0]
        zs_metrics = compute_metrics(
            valid_zs["true_label"].tolist(),
            valid_zs["label"].tolist(),
            valid_zs["prob_on"].tolist()
        )
        print(f"  Zero-shot  -> {zs_metrics}")
        zs_df.to_csv(out_dir / "zero_shot_predictions.csv", index=False)

    # Fine-tuned model
    print("\n[2/2] Fine-tuned model...")
    ckpt = torch.load(args.checkpoint, map_location=device)
    ft_model = CLIPClassifier(clip_model, unfreeze_last_n=2).to(device)
    ft_model.load_state_dict(ckpt["model_state"])

    test_ds = DADDataset(
        dataset_dir, test_subjects, preprocess,
        top_folder=args.top_folder,
        frames_per_session=200,   # use more frames for evaluation
        d_min=args.depth_min, d_max=args.depth_max
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=4)
    ft_metrics = eval_finetuned(ft_model, test_loader, device)
    print(f"  Fine-tuned -> {ft_metrics}")

    # Summary
    summary = pd.DataFrame([
        {"model": "zero_shot",  **zs_metrics},
        {"model": "fine_tuned", **ft_metrics},
    ])
    summary.to_csv(out_dir / "comparison.csv", index=False)
    print(f"\nComparison saved to {out_dir / 'comparison.csv'}")
    print(summary.to_string(index=False))
