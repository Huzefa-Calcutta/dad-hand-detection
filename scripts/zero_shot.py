#!/usr/bin/env python3
"""
Zero-shot hand presence detection using CLIP.
No training required — just runs inference against text prompts.

Usage:
    # Single session
    python scripts/zero_shot.py \
        --frames_dir /path/to/subject_01/normal_01/top_depth \
        --out_dir    ./results

    # Full dataset
    python scripts/zero_shot.py \
        --dataset_dir /path/to/DAD_extracted \
        --out_dir     ./results \
        --stride 5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import open_clip
import pandas as pd
from tqdm import tqdm

from src.inference import encode_text_prompts, run_session


def load_model(device: str):
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model = model.to(device).eval()
    return model, preprocess, tokenizer


def run_dataset(dataset_dir: Path, out_dir: Path,
                model, preprocess, text_on, text_off, device,
                top_folder, stride, smooth_window):
    out_dir.mkdir(parents=True, exist_ok=True)
    all_records = []
    session_rows = []

    subjects = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    for subj in tqdm(subjects, desc="Subjects"):
        for sess in sorted(subj.iterdir()):
            frames_dir = sess / top_folder
            if not frames_dir.exists():
                continue

            df = run_session(frames_dir, model, preprocess,
                              text_on, text_off, device,
                              stride=stride, smooth_window=smooth_window)
            if df.empty:
                continue

            df.insert(0, "session", sess.name)
            df.insert(0, "subject", subj.name)

            pred_dir = out_dir / "predictions" / subj.name
            pred_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(pred_dir / f"{sess.name}.csv", index=False)

            valid = df[df["label"] >= 0]
            n_on  = (valid["label"] == 1).sum()
            n_off = (valid["label"] == 0).sum()
            session_rows.append({
                "subject": subj.name, "session": sess.name,
                "frames": len(valid),
                "predicted_on": int(n_on), "predicted_off": int(n_off),
                "pct_on": round(100 * n_on / max(n_on + n_off, 1), 1)
            })
            all_records.append(df)

    if not all_records:
        print("No sessions found. Check --top_folder and dataset structure.")
        return

    pd.concat(all_records, ignore_index=True).to_csv(
        out_dir / "all_predictions.csv", index=False)
    pd.DataFrame(session_rows).to_csv(
        out_dir / "session_summary.csv", index=False)
    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames_dir",  help="Single session depth folder")
    parser.add_argument("--dataset_dir", help="Full dataset root folder")
    parser.add_argument("--out_dir",     required=True)
    parser.add_argument("--top_folder",  default="top_depth")
    parser.add_argument("--stride",      type=int, default=5)
    parser.add_argument("--depth_min",   type=int, default=200)
    parser.add_argument("--depth_max",   type=int, default=1500)
    parser.add_argument("--smooth",      type=int, default=15)
    parser.add_argument("--device",      default="auto")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") \
             if args.device == "auto" else args.device
    print(f"Device: {device}")

    model, preprocess, tokenizer = load_model(device)
    text_on, text_off = encode_text_prompts(model, tokenizer, device)
    print(f"Text prompts encoded.")

    out_dir = Path(args.out_dir)

    if args.frames_dir:
        df = run_session(
            Path(args.frames_dir), model, preprocess,
            text_on, text_off, device,
            d_min=args.depth_min, d_max=args.depth_max,
            stride=args.stride, smooth_window=args.smooth
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "predictions.csv", index=False)
        valid = df[df["label"] >= 0]
        print(f"{len(valid)} frames processed")
        print(f"  Hands ON : {(valid.label == 1).sum()}")
        print(f"  Hands OFF: {(valid.label == 0).sum()}")
        print(f"  Saved    : {out_dir / 'predictions.csv'}")

    elif args.dataset_dir:
        run_dataset(
            Path(args.dataset_dir), out_dir,
            model, preprocess, text_on, text_off, device,
            top_folder=args.top_folder,
            stride=args.stride, smooth_window=args.smooth
        )
    else:
        print("Provide either --frames_dir or --dataset_dir")
        exit(1)
