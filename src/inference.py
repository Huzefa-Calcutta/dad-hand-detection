"""
Zero-shot and fine-tuned inference logic.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image as PILImage
from tqdm import tqdm

from .utils import depth_to_rgb, smooth_predictions
from .prompts import PROMPTS_ON, PROMPTS_OFF


def encode_text_prompts(model, tokenizer, device: str):
    """
    Encode ON/OFF prompt sets and return averaged, normalized text vectors.
    """
    import open_clip
    all_prompts = PROMPTS_ON + PROMPTS_OFF
    tokens = tokenizer(all_prompts).to(device)

    with torch.no_grad():
        text_features = model.encode_text(tokens).float()

    text_features = F.normalize(text_features, dim=-1)
    n_on = len(PROMPTS_ON)
    text_on  = F.normalize(text_features[:n_on].mean(dim=0, keepdim=True), dim=-1)
    text_off = F.normalize(text_features[n_on:].mean(dim=0, keepdim=True), dim=-1)
    return text_on, text_off


def predict_frame_zero_shot(
    image_rgb: np.ndarray,
    model,
    preprocess,
    text_on: torch.Tensor,
    text_off: torch.Tensor,
    device: str,
) -> dict:
    """
    Score a single frame against ON/OFF text vectors.
    Returns scores, softmax probabilities, and binary label.
    """
    pil_img = PILImage.fromarray(image_rgb)
    tensor = preprocess(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        img_feat = F.normalize(model.encode_image(tensor).float(), dim=-1)

    score_on  = (img_feat @ text_on.T).item()
    score_off = (img_feat @ text_off.T).item()

    probs = F.softmax(torch.tensor([score_on, score_off]) * 100, dim=0)
    label = 1 if score_on > score_off else 0

    return {
        "score_on":  round(score_on, 4),
        "score_off": round(score_off, 4),
        "prob_on":   round(probs[0].item(), 4),
        "prob_off":  round(probs[1].item(), 4),
        "label":     label,
    }


def run_session(
    frames_dir: Path,
    model,
    preprocess,
    text_on: torch.Tensor,
    text_off: torch.Tensor,
    device: str,
    d_min: int = 200,
    d_max: int = 1500,
    stride: int = 1,
    smooth_window: int = 15,
) -> pd.DataFrame:
    """
    Run zero-shot inference on all depth frames in a directory.
    """
    frames = sorted(
        list(frames_dir.glob("*.png")) + list(frames_dir.glob("*.tiff"))
    )
    if not frames:
        return pd.DataFrame()

    records = []
    for i, fp in enumerate(tqdm(frames, desc=frames_dir.parent.name, leave=False)):
        if i % stride != 0:
            continue

        img_rgb = depth_to_rgb(fp, d_min, d_max)
        if img_rgb is None:
            records.append({"frame": fp.name, "frame_idx": i, "label": -1})
            continue

        result = predict_frame_zero_shot(img_rgb, model, preprocess,
                                         text_on, text_off, device)
        records.append({"frame": fp.name, "frame_idx": i, **result})

    df = pd.DataFrame(records)
    if smooth_window > 0 and "prob_on" in df.columns:
        df = smooth_predictions(df, window=smooth_window)
    return df
