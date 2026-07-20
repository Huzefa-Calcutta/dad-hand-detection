"""
Utility functions: depth-to-RGB conversion, temporal smoothing, metrics.
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd


COLORMAP_MAP = {
    "INFERNO": cv2.COLORMAP_INFERNO,
    "JET":     cv2.COLORMAP_JET,
    "HOT":     cv2.COLORMAP_HOT,
    "PLASMA":  cv2.COLORMAP_PLASMA,
}


def depth_to_rgb(
    path: Path,
    d_min: int = 200,
    d_max: int = 1500,
    colormap: str = "INFERNO",
    output_size: int = 224,
) -> Optional[np.ndarray]:
    """
    Load a 16-bit depth frame and convert it to a 3-channel uint8 image
    suitable for CLIP.

    The Inferno colormap is used by default because it maps low depth
    values (close objects = hands) to bright yellows and high values
    (background) to dark purples, giving CLIP's visual features a
    natural contrast signal to work with.
    """
    img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
    if img is None:
        return None

    img = img.astype(np.float32)
    img = np.clip(img, d_min, d_max)
    img = ((img - d_min) / (d_max - d_min) * 255).astype(np.uint8)

    cmap = COLORMAP_MAP.get(colormap.upper(), cv2.COLORMAP_INFERNO)
    img_color = cv2.applyColorMap(img, cmap)
    img_resized = cv2.resize(img_color, (output_size, output_size),
                              interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)


def ir_to_rgb(
    path: Path,
    output_size: int = 224,
) -> Optional[np.ndarray]:
    """
    Load an infrared frame and convert it to a 3-channel uint8 image.
    """
    img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH)
    if img is None:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    img = img.astype(np.float32)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    img_color = cv2.applyColorMap(img, cv2.COLORMAP_HOT)
    img_resized = cv2.resize(img_color, (output_size, output_size),
                              interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)


def smooth_predictions(df: pd.DataFrame, window: int = 15) -> pd.DataFrame:
    """
    Apply a rolling median over prob_on to smooth frame-level predictions.
    Reduces flickering at transitions between ON and OFF states.
    """
    df = df.copy()
    valid = df["label"] >= 0
    df.loc[valid, "label_smooth"] = (
        df.loc[valid, "prob_on"]
        .rolling(window, center=True, min_periods=1)
        .median()
        .ge(0.5)
        .astype(int)
    )
    return df


def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    """
    Compute accuracy, F1, and optionally AUC.
    """
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
    if y_prob is not None:
        try:
            metrics["auc"] = round(roc_auc_score(y_true, y_prob), 4)
        except Exception:
            metrics["auc"] = None
    return metrics
