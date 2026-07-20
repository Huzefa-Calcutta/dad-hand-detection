"""
PyTorch Dataset for the DAD dataset.

Uses session-level labels only:
  - Sessions with 'normal' in their folder name  -> label 1 (hands on)
  - Sessions with 'anomal' / 'distract' in name  -> label 0 (hands off)

No per-frame annotation is required at any point.
"""

import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image as PILImage
from torch.utils.data import Dataset

from .utils import depth_to_rgb


class DADDataset(Dataset):
    """
    Samples random frames from each session and assigns the session-level label.

    Args:
        dataset_dir:         Path to the extracted DAD root folder.
        subjects:            List of subject folder names to include.
        preprocess:          CLIP preprocessing transform.
        top_folder:          Name of the top-view depth subfolder.
        frames_per_session:  How many frames to sample per session.
        d_min, d_max:        Depth clipping range in mm.
        seed:                Random seed for reproducibility.
    """

    def __init__(
        self,
        dataset_dir: Path,
        subjects: List[str],
        preprocess,
        top_folder: str = "top_depth",
        frames_per_session: int = 50,
        d_min: int = 200,
        d_max: int = 1500,
        seed: int = 42,
    ):
        random.seed(seed)
        self.preprocess = preprocess
        self.d_min = d_min
        self.d_max = d_max
        self.samples: List[Tuple[Path, int]] = []

        for subj_name in subjects:
            subj_dir = dataset_dir / subj_name
            if not subj_dir.exists():
                continue

            for sess_dir in sorted(subj_dir.iterdir()):
                if not sess_dir.is_dir():
                    continue

                name = sess_dir.name.lower()
                if "normal" in name:
                    label = 1
                elif any(k in name for k in ["anomal", "distract", "action"]):
                    label = 0
                else:
                    continue

                frames_dir = sess_dir / top_folder
                if not frames_dir.exists():
                    continue

                frames = sorted(
                    list(frames_dir.glob("*.png"))
                    + list(frames_dir.glob("*.tiff"))
                )
                if not frames:
                    continue

                sampled = random.sample(frames, min(frames_per_session, len(frames)))
                for fp in sampled:
                    self.samples.append((fp, label))

        random.shuffle(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img_rgb = depth_to_rgb(path, self.d_min, self.d_max)

        if img_rgb is None:
            # Return a blank frame rather than crashing the DataLoader
            img_rgb = np.zeros((224, 224, 3), dtype=np.uint8)

        pil_img = PILImage.fromarray(img_rgb)
        tensor = self.preprocess(pil_img)
        return tensor, label

    def class_counts(self) -> dict:
        n_on = sum(1 for _, l in self.samples if l == 1)
        n_off = sum(1 for _, l in self.samples if l == 0)
        return {"hands_on": n_on, "hands_off": n_off, "total": len(self.samples)}
