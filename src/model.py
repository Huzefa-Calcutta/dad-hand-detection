"""
CLIPClassifier: frozen CLIP image encoder with a trainable linear head.

The encoder stays frozen by default. You can optionally unfreeze the last
N transformer blocks if you want the visual features to adapt to depth
imagery (useful when zero-shot accuracy plateaus).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPClassifier(nn.Module):
    def __init__(self, clip_model, unfreeze_last_n: int = 0):
        """
        Args:
            clip_model:       A loaded open_clip model.
            unfreeze_last_n:  Number of transformer blocks to unfreeze
                              from the end of the visual encoder.
                              0 = head only (fastest, least data needed)
                              2 = recommended starting point
        """
        super().__init__()
        self.clip_model = clip_model
        embed_dim = clip_model.visual.output_dim

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
        )

        # Freeze everything first
        for p in self.clip_model.parameters():
            p.requires_grad = False

        # Selectively unfreeze the last N transformer blocks
        if unfreeze_last_n > 0:
            blocks = list(self.clip_model.visual.transformer.resblocks)
            for block in blocks[-unfreeze_last_n:]:
                for p in block.parameters():
                    p.requires_grad = True
            if hasattr(self.clip_model.visual, "proj"):
                if self.clip_model.visual.proj is not None:
                    self.clip_model.visual.proj.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Preprocessed image tensor [B, 3, 224, 224]
        Returns:
            Logits [B, 2]  (index 0 = hands OFF, index 1 = hands ON)
        """
        features = self.clip_model.encode_image(x.float()).float()
        return self.head(features)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        """Return normalized image embeddings (useful for retrieval or viz)."""
        features = self.clip_model.encode_image(x.float()).float()
        return F.normalize(features, dim=-1)

    def count_trainable_params(self) -> tuple[int, int]:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total
