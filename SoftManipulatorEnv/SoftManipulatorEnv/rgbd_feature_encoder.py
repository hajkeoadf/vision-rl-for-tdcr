"""RGB + depth -> 低维特征向量，供 Gym 环境写入 observation。"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn


class RgbDepthEncoder(nn.Module):
    """轻量 CNN：4 通道 (RGB + depth) -> feature_dim。"""

    def __init__(self, feature_dim: int = 64, image_size=(48, 64)):
        super().__init__()
        self.feature_dim = feature_dim
        self.image_size = tuple(image_size)  # (H, W)

        self.cnn = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )

        with torch.no_grad():
            h, w = self.image_size
            dummy = torch.zeros(1, 4, h, w)
            flat_dim = int(self.cnn(dummy).shape[1])

        self.head = nn.Sequential(
            nn.Linear(flat_dim, feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.cnn(x))

    def preprocess(self, rgb, depth) -> np.ndarray | None:
        if rgb is None or depth is None:
            return None

        h, w = self.image_size
        rgb = cv2.resize(np.asarray(rgb), (w, h), interpolation=cv2.INTER_AREA)
        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_AREA)

        rgb = rgb.astype(np.float32) / 255.0
        depth = depth[..., np.newaxis]
        x = np.concatenate([rgb, depth], axis=-1)
        return np.transpose(x, (2, 0, 1)).astype(np.float32)

    @torch.no_grad()
    def encode_numpy(self, rgb, depth, device: str = "cpu") -> np.ndarray:
        x = self.preprocess(rgb, depth)
        if x is None:
            return np.zeros(self.feature_dim, dtype=np.float32)
        tensor = torch.from_numpy(x).unsqueeze(0).to(device)
        return self.forward(tensor).squeeze(0).cpu().numpy().astype(np.float32)
