"""PointNeXt-lite segmentation model.

This is a dependency-light PointNeXt-inspired local-neighborhood network for the
project's 5-class ScanNet coarse semantic segmentation. It avoids external CUDA
extensions from OpenPoints/PointNeXt so we can run a first deep 3D baseline in the
existing environment.

Input:
    pos: (B, N, 3) local normalized coordinates for kNN grouping
    x:   (B, C, N) per-point features
Output:
    logits: (B, num_classes, N)
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _knn_indices(pos: torch.Tensor, k: int) -> torch.Tensor:
    """Return k nearest neighbors for each point, excluding itself."""
    # pos: B, N, 3
    with torch.no_grad():
        dist = torch.cdist(pos, pos)
        k_eff = min(k + 1, pos.shape[1])
        idx = dist.topk(k=k_eff, dim=-1, largest=False).indices
        if k_eff > 1:
            idx = idx[:, :, 1:]
        if idx.shape[-1] < k:
            pad = idx[:, :, -1:].expand(-1, -1, k - idx.shape[-1])
            idx = torch.cat([idx, pad], dim=-1)
    return idx


def _gather_neighbors(feat: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather feature neighbors.

    Args:
        feat: B, C, N
        idx:  B, N, K
    Returns:
        B, C, N, K
    """
    B, C, N = feat.shape
    K = idx.shape[-1]
    feat_expand = feat.unsqueeze(2).expand(B, C, N, N)
    idx_expand = idx.unsqueeze(1).expand(B, C, N, K)
    return torch.gather(feat_expand, dim=3, index=idx_expand)


class ConvBNAct1d(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, act: bool = True):
        layers = [nn.Conv1d(in_channels, out_channels, 1, bias=False), nn.BatchNorm1d(out_channels)]
        if act:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class ConvBNAct2d(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, act: bool = True):
        layers = [nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels)]
        if act:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class PointNeXtLiteBlock(nn.Module):
    """Residual local aggregation block using kNN edge features."""

    def __init__(self, channels: int, k: int = 16, expansion: int = 2, dropout: float = 0.0):
        super().__init__()
        self.k = k
        hidden = channels * expansion
        # edge feature = center feature, neighbor-center feature, relative xyz
        self.edge_mlp = nn.Sequential(
            ConvBNAct2d(channels * 2 + 3, hidden),
            ConvBNAct2d(hidden, channels, act=False),
        )
        self.post = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, pos: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        # pos: B,N,3, feat: B,C,N
        idx = _knn_indices(pos, self.k)
        neigh_feat = _gather_neighbors(feat, idx)  # B,C,N,K
        center_feat = feat.unsqueeze(-1).expand_as(neigh_feat)
        delta_feat = neigh_feat - center_feat

        pos_t = pos.transpose(1, 2).contiguous()  # B,3,N
        neigh_pos = _gather_neighbors(pos_t, idx)  # B,3,N,K
        center_pos = pos_t.unsqueeze(-1).expand_as(neigh_pos)
        delta_pos = neigh_pos - center_pos

        edge = torch.cat([center_feat, delta_feat, delta_pos], dim=1)
        out = self.edge_mlp(edge).max(dim=-1).values
        return self.post(feat + out)


class PointNeXtLiteSeg(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int = 5,
        width: int = 96,
        depth: int = 5,
        k: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.width = width
        self.depth = depth
        self.k = k

        self.stem = nn.Sequential(
            ConvBNAct1d(in_channels, width),
            ConvBNAct1d(width, width),
        )
        self.blocks = nn.ModuleList([
            PointNeXtLiteBlock(width, k=k, expansion=2, dropout=dropout)
            for _ in range(depth)
        ])
        self.head = nn.Sequential(
            ConvBNAct1d(width * 2, width),
            nn.Dropout(dropout),
            nn.Conv1d(width, num_classes, 1),
        )

    def forward(self, pos: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # x: B,C,N
        feat = self.stem(x)
        for blk in self.blocks:
            feat = blk(pos, feat)
        global_feat = feat.max(dim=-1, keepdim=True).values.expand_as(feat)
        logits = self.head(torch.cat([feat, global_feat], dim=1))
        return logits
