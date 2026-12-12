"""Small query/item dual encoder for a bounded, single-market GPU experiment."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Retriever(nn.Module):
    def __init__(self, users: np.ndarray, items: np.ndarray) -> None:
        super().__init__()
        self.users = nn.Embedding.from_pretrained(
            torch.from_numpy(users), freeze=False, padding_idx=0
        )
        self.items = nn.Embedding.from_pretrained(
            torch.from_numpy(items), freeze=False, padding_idx=0
        )
        dimensions = items.shape[1]
        self.query = nn.Linear(dimensions * 3, dimensions, bias=False)
        with torch.no_grad():
            self.query.weight.copy_(torch.cat([torch.eye(dimensions) / 3] * 3, dim=1))

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        user = F.normalize(self.users(inputs[:, 0]), dim=-1)
        anchor = F.normalize(self.items(inputs[:, 1]), dim=-1)
        context_ids = inputs[:, 2:]
        values = F.normalize(self.items(context_ids), dim=-1)
        # Sorted from most recent to oldest. Padding never contributes to the mean.
        weights = (context_ids != 0) / torch.arange(
            1, context_ids.shape[1] + 1, device=inputs.device
        ).sqrt()
        context = (values * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)
        return F.normalize(self.query(torch.cat([user, anchor, context], dim=1)), dim=-1)

    def item_vectors(self, ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.items(ids), dim=-1)

    def freeze_embeddings(self) -> None:
        self.users.weight.requires_grad_(False)
        self.items.weight.requires_grad_(False)
