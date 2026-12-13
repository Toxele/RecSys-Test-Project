from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn

from recsys.metrics import query_metrics, summarize_metrics
from recsys.reranking.data import Packed, RerankConfig, Split


class HistoryRanker(nn.Module):
    def __init__(
        self, sizes: list[int], numeric_size: int, config: RerankConfig, *, attention: bool
    ) -> None:
        super().__init__()
        dimension = config.embedding_dim
        self.attention = attention
        self.id_dropout = config.id_dropout
        self.embeddings = nn.ModuleList(
            [nn.Embedding(size, dimension, padding_idx=0) for size in sizes]
        )
        self.events = nn.Embedding(4, dimension, padding_idx=0)
        self.age = nn.Linear(1, dimension)
        if attention:
            self.positions = nn.Embedding(config.history_length, dimension)
            layer = nn.TransformerEncoderLayer(
                dimension,
                config.heads,
                dim_feedforward=dimension * 2,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
            self.cross = nn.MultiheadAttention(
                dimension, config.heads, dropout=config.dropout, batch_first=True
            )
        self.scorer = nn.Sequential(
            nn.Linear(numeric_size + dimension * 5, 64),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def token(self, values: Tensor) -> Tensor:
        parts = []
        for column, embedding in enumerate(self.embeddings):
            indices = values[..., column]
            if self.training and column == 0:
                drop = (torch.rand_like(indices, dtype=torch.float32) < self.id_dropout) & (
                    indices > 1
                )
                indices = indices.masked_fill(drop, 1)
            parts.append(embedding(indices))
        return torch.stack(parts).sum(dim=0) / 2

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        candidates = self.token(batch["candidate"])
        anchors = self.token(batch["anchor"]).unsqueeze(1).expand_as(candidates)
        history = (
            self.token(batch["history"]) + self.events(batch["event"]) + self.age(batch["age"])
        )
        valid = batch["history_valid"].clone()
        empty = ~valid.any(dim=1)
        valid[empty, 0] = True
        history = history.masked_fill(empty[:, None, None], 0)
        if self.attention:
            positions = torch.arange(history.shape[1], device=history.device)
            history = history + self.positions(positions)[None, :, :]
            history = self.encoder(history, src_key_padding_mask=~valid)
            context, _ = self.cross(
                candidates + anchors,
                history,
                history,
                key_padding_mask=~valid,
                need_weights=False,
            )
        else:
            context = (history * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True)
            context = context[:, None, :].expand_as(candidates)
        features = torch.cat(
            [
                batch["numeric"],
                anchors,
                candidates,
                context,
                candidates * anchors,
                candidates * context,
            ],
            dim=-1,
        )
        return self.scorer(features).squeeze(-1).masked_fill(~batch["valid"], -1e9)


def listwise_loss(scores: Tensor, labels: Tensor, valid: Tensor) -> Tensor:
    labels = labels * valid
    informative = (labels.sum(dim=1) > 0) & ((labels > 0).sum(dim=1) < valid.sum(dim=1))
    if not informative.any():
        return scores.sum() * 0
    masked = scores[informative].masked_fill(~valid[informative], -1e9)
    weights = labels[informative] / labels[informative].sum(dim=1, keepdim=True)
    return -(weights * masked.log_softmax(dim=1)).sum(dim=1).mean()


def tversky_loss(
    scores: Tensor, labels: Tensor, valid: Tensor, alpha: float, beta: float
) -> Tensor:
    """Query-wise soft Tversky, alpha weights FP and beta weights FN."""
    positive = (labels * valid).sum(dim=1) > 0
    if not positive.any():
        return scores.sum() * 0
    probabilities = scores.sigmoid() * valid
    true_positive = (probabilities * labels).sum(dim=1)
    false_positive = (probabilities * (1 - labels)).sum(dim=1)
    false_negative = ((1 - probabilities) * labels * valid).sum(dim=1)
    ratio = (true_positive + 1e-6) / (
        true_positive + alpha * false_positive + beta * false_negative + 1e-6
    )
    return (1 - ratio[positive]).mean()


def tensor_batch(part: Packed, indices: np.ndarray, device: torch.device) -> dict[str, Tensor]:
    return {
        name: torch.from_numpy(values[indices]).to(device) for name, values in part.arrays.items()
    }


def predict(
    model: HistoryRanker, part: Packed, config: RerankConfig, device: torch.device
) -> np.ndarray:
    model.eval()
    count = part.arrays["valid"].shape[0]
    scores = []
    with torch.inference_mode():
        for start in range(0, count, config.batch_size):
            batch = tensor_batch(
                part, np.arange(start, min(start + config.batch_size, count)), device
            )
            scores.append(model(batch).cpu().numpy())
    return part.scores(np.concatenate(scores))


def train_neural(
    name: str,
    packed: dict[str, Packed],
    splits: dict[str, Split],
    sizes: list[int],
    config: RerankConfig,
    directory: Path,
) -> tuple[HistoryRanker, torch.device, dict[str, Any]]:
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    # Use the same deterministic attention kernel for both loss experiments.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HistoryRanker(
        sizes,
        packed["train"].arrays["numeric"].shape[-1],
        config,
        attention=name != "mlp",
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = np.random.default_rng(config.seed)
    train = packed["train"]
    history = []
    best_score, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = generator.permutation(train.arrays["valid"].shape[0])
        total_loss = 0.0
        for start in range(0, len(order), config.batch_size):
            indices = order[start : start + config.batch_size]
            batch = tensor_batch(train, indices, device)
            optimizer.zero_grad(set_to_none=True)
            scores = model(batch)
            loss = listwise_loss(scores, batch["labels"], batch["valid"])
            if name == "transformer_tversky":
                loss = loss + config.tversky_weight * tversky_loss(
                    scores,
                    batch["labels"],
                    batch["valid"],
                    config.tversky_alpha,
                    config.tversky_beta,
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(indices)
        scores = predict(model, packed["validation"], config, device)
        validation = splits["validation"]
        ranked = (
            packed["validation"]
            .frame.select("request_id", "item_id")
            .with_columns(pl.Series("score", scores))
            .sort(["request_id", "score", "item_id"], descending=[False, True, False])
            .with_columns(pl.col("item_id").cum_count().over("request_id").alias("rank"))
        )
        metrics = query_metrics(
            validation.queries,
            validation.targets,
            ranked,
        )
        score = summarize_metrics(metrics)[config.primary_metric]
        history.append({"epoch": epoch, "train_loss": total_loss / len(order), "val_ndcg": score})
        print(f"{name} epoch={epoch}: validation NDCG@10={score:.6f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= config.patience:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save({key: value.cpu() for key, value in best_state.items()}, directory / "model.pt")
    pl.DataFrame(history).write_csv(directory / "learning_curve.csv")
    return (
        model,
        device,
        {
            "best_epoch": best_epoch,
            "device": str(device),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "train_groups": len(order),
        },
    )
