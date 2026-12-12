# ruff: noqa: E402
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from recsys.reranking.data import RerankConfig
from recsys.reranking.neural import HistoryRanker, listwise_loss, tversky_loss


def test_listwise_loss_ignores_padding_and_supports_one_relevant_item():
    scores = torch.tensor([[2.0, -1.0, 100.0]], requires_grad=True)
    labels = torch.tensor([[1.0, 0.0, 0.0]])
    valid = torch.tensor([[True, True, False]])
    loss = listwise_loss(scores, labels, valid)
    assert torch.allclose(loss, listwise_loss(scores[:, :2], labels[:, :2], valid[:, :2]))
    loss.backward()
    assert scores.grad[0, 0] < 0 < scores.grad[0, 1]
    assert scores.grad[0, 2] == 0


def test_no_positive_group_has_zero_finite_ranking_gradient():
    scores = torch.tensor([[2.0, -1.0]], requires_grad=True)
    loss = listwise_loss(
        scores, torch.zeros_like(scores), torch.ones_like(scores, dtype=torch.bool)
    )
    loss.backward()
    assert loss.item() == 0
    assert torch.equal(scores.grad, torch.zeros_like(scores))


def test_tversky_rewards_relevant_items_and_masks_padding():
    labels = torch.tensor([[1.0, 0.0, 0.0]])
    valid = torch.tensor([[True, True, False]])
    good = torch.tensor([[3.0, -3.0, 999.0]], requires_grad=True)
    bad = torch.tensor([[-3.0, 3.0, -999.0]])
    loss = tversky_loss(good, labels, valid, 0.3, 0.7)
    assert loss < tversky_loss(bad, labels, valid, 0.3, 0.7)
    loss.backward()
    assert good.grad[0, 0] < 0 < good.grad[0, 1]
    assert good.grad[0, 2] == 0


@pytest.mark.parametrize("attention", [False, True])
def test_reranker_is_candidate_order_equivariant_and_handles_empty_history(attention):
    config = replace(
        RerankConfig.load(Path("configs/experiments/reranking.toml")),
        embedding_dim=8,
        heads=2,
        history_length=3,
    )
    torch.manual_seed(42)
    model = HistoryRanker([10] * 4, 2, config, attention=attention).eval()
    batch = {
        "candidate": torch.randint(1, 10, (2, 3, 4)),
        "anchor": torch.randint(1, 10, (2, 4)),
        "history": torch.zeros((2, 3, 4), dtype=torch.long),
        "event": torch.zeros((2, 3), dtype=torch.long),
        "age": torch.zeros((2, 3, 1)),
        "history_valid": torch.zeros((2, 3), dtype=torch.bool),
        "numeric": torch.rand((2, 3, 2)),
        "valid": torch.ones((2, 3), dtype=torch.bool),
    }
    permutation = torch.tensor([2, 0, 1])
    permuted = {
        name: values[:, permutation] if name in ("candidate", "numeric", "valid") else values
        for name, values in batch.items()
    }
    with torch.inference_mode():
        scores = model(batch)
        changed = model(permuted)
    assert torch.isfinite(scores).all()
    assert torch.allclose(changed, scores[:, permutation], atol=1e-5)
