import numpy as np
import pytest

torch = pytest.importorskip("torch")

from recsys.representations.gpu_model import Retriever  # noqa: E402
from recsys.representations.gpu_pilot import index  # noqa: E402


def test_unknown_ids_do_not_map_to_a_real_embedding():
    ids = np.array([-10, 5, 90])
    actual = index(ids, np.array([-100, -10, 0, 5, 90, 100]))
    np.testing.assert_array_equal(actual, [0, 1, 0, 2, 3, 0])


def test_empty_context_is_finite_and_padding_stays_zero():
    users = np.array([[0, 0], [1, 0]], dtype=np.float32)
    items = np.array([[0, 0], [0, 1], [1, 1]], dtype=np.float32)
    model = Retriever(users, items)
    encoded = model.encode(torch.tensor([[0, 0, 0, 0], [1, 1, 0, 0]]))
    assert torch.isfinite(encoded).all()
    loss = (encoded * model.item_vectors(torch.tensor([2, 2]))).sum()
    loss.backward()
    assert torch.isfinite(model.items.weight.grad).all()
    torch.testing.assert_close(model.items.weight.grad[0], torch.zeros(2))
    torch.testing.assert_close(model.users.weight.grad[0], torch.zeros(2))


def test_padded_context_does_not_change_representation():
    users = np.array([[0, 0], [1, 0]], dtype=np.float32)
    items = np.array([[0, 0], [0, 1], [1, 1]], dtype=np.float32)
    model = Retriever(users, items)
    short = model.encode(torch.tensor([[1, 1, 2]]))
    padded = model.encode(torch.tensor([[1, 1, 2, 0, 0]]))
    torch.testing.assert_close(short, padded)


def test_query_training_preserves_frozen_tables():
    users = np.array([[0, 0], [1, 0]], dtype=np.float32)
    items = np.array([[0, 0], [0, 1], [1, 1]], dtype=np.float32)
    model = Retriever(users, items)
    model.freeze_embeddings()
    old_users, old_items = model.users.weight.clone(), model.items.weight.clone()
    old_query = model.query.weight.detach().clone()
    trainable = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.01, weight_decay=0.1)
    encoded = model.encode(torch.tensor([[1, 1, 2, 0]]))
    loss = -(encoded * model.item_vectors(torch.tensor([2]))).sum()
    loss.backward()
    optimizer.step()
    torch.testing.assert_close(model.users.weight, old_users, rtol=0, atol=0)
    torch.testing.assert_close(model.items.weight, old_items, rtol=0, atol=0)
    assert not torch.equal(model.query.weight, old_query)
