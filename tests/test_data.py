import pytest
import torch

from data.dataset import (
    SequenceClassificationDataset,
    create_dataloader,
)

from tests.helpers import make_toy_bundle


def test_sequence_dataset_shapes():

    features = torch.randn(10, 8, 16)

    labels = torch.arange(10) % 3

    dataset = SequenceClassificationDataset(
        features,
        labels,
    )

    assert len(dataset) == 10

    x, y = dataset[0]

    assert x.shape == (8, 16)
    assert y.ndim == 0

    assert x.dtype == torch.float32
    assert y.dtype == torch.long


def test_sequence_dataset_rejects_invalid_shapes():

    with pytest.raises(ValueError):
        SequenceClassificationDataset(
            torch.randn(10, 8),
            torch.arange(10),
        )

    with pytest.raises(ValueError):
        SequenceClassificationDataset(
            torch.randn(10, 8, 16),
            torch.arange(9),
        )


def test_dataloader_batches():

    features = torch.randn(10, 8, 16)

    labels = torch.arange(10) % 3

    dataset = SequenceClassificationDataset(
        features,
        labels,
    )

    loader = create_dataloader(
        dataset,
        batch_size=4,
        shuffle=False,
        seed=42,
    )

    x, y = next(iter(loader))

    assert x.shape == (4, 8, 16)
    assert y.shape == (4,)


def test_toy_bundle_is_consistent():

    bundle = make_toy_bundle()

    assert bundle.dataset_name == "toy"

    assert len(bundle.clients) == 3

    assert bundle.test_dataset is not None

    for client in bundle.clients:

        assert len(client.train_dataset) > 0
        assert len(client.probe_dataset) > 0

        x, y = client.train_dataset[0]

        assert x.ndim == 2
        assert y.ndim == 0
