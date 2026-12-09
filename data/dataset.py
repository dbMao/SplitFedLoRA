import torch

from torch.utils.data import Dataset, DataLoader


class SequenceClassificationDataset(Dataset):
    """
    序列分类数据集。

    X:
        [N, L, D]

    y:
        [N]
    """

    def __init__(
        self,
        features: torch.Tensor,
        labels: torch.Tensor
    ):

        if features.ndim != 3:
            raise ValueError(
                "Features must have shape [N, L, D]."
            )

        if labels.ndim != 1:
            raise ValueError(
                "Labels must have shape [N]."
            )

        if features.shape[0] != labels.shape[0]:
            raise ValueError(
                "Features and labels must have "
                "the same number of samples."
            )

        if not torch.isfinite(features).all():
            raise ValueError(
                "Features contain NaN or Inf."
            )

        self.features = features.float().contiguous()

        self.labels = labels.long().contiguous()

    def __len__(self):

        return self.features.shape[0]

    def __getitem__(self, index):

        return (
            self.features[index],
            self.labels[index]
        )


def create_dataloader(
    dataset: SequenceClassificationDataset,
    batch_size: int,
    shuffle: bool = True,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False
) -> DataLoader:
    """
    根据 Dataset 创建 DataLoader。

    使用独立随机生成器，保证打乱顺序可复现。
    """

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be positive."
        )

    generator = torch.Generator()

    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    return loader