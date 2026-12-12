import pickle
import shutil
import tarfile
import urllib.request

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset

from data.bundle import (
    ClientDataBundle,
    FederatedDataBundle,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CIFAR_URLS = {
    "cifar10": (
        "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        "cifar-10-python.tar.gz",
        "cifar-10-batches-py",
    ),
    "cifar100": (
        "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
        "cifar-100-python.tar.gz",
        "cifar-100-python",
    ),
}

CIFAR_CLASSES = {
    "cifar10": 10,
    "cifar100": 100,
}

CIFAR_MEAN = {
    "cifar10": (0.4914, 0.4822, 0.4465),
    "cifar100": (0.5071, 0.4865, 0.4409),
}

CIFAR_STD = {
    "cifar10": (0.2470, 0.2435, 0.2616),
    "cifar100": (0.2673, 0.2564, 0.2762),
}


# ============================================================
# 下载与解析
# ============================================================

def _download(url, destination):

    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Downloading {url} -> {destination}")

    try:

        with urllib.request.urlopen(
            url,
            timeout=120,
        ) as response:

            with destination.open("wb") as file:

                shutil.copyfileobj(
                    response,
                    file,
                )

    except Exception as error:

        if destination.exists():
            destination.unlink()

        raise RuntimeError(
            f"Failed to download CIFAR from {url}. "
            f"Please download it manually and place the "
            f"extracted directory under the configured "
            f"data.root. Original error: {error}"
        ) from error


def _extract(archive, root):

    archive = Path(archive)
    root = Path(root)

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tarfile.open(archive, "r:gz") as tar:

        try:
            tar.extractall(root, filter="data")
        except TypeError:
            # Python < 3.12 has no filter argument
            tar.extractall(root)


def ensure_cifar(root, dataset_name):

    if dataset_name not in CIFAR_URLS:
        raise ValueError(
            f"Unsupported CIFAR dataset: {dataset_name}"
        )

    url, archive_name, directory_name = CIFAR_URLS[
        dataset_name
    ]

    root = Path(root)

    directory = root / directory_name

    if dataset_name == "cifar10":

        required_files = [
            f"data_batch_{index}"
            for index in range(1, 6)
        ] + ["test_batch"]

    else:

        required_files = ["train", "test"]

    if directory.exists() and all(
        (directory / name).exists()
        for name in required_files
    ):
        return directory

    archive = root / archive_name

    if not archive.exists():
        _download(url, archive)

    _extract(archive, root)

    if not all(
        (directory / name).exists()
        for name in required_files
    ):
        raise RuntimeError(
            f"Extracted CIFAR directory is incomplete: "
            f"{directory}"
        )

    return directory


def _load_pickle(path):

    with Path(path).open("rb") as file:
        return pickle.load(file, encoding="bytes")


def load_cifar_arrays(root, dataset_name):
    """
    返回 uint8 图像与标签：

    train_x: [N, 3, 32, 32]
    train_y: [N]
    test_x:  [M, 3, 32, 32]
    test_y:  [M]
    """

    directory = ensure_cifar(root, dataset_name)

    if dataset_name == "cifar10":

        train_x = []
        train_y = []

        for index in range(1, 6):

            batch = _load_pickle(
                directory / f"data_batch_{index}"
            )

            train_x.append(batch[b"data"])
            train_y.append(batch[b"labels"])

        train_x = np.concatenate(train_x, axis=0)
        train_y = np.concatenate(train_y, axis=0)

        test = _load_pickle(directory / "test_batch")

        test_x = test[b"data"]
        test_y = test[b"labels"]

    else:

        train = _load_pickle(directory / "train")
        test = _load_pickle(directory / "test")

        train_x = train[b"data"]
        train_y = train[b"fine_labels"]

        test_x = test[b"data"]
        test_y = test[b"fine_labels"]

    train_x = np.asarray(
        train_x,
        dtype=np.uint8,
    ).reshape(-1, 3, 32, 32)

    test_x = np.asarray(
        test_x,
        dtype=np.uint8,
    ).reshape(-1, 3, 32, 32)

    train_y = np.asarray(train_y, dtype=np.int64)
    test_y = np.asarray(test_y, dtype=np.int64)

    return train_x, train_y, test_x, test_y


# ============================================================
# Patchify 与数据增强
# ============================================================

def patchify_images(images, patch_size):
    """
    [B, 3, H, W] -> [B, L, 3 * patch_size^2]
    """

    if images.ndim != 4:
        raise ValueError(
            "Images must have shape [B, C, H, W]."
        )

    if patch_size < 1:
        raise ValueError(
            "patch_size must be positive."
        )

    batch_size, channels, height, width = (
        images.shape
    )

    if height != width:
        raise ValueError(
            "Images must be square."
        )

    if height % patch_size != 0:
        raise ValueError(
            "Image size must be divisible by patch_size."
        )

    grid_size = height // patch_size

    patches = images.unfold(
        2,
        patch_size,
        patch_size,
    ).unfold(
        3,
        patch_size,
        patch_size,
    )

    # [B, C, grid, grid, p, p]
    patches = patches.permute(
        0, 2, 3, 1, 4, 5
    ).contiguous()

    return patches.view(
        batch_size,
        grid_size * grid_size,
        channels * patch_size * patch_size,
    )


class CIFARSubsetDataset(Dataset):
    """
    CIFAR 子集数据集。

    底层 uint8 图像张量由所有客户端共享，
    每个客户端只保存自己的索引，避免重复占用内存。
    """

    def __init__(
        self,
        images,
        labels,
        indices,
        patch_size,
        mean,
        std,
        train=False,
        augment=False,
        seed=0,
    ):

        self.images = images
        self.labels = labels

        self.indices = torch.as_tensor(
            indices,
            dtype=torch.long,
        )

        self.patch_size = patch_size

        self.mean = torch.tensor(
            mean,
            dtype=torch.float32,
        ).view(3, 1, 1)

        self.std = torch.tensor(
            std,
            dtype=torch.float32,
        ).view(3, 1, 1)

        self.train = train
        self.augment = train and augment

        self.generator = torch.Generator()

        self.generator.manual_seed(seed)

    def __len__(self):

        return self.indices.numel()

    def _augment(self, image):
        """
        image: [3, 32, 32]
        """

        padded = torch.nn.functional.pad(
            image.unsqueeze(0),
            (4, 4, 4, 4),
            mode="reflect",
        )[0]

        top = int(
            torch.randint(
                0,
                9,
                (1,),
                generator=self.generator,
            ).item()
        )

        left = int(
            torch.randint(
                0,
                9,
                (1,),
                generator=self.generator,
            ).item()
        )

        image = padded[
            :,
            top:top + 32,
            left:left + 32,
        ]

        if float(
            torch.rand(
                (),
                generator=self.generator,
            ).item()
        ) < 0.5:

            image = torch.flip(image, dims=[2])

        return image

    def __getitem__(self, position):

        index = int(self.indices[position])

        image = (
            self.images[index]
            .float()
            .div(255.0)
        )

        if self.augment:

            image = self._augment(image)

        image = (image - self.mean) / self.std

        patches = patchify_images(
            image.unsqueeze(0),
            self.patch_size,
        )[0]

        return patches, int(self.labels[index])


# ============================================================
# Dirichlet 划分
# ============================================================

def partition_indices_by_dirichlet(
    labels,
    num_clients,
    num_classes,
    alpha,
    rng,
):
    """
    按类别做 Dirichlet 标签倾斜划分。

    返回长度为 num_clients 的数组列表。
    """

    labels = np.asarray(labels)

    assignments = [
        [] for _ in range(num_clients)
    ]

    for class_id in range(num_classes):

        class_indices = np.flatnonzero(
            labels == class_id
        )

        rng.shuffle(class_indices)

        proportions = rng.dirichlet(
            np.full(num_clients, alpha)
        )

        split_points = (
            np.cumsum(proportions)[:-1]
            * len(class_indices)
        ).astype(int)

        for client_id, part in enumerate(
            np.split(class_indices, split_points)
        ):

            assignments[client_id].extend(
                part.tolist()
            )

    _ensure_min_samples(
        assignments,
        minimum=2,
        rng=rng,
    )

    return [
        np.asarray(indices, dtype=np.int64)
        for indices in assignments
    ]


def _ensure_min_samples(
    assignments,
    minimum,
    rng,
):

    if sum(len(items) for items in assignments) < (
        minimum * len(assignments)
    ):
        raise ValueError(
            "Not enough CIFAR samples to give each client "
            f"at least {minimum} samples."
        )

    max_attempts = (
        len(assignments) * minimum * 10
    )

    for _ in range(max_attempts):

        small_clients = [
            index
            for index, items in enumerate(assignments)
            if len(items) < minimum
        ]

        if not small_clients:
            return

        donor = max(
            range(len(assignments)),
            key=lambda index: len(assignments[index]),
        )

        if len(assignments[donor]) <= minimum:
            break

        position = int(
            rng.integers(
                0,
                len(assignments[donor]),
            )
        )

        sample = assignments[donor].pop(position)

        assignments[small_clients[0]].append(sample)

    remaining = [
        len(items) for items in assignments
    ]

    if min(remaining) < minimum:
        raise RuntimeError(
            "Failed to construct non-empty Dirichlet "
            f"partitions: {remaining}"
        )


def split_train_probe(
    indices,
    probe_size,
    train_size,
    rng,
):

    indices = np.asarray(indices).copy()

    rng.shuffle(indices)

    probe_count = min(
        probe_size,
        max(1, len(indices) // 2),
    )

    probe_indices = indices[:probe_count]

    train_indices = indices[probe_count:]

    if train_size is not None:
        train_indices = train_indices[:train_size]

    if len(train_indices) == 0:
        raise ValueError(
            "A client has no training samples after "
            "splitting probe data."
        )

    return train_indices, probe_indices


def map_heterogeneity_level(
    level,
    alpha_min,
    alpha_max,
):
    """
    level 0 -> alpha_max（接近 IID）
    level 1 -> alpha_min（强标签倾斜）
    """

    if not 0.0 <= float(level) <= 1.0:
        raise ValueError(
            f"heterogeneity level must be in [0, 1], "
            f"got {level}"
        )

    if alpha_min <= 0 or alpha_max <= 0:
        raise ValueError(
            "Dirichlet alphas must be positive."
        )

    if alpha_min > alpha_max:
        raise ValueError(
            "dirichlet_alpha_min must not exceed "
            "dirichlet_alpha_max."
        )

    return alpha_max * (
        alpha_min / alpha_max
    ) ** float(level)


# ============================================================
# 构建联邦数据集
# ============================================================

def build_cifar_federated_datasets(config):

    data_cfg = config["data"]

    dataset_name = data_cfg["dataset"]

    if dataset_name not in CIFAR_CLASSES:
        raise ValueError(
            f"Unsupported CIFAR dataset: {dataset_name}"
        )

    num_classes = int(data_cfg["num_classes"])

    if num_classes != CIFAR_CLASSES[dataset_name]:
        raise ValueError(
            f"{dataset_name} must have "
            f"{CIFAR_CLASSES[dataset_name]} classes, "
            f"got {num_classes}."
        )

    root = Path(data_cfg["root"])

    if not root.is_absolute():
        root = PROJECT_ROOT / root

    (
        train_x,
        train_y,
        test_x,
        test_y,
    ) = load_cifar_arrays(root, dataset_name)

    test_cap = data_cfg.get("test_samples")

    if test_cap is not None:

        test_x = test_x[:test_cap]
        test_y = test_y[:test_cap]

    patch_size = int(data_cfg["patch_size"])

    seed = int(config["experiment"]["seed"])

    num_clients = int(data_cfg["num_clients"])

    alpha = map_heterogeneity_level(
        data_cfg["heterogeneity"],
        float(data_cfg["dirichlet_alpha_min"]),
        float(data_cfg["dirichlet_alpha_max"]),
    )

    rng = np.random.default_rng(seed)

    assignments = partition_indices_by_dirichlet(
        labels=train_y,
        num_clients=num_clients,
        num_classes=num_classes,
        alpha=alpha,
        rng=rng,
    )

    images = torch.from_numpy(train_x)

    labels = torch.from_numpy(train_y)

    mean = CIFAR_MEAN[dataset_name]
    std = CIFAR_STD[dataset_name]

    train_cap = int(
        data_cfg["train_samples_per_client"]
    )

    probe_cap = int(
        data_cfg["probe_samples_per_client"]
    )

    augment = bool(data_cfg["augment"])

    clients = []

    for client_id, client_indices in enumerate(
        assignments
    ):

        client_rng = np.random.default_rng(
            seed + 1000 + client_id
        )

        train_indices, probe_indices = (
            split_train_probe(
                client_indices,
                probe_size=probe_cap,
                train_size=train_cap,
                rng=client_rng,
            )
        )

        train_dataset = CIFARSubsetDataset(
            images=images,
            labels=labels,
            indices=train_indices,
            patch_size=patch_size,
            mean=mean,
            std=std,
            train=True,
            augment=augment,
            seed=seed + 2000 + client_id,
        )

        probe_dataset = CIFARSubsetDataset(
            images=images,
            labels=labels,
            indices=probe_indices,
            patch_size=patch_size,
            mean=mean,
            std=std,
            train=False,
            augment=False,
            seed=seed + 3000 + client_id,
        )

        clients.append(
            ClientDataBundle(
                client_id=client_id,
                train_dataset=train_dataset,
                probe_dataset=probe_dataset,
            )
        )

    test_images = torch.from_numpy(test_x)

    test_labels = torch.from_numpy(test_y)

    test_dataset = CIFARSubsetDataset(
        images=test_images,
        labels=test_labels,
        indices=np.arange(len(test_y)),
        patch_size=patch_size,
        mean=mean,
        std=std,
        train=False,
        augment=False,
        seed=seed,
    )

    print(
        f"CIFAR dataset: {dataset_name}, "
        f"clients={num_clients}, "
        f"alpha={alpha:.4f}, "
        f"patch_size={patch_size}, "
        f"train={sum(len(c.train_dataset) for c in clients)}, "
        f"probe={sum(len(c.probe_dataset) for c in clients)}, "
        f"test={len(test_dataset)}"
    )

    return FederatedDataBundle(
        clients=clients,
        test_dataset=test_dataset,
        dataset_name=dataset_name,
    )
