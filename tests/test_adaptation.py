
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from models.factory import build_federated_models

from algorithms.aggregation import aggregate_client_models

from diagnostics.adaptation import (
    capture_round_diagnostics,
    compare_diagnostic_snapshots,
)

from tests.helpers import make_toy_config


def clone_parameters(model):

    return [
        p.detach().clone()
        for p in model.parameters()
    ]


def test_aggregation_effect_on_representation_and_gradient():

    torch.manual_seed(123)

    # =====================================
    # 1. 加载配置
    # =====================================

    config = make_toy_config()

    config["data"]["num_clients"] = 2

    input_dim = config["data"]["input_dim"]
    sequence_length = config["data"]["sequence_length"]
    num_classes = config["data"]["num_classes"]

    # =====================================
    # 2. 创建客户端和服务器
    # =====================================

    clients, server = build_federated_models(config)

    # =====================================
    # 3. 制造客户端本地参数差异
    # =====================================

    # 模拟客户端本地训练结束后的不同参数状态
    with torch.no_grad():

        for parameter in clients[1].parameters():

            if parameter.requires_grad:
                parameter.add_(0.05)

    # =====================================
    # 4. 创建固定 Probe Dataset
    # =====================================

    probe_loaders = []

    sample_counts = [8, 12]

    for client_id, count in enumerate(sample_counts):

        x = torch.randn(
            count,
            sequence_length,
            input_dim,
        )

        # 两个客户端的数据分布不同
        x = x + client_id * 1.0

        labels = (
            torch.arange(count) % num_classes
        )

        dataset = TensorDataset(
            x,
            labels,
        )

        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
        )

        probe_loaders.append(loader)

    criterion = nn.CrossEntropyLoss()

    # =====================================
    # 5. 保存服务器参数
    # =====================================

    server_before = clone_parameters(server)

    # =====================================
    # 6. 记录聚合前状态
    # =====================================

    before = capture_round_diagnostics(
        clients=clients,
        server=server,
        probe_loaders=probe_loaders,
        criterion=criterion,
        device="cpu",
    )

    # =====================================
    # 7. 执行客户端聚合
    # =====================================

    aggregation_stats = aggregate_client_models(
        clients=clients,
        sample_counts=sample_counts,
    )

    assert aggregation_stats["normalized_weights"] == [
        0.4,
        0.6,
    ]

    # =====================================
    # 8. 记录聚合后状态
    # =====================================

    after = capture_round_diagnostics(
        clients=clients,
        server=server,
        probe_loaders=probe_loaders,
        criterion=criterion,
        device="cpu",
    )

    # =====================================
    # 9. 比较聚合前后变化
    # =====================================

    result = compare_diagnostic_snapshots(
        before=before,
        after=after,
    )

    # =====================================
    # 10. 检查表示变化
    # =====================================

    assert result["mean_shift"].shape == (2,)

    assert result["variance_shift"].shape == (2,)

    assert result["covariance_shift"].shape == (2,)

    assert torch.isfinite(
        result["mean_shift"]
    ).all()

    # 人工制造了客户端参数差异，
    # 聚合后两个客户端参数发生改变，
    # 因此表示统计应当发生变化。
    assert torch.all(
        result["mean_shift"] > 0
    )

    # 服务器实际看到的拼接混合分布也发生了变化。
    for key in (
        "mixture_mean_shift",
        "mixture_variance_shift",
        "mixture_covariance_shift",
        "mixture_mean_relative_shift",
        "mixture_variance_relative_shift",
        "mixture_covariance_relative_shift",
    ):

        assert isinstance(result[key], float)
        assert torch.isfinite(
            torch.tensor(result[key])
        )
        assert result[key] >= 0.0

    assert result["mixture_mean_shift"] > 0.0
    assert result["mixture_covariance_shift"] > 0.0

    # =====================================
    # 11. 检查梯度变化
    # =====================================

    assert result["gradient_shift"].shape == (2,)

    assert result[
        "gradient_direction_similarity"
    ].shape == (2,)

    assert torch.isfinite(
        result["gradient_shift"]
    ).all()

    assert torch.isfinite(
        result["gradient_direction_similarity"]
    ).all()

    assert torch.all(
        result["gradient_direction_similarity"] <= 1.00001
    )

    assert torch.all(
        result["gradient_direction_similarity"] >= -1.00001
    )

    # =====================================
    # 12. 检查聚合后客户端参数一致
    # =====================================

    for p0, p1 in zip(
        clients[0].parameters(),
        clients[1].parameters(),
    ):

        assert torch.equal(p0, p1)

    # =====================================
    # 13. 检查服务器没有发生变化
    # =====================================

    for parameter, old_value in zip(
        server.parameters(),
        server_before,
    ):

        assert torch.equal(
            parameter.detach(),
            old_value,
        )
