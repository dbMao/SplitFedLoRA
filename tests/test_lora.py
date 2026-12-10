import torch

from models.lora import LoRALinear


def test_lora_output_shape():

    layer = LoRALinear(
        in_features=16,
        out_features=32,
        rank=4,
        alpha=8
    )

    x = torch.randn(4, 8, 16)

    output = layer(x)

    assert output.shape == (4, 8, 32)


def test_lora_initial_output_matches_base():

    torch.manual_seed(42)

    layer = LoRALinear(
        in_features=16,
        out_features=16,
        rank=2,
        alpha=4
    )

    x = torch.randn(4, 8, 16)

    output = layer(x)

    base_output = layer.base_layer(x)

    # B 初始化为零，因此初始 LoRA 增量为零
    assert torch.allclose(
        output,
        base_output,
        atol=1e-6
    )


def test_lora_parameter_shapes():

    layer = LoRALinear(
        in_features=16,
        out_features=32,
        rank=4,
        alpha=8
    )

    assert layer.lora_A.shape == (4, 16)

    assert layer.lora_B.shape == (32, 4)

    assert layer.delta_weight().shape == (32, 16)


def test_lora_gradient():

    torch.manual_seed(42)

    layer = LoRALinear(
        in_features=16,
        out_features=16,
        rank=4,
        alpha=8
    )

    x = torch.randn(4, 8, 16)

    output = layer(x)

    loss = output.square().mean()

    loss.backward()

    # 原始模型参数被冻结
    assert layer.base_layer.weight.grad is None

    # LoRA 参数能够获得梯度
    assert layer.lora_A.grad is not None

    assert layer.lora_B.grad is not None

    # B 在初始化为零时，第一次更新通常只有 B 获得非零梯度
    assert torch.count_nonzero(
        layer.lora_B.grad
    ).item() > 0

def test_lora_matches_merged_weight():
    """
    验证 LoRA 前向传播与合并权重后的普通线性层计算等价。
    """
    import torch
    import torch.nn.functional as F

    torch.manual_seed(123)

    layer = LoRALinear(
        in_features=16,
        out_features=12,
        rank=3,
        alpha=6,
        dropout=0.0
    )

    # 随机初始化 B，使 LoRA 增量不再为零
    with torch.no_grad():
        layer.lora_B.normal_()

    layer.eval()

    # 输入：[batch_size, sequence_length, input_dim]
    x = torch.randn(2, 5, 16)

    # 方法一：直接通过 LoRALinear 前向传播
    actual = layer(x)

    # 方法二：先合并 LoRA 权重，再进行普通线性变换
    merged_weight = (
        layer.base_layer.weight
        + layer.scaling * (layer.lora_B @ layer.lora_A)
    )

    expected = F.linear(
        x,
        merged_weight,
        layer.base_layer.bias
    )

    # 比较两种计算方式的结果
    assert torch.allclose(
        actual,
        expected,
        atol=1e-6,
        rtol=1e-5
    )