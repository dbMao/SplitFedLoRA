import torch
import pytest

from models.transformer_block import (
    TransformerBlock
)


def create_test_block():

    return TransformerBlock(
        hidden_dim=16,
        num_heads=2,
        lora_rank=2,
        lora_alpha=4,
        lora_dropout=0.0,
        dropout=0.0
    )


def test_transformer_output_shape():

    block = create_test_block()

    x = torch.randn(4, 8, 16)

    output = block(x)

    assert output.shape == (4, 8, 16)

    assert torch.isfinite(output).all()


def test_transformer_lora_parameter_count():

    block = create_test_block()

    parameters = block.lora_parameters()

    # Q: A/B
    # V: A/B
    assert len(parameters) == 4

    total_parameters = sum(
        parameter.numel()
        for parameter in parameters
    )

    # 4 * rank * hidden_dim
    assert total_parameters == 128


def test_transformer_base_parameters_frozen():

    block = create_test_block()

    for name, parameter in block.named_parameters():

        is_lora = (
            "lora_A" in name
            or "lora_B" in name
        )

        if is_lora:

            assert parameter.requires_grad

        else:

            assert not parameter.requires_grad


def test_transformer_backward():

    torch.manual_seed(42)

    block = create_test_block()

    x = torch.randn(4, 8, 16)

    output = block(x)

    loss = output.square().mean()

    loss.backward()

    for parameter in block.lora_parameters():

        assert parameter.grad is not None

    # 所有基础参数均冻结
    for name, parameter in block.named_parameters():

        if "lora_A" not in name and "lora_B" not in name:

            assert parameter.grad is None


def test_invalid_input_dimension():

    block = create_test_block()

    x = torch.randn(4, 8, 32)

    with pytest.raises(ValueError):

        block(x)


def test_invalid_attention_heads():

    with pytest.raises(ValueError):

        TransformerBlock(
            hidden_dim=16,
            num_heads=3,
            lora_rank=2
        )