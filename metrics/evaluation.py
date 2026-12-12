import torch


def evaluate_splitfed(
    client,
    server,
    loader,
    criterion,
    device="cpu",
):
    """
    使用一个客户端编码器和共享服务器在全局测试集上评估。

    返回：

        test_loss
        test_accuracy
        num_examples
    """

    device = torch.device(device)

    client_mode = client.training
    server_mode = server.training

    client.eval()
    server.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    try:

        with torch.no_grad():

            for batch in loader:

                if (
                    not isinstance(batch, (tuple, list))
                    or len(batch) < 2
                ):
                    raise ValueError(
                        "Each batch must contain "
                        "(inputs, labels)."
                    )

                features, labels = batch[0], batch[1]

                features = features.to(device)
                labels = labels.to(device)

                hidden_states = client(features)

                logits = server(hidden_states)

                loss = criterion(logits, labels)

                batch_size = labels.shape[0]

                total_loss += loss.item() * batch_size

                correct += (
                    logits.argmax(dim=1) == labels
                ).sum().item()

                total += batch_size

    finally:

        client.train(client_mode)
        server.train(server_mode)

    if total == 0:
        raise ValueError(
            "Test loader is empty."
        )

    return {
        "test_loss": total_loss / total,
        "test_accuracy": correct / total,
        "num_examples": total,
    }
