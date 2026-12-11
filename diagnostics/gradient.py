import torch
import torch.nn.functional as F

from models.lora import LoRALinear


def collect_server_lora_parameters(server):
    """
    收集服务器所有可训练的 LoRA A、B 参数。
    """

    parameters = []

    for module in server.modules():

        if isinstance(module, LoRALinear):

            if module.lora_A.requires_grad:
                parameters.append(module.lora_A)

            if module.lora_B.requires_grad:
                parameters.append(module.lora_B)

    if not parameters:
        raise ValueError(
            "No trainable LoRA parameters found in server."
        )

    return parameters


def flatten_gradients(gradients, parameters):
    """
    将多个 LoRA 参数梯度展平并拼接成一个向量。
    """

    flattened = []

    for grad, parameter in zip(gradients, parameters):

        if grad is None:
            grad = torch.zeros_like(parameter)

        flattened.append(
            grad.detach().reshape(-1)
        )

    return torch.cat(flattened)


def probe_server_lora_gradients(
    clients,
    server,
    probe_loaders,
    criterion,
    device="cpu",
):
    """
    在固定服务器参数下，利用激活值拼接方式，
    分别计算各客户端对服务器 LoRA 参数产生的梯度。

    执行过程：
        1. 各客户端分别计算中间表示。
        2. 拼接中间表示。
        3. 服务器统一前向传播。
        4. 按客户端拆分输出。
        5. 分别计算各客户端损失及其服务器 LoRA 梯度。
        6. 计算客户端平均梯度及两两余弦相似度。

    整个过程不更新任何模型参数。

    Returns:
        gradient_vectors:
            各客户端的平均服务器 LoRA 梯度向量。

        gradient_norms:
            各客户端梯度范数。

        cosine_similarity:
            梯度余弦相似度矩阵。

        global_gradient_vector:
            所有客户端联合数据对应的服务器 LoRA 梯度。

        weighted_client_gradient_vector:
            各客户端平均梯度按照样本数量加权后的结果。
    """

    num_clients = len(clients)

    # =====================================
    # 1. 检查输入
    # =====================================

    if num_clients == 0:
        raise ValueError(
            "At least one client is required."
        )

    if len(probe_loaders) != num_clients:
        raise ValueError(
            "probe_loaders length must match clients."
        )

    if getattr(criterion, "reduction", "mean") != "mean":
        raise ValueError(
            "criterion must use mean reduction."
        )

    device = torch.device(device)

    # =====================================
    # 2. 获取服务器 LoRA 参数
    # =====================================

    server_lora_parameters = (
        collect_server_lora_parameters(server)
    )

    parameter_numel = sum(
        p.numel()
        for p in server_lora_parameters
    )

    # =====================================
    # 3. 保存训练模式
    # =====================================

    client_modes = [
        client.training
        for client in clients
    ]

    server_mode = server.training

    for client in clients:
        client.eval()

    server.eval()

    # 每个客户端梯度的加权累积值
    gradient_sums = [None] * num_clients

    num_examples = [0] * num_clients

    # 全局梯度累积值
    global_gradient_sum = None
    total_examples = 0

    client_iterators = [
        iter(loader)
        for loader in probe_loaders
    ]

    try:

        with torch.enable_grad():

            # =====================================
            # 4. 同步读取各客户端 Probe Batch
            # =====================================

            while True:

                active_ids = []
                batches = []

                for client_id in range(num_clients):

                    try:
                        batch = next(
                            client_iterators[client_id]
                        )

                    except StopIteration:
                        continue

                    active_ids.append(client_id)
                    batches.append(batch)

                # 所有客户端数据均已读取完毕
                if not active_ids:
                    break

                # =====================================
                # 5. 客户端分别计算中间表示
                # =====================================

                hidden_states_list = []
                labels_list = []
                batch_sizes = []

                for client_id, batch in zip(
                    active_ids,
                    batches,
                ):

                    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                        raise ValueError(
                            "Each batch must contain (inputs, labels)."
                        )

                    x, labels = batch[0], batch[1]

                    x = x.to(device)
                    labels = labels.to(device)

                    hidden_states = clients[client_id](x)

                    hidden_states_list.append(
                        hidden_states.detach()
                    )

                    labels_list.append(labels)

                    batch_sizes.append(
                        labels.shape[0]
                    )

                # =====================================
                # 6. 拼接中间表示
                # =====================================

                hidden_states_cat = torch.cat(
                    hidden_states_list,
                    dim=0,
                )

                labels_cat = torch.cat(
                    labels_list,
                    dim=0,
                )

                # 同一份服务器输入
                server_input = (
                    hidden_states_cat
                    .detach()
                    .requires_grad_(True)
                )

                # 服务器只执行一次前向传播
                logits = server(server_input)

                # 按原始 Batch 大小拆分输出
                logits_list = torch.split(
                    logits,
                    batch_sizes,
                    dim=0,
                )

                # =====================================
                # 7. 分别计算各客户端的服务器梯度
                # =====================================

                for index, (
                    client_id,
                    client_logits,
                    labels,
                    batch_size,
                ) in enumerate(zip(
                    active_ids,
                    logits_list,
                    labels_list,
                    batch_sizes,
                )):

                    client_loss = criterion(
                        client_logits,
                        labels,
                    )

                    gradients = torch.autograd.grad(
                        outputs=client_loss,
                        inputs=server_lora_parameters,
                        retain_graph=True,
                        allow_unused=True,
                    )

                    gradient_vector = flatten_gradients(
                        gradients,
                        server_lora_parameters,
                    )

                    if gradient_sums[client_id] is None:

                        gradient_sums[client_id] = (
                            gradient_vector * batch_size
                        )

                    else:

                        gradient_sums[client_id] += (
                            gradient_vector * batch_size
                        )

                    num_examples[client_id] += batch_size

                # =====================================
                # 8. 计算拼接批次的整体梯度
                # =====================================

                global_loss = criterion(
                    logits,
                    labels_cat,
                )

                global_gradients = torch.autograd.grad(
                    outputs=global_loss,
                    inputs=server_lora_parameters,
                    retain_graph=False,
                    allow_unused=True,
                )

                global_gradient_vector = flatten_gradients(
                    global_gradients,
                    server_lora_parameters,
                )

                current_examples = sum(batch_sizes)

                if global_gradient_sum is None:

                    global_gradient_sum = (
                        global_gradient_vector * current_examples
                    )

                else:

                    global_gradient_sum += (
                        global_gradient_vector * current_examples
                    )

                total_examples += current_examples

    finally:

        # =====================================
        # 9. 恢复模型原来的训练模式
        # =====================================

        for client, was_training in zip(
            clients,
            client_modes,
        ):
            client.train(was_training)

        server.train(server_mode)

    # =====================================
    # 10. 检查 Probe Dataset
    # =====================================

    for client_id, count in enumerate(num_examples):

        if count == 0:
            raise ValueError(
                f"Client {client_id} has an empty probe dataset."
            )

    # =====================================
    # 11. 计算每个客户端的平均梯度
    # =====================================

    gradient_vectors = []

    for gradient_sum, count in zip(
        gradient_sums,
        num_examples,
    ):

        gradient_vectors.append(
            gradient_sum / count
        )

    gradient_matrix = torch.stack(
        gradient_vectors,
        dim=0,
    )

    # =====================================
    # 12. 计算梯度范数
    # =====================================

    gradient_norms = torch.linalg.vector_norm(
        gradient_matrix,
        ord=2,
        dim=1,
    )

    # =====================================
    # 13. 计算两两余弦相似度
    # =====================================

    gradient_norms = torch.linalg.vector_norm(
        gradient_matrix,
        ord=2,
        dim=1,
    )

    valid_gradient_mask = gradient_norms > 1e-12

    normalized_gradients = F.normalize(
        gradient_matrix,
        p=2,
        dim=1,
        eps=1e-12,
    )

    cosine_similarity = (
        normalized_gradients
        @ normalized_gradients.T
    )

    cosine_similarity[
        ~valid_gradient_mask, :
    ] = float("nan")

    cosine_similarity[
        :, ~valid_gradient_mask
    ] = float("nan")

    # =====================================
    # 14. 计算联合数据的平均梯度
    # =====================================

    global_gradient_vector = (
        global_gradient_sum / total_examples
    )

    # 根据样本数量加权客户端梯度
    weighted_client_gradient_vector = sum(
        (count / total_examples) * gradient
        for count, gradient in zip(
            num_examples,
            gradient_vectors,
        )
    )

    consistency_error = torch.linalg.vector_norm(
        global_gradient_vector
        - weighted_client_gradient_vector
    )

    return {
        "gradient_vectors": gradient_vectors,

        "gradient_norms": gradient_norms,

        "cosine_similarity": cosine_similarity,

        "num_examples": num_examples,

        "num_lora_parameter_tensors": len(
            server_lora_parameters
        ),

        "num_lora_parameter_elements": parameter_numel,

        "global_gradient_vector": global_gradient_vector,

        "weighted_client_gradient_vector": (
            weighted_client_gradient_vector
        ),

        "gradient_consistency_error": (
            consistency_error.item()
        ),

        "total_examples": total_examples,
    }