import torch


def flatten_trainable_parameters(module):
    """
    将一个模块所有 requires_grad=True 的参数展平并拼接。

    返回值放在 CPU 上，避免把 GPU 参数长期保存在显存里。
    """

    tensors = [
        parameter.detach().reshape(-1).float().cpu()
        for parameter in module.parameters()
        if parameter.requires_grad
    ]

    if not tensors:
        raise ValueError(
            "Module has no trainable parameters."
        )

    return torch.cat(tensors)


def cosine_similarity(vector_a, vector_b):
    """
    计算两个向量的余弦相似度。

    任一向量的范数接近 0 时返回 None。
    """

    if vector_a.shape != vector_b.shape:
        raise ValueError(
            "Vectors must have the same shape."
        )

    norm_a = torch.linalg.vector_norm(vector_a)
    norm_b = torch.linalg.vector_norm(vector_b)

    if (
        float(norm_a) <= 1e-12
        or float(norm_b) <= 1e-12
    ):
        return None

    similarity = torch.dot(vector_a, vector_b)

    similarity = similarity / (norm_a * norm_b)

    return float(similarity)


def mean_client_cosine(vectors_a, vectors_b):
    """
    逐客户端计算余弦相似度后取均值。

    任一客户端无法计算时跳过该客户端；
    全部无法计算时返回 None。
    """

    if len(vectors_a) != len(vectors_b):
        raise ValueError(
            "Client vector lists must have the same length."
        )

    similarities = []

    for vector_a, vector_b in zip(vectors_a, vectors_b):

        similarity = cosine_similarity(
            vector_a,
            vector_b,
        )

        if similarity is not None:
            similarities.append(similarity)

    if not similarities:
        return None

    return sum(similarities) / len(similarities)
