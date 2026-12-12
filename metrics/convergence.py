import math


class ConvergenceTracker:
    """
    基于训练损失的收敛判定器。

    判定规则：

        如果当前损失比历史最优损失至少下降 min_delta，
        视为有效改善，并重置计数器；

        否则计数器加一。

        当连续 patience 轮没有有效改善时，判定为收敛。

    patience 表示“连续多少轮没有改善后停止”，
    而不是总共允许的轮数。
    """

    def __init__(
        self,
        patience,
        min_delta=0.0,
    ):

        if (
            isinstance(patience, bool)
            or not isinstance(patience, int)
            or patience < 1
        ):
            raise ValueError(
                "patience must be a positive integer."
            )

        if (
            isinstance(min_delta, bool)
            or not isinstance(min_delta, (int, float))
            or not math.isfinite(min_delta)
            or min_delta < 0
        ):
            raise ValueError(
                "min_delta must be a non-negative finite number."
            )

        self.patience = patience
        self.min_delta = float(min_delta)

        self.best_loss = math.inf
        self.rounds_without_improvement = 0

    def update(self, loss):
        """
        输入当前轮损失，返回是否应该停止训练。
        """

        if isinstance(loss, bool) or not isinstance(
            loss, (int, float)
        ):
            raise ValueError(
                "loss must be a number."
            )

        loss = float(loss)

        if not math.isfinite(loss):
            raise ValueError(
                "loss must be finite."
            )

        # 有效改善：至少下降 min_delta
        if loss < self.best_loss - self.min_delta:

            self.best_loss = loss
            self.rounds_without_improvement = 0

            return False

        self.rounds_without_improvement += 1

        return (
            self.rounds_without_improvement
            >= self.patience
        )
