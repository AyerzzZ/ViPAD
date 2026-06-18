"""异常图聚合为图像级异常分数的工具。"""
import math
from typing import Literal

import torch

# Top-K 聚合默认比例，用于平衡峰值响应和响应面积。
DEFAULT_TOPK_RATIO = 0.01


def _validate_anomaly_map(anomaly_map: torch.Tensor) -> torch.Tensor:
    """
    检查异常图维度，并转为浮点张量。
    """
    if anomaly_map.dim() not in (2, 3):
        raise ValueError(
            f"anomaly_map 必须是 2D 或 3D 张量，当前形状为 {tuple(anomaly_map.shape)}"
        )
    return anomaly_map if anomaly_map.is_floating_point() else anomaly_map.float()


def reduce_anomaly_map(
    anomaly_map: torch.Tensor,
    mode: Literal["topk_mean", "softmax", "mean"] = "topk_mean",
    topk_ratio: float = DEFAULT_TOPK_RATIO,
    temperature: float = 0.1,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    将异常图聚合为可反传的标量分数。

    mode 支持 topk_mean、softmax 和 mean。
    """
    anomaly_map = _validate_anomaly_map(anomaly_map)
    if anomaly_map.dim() == 2:
        flat_map = anomaly_map.reshape(1, -1)
        squeeze_output = True
    else:
        flat_map = anomaly_map.reshape(anomaly_map.shape[0], -1)
        squeeze_output = False

    if mode == "topk_mean":
        ratio = float(topk_ratio)
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"topk_ratio 必须位于 (0, 1]，当前为 {topk_ratio}")
        num_elements = flat_map.shape[-1]
        k = max(1, int(math.ceil(num_elements * ratio)))
        topk_values = torch.topk(flat_map, k, dim=-1).values
        scores = topk_values.mean(dim=-1)
    elif mode == "softmax":
        temp = max(temperature, eps)
        weights = torch.softmax(flat_map / temp, dim=-1)
        scores = (weights * flat_map).sum(dim=-1)
    elif mode == "mean":
        scores = flat_map.mean(dim=-1)
    else:
        raise ValueError(f"不支持的聚合方式: {mode}")

    return scores.squeeze(0) if squeeze_output else scores


__all__ = ["reduce_anomaly_map", "DEFAULT_TOPK_RATIO"]
