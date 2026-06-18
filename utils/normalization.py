"""异常检测结果的归一化工具。"""
import torch
import numpy as np


def normalize_anomaly_maps_per_image(anomaly_maps):
    """
    对每张异常图独立归一化到 [0, 1]，主要用于可视化。
    """
    normalized_maps = []

    for i, map_tensor in enumerate(anomaly_maps):
        # 当前图的最小值和最大值。
        map_min = map_tensor.min().item()
        map_max = map_tensor.max().item()

        # 归一化到 [0, 1]。
        if map_max > map_min:
            normalized_map = (map_tensor - map_min) / (map_max - map_min)
        else:
            # 所有值相同时置零。
            normalized_map = torch.zeros_like(map_tensor)

        normalized_maps.append(normalized_map)

    print(f"已完成 {len(anomaly_maps)} 张异常图的逐图归一化")
    return normalized_maps


def normalize_anomaly_maps_by_class(anomaly_maps, cls_names):
    """
    按类别统计 min/max，再对同类异常图做统一归一化。
    """
    # 按类别整理异常图。
    class_maps = {}
    for i, cls_name in enumerate(cls_names):
        if cls_name not in class_maps:
            class_maps[cls_name] = {'maps': [], 'indices': []}
        class_maps[cls_name]['maps'].append(anomaly_maps[i])
        class_maps[cls_name]['indices'].append(i)

    # 为每个类别计算归一化参数并应用。
    normalized_maps = [None] * len(anomaly_maps)

    for cls_name, data in class_maps.items():
        maps = data['maps']
        indices = data['indices']

        # 合并同类异常图的所有像素，计算全局 min/max。
        all_values = []
        for map_tensor in maps:
            all_values.extend(map_tensor.flatten().numpy())

        global_min = np.min(all_values)
        global_max = np.max(all_values)

        print(f"  {cls_name}: 原始范围 [{global_min:.3f}, {global_max:.3f}]")

        # 归一化该类别下的每张异常图。
        for map_tensor, idx in zip(maps, indices):
            if global_max > global_min:
                normalized_map = (map_tensor - global_min) / (global_max - global_min)
            else:
                # 所有值相同时置零。
                normalized_map = torch.zeros_like(map_tensor)

            normalized_maps[idx] = normalized_map

    print(f"已完成 {len(class_maps)} 个类别的异常图归一化")
    return normalized_maps


def normalize_classification_scores_by_class(classification_scores, cls_names):
    """
    按类别对图像级异常分数归一化。
    """
    # 按类别整理图像级分数。
    class_scores = {}
    for i, cls_name in enumerate(cls_names):
        if cls_name not in class_scores:
            class_scores[cls_name] = {'scores': [], 'indices': []}
        class_scores[cls_name]['scores'].append(classification_scores[i])
        class_scores[cls_name]['indices'].append(i)

    # 为每个类别计算归一化参数并应用。
    normalized_scores = [None] * len(classification_scores)

    for cls_name, data in class_scores.items():
        scores = np.array(data['scores'])
        indices = data['indices']

        score_min = np.min(scores)
        score_max = np.max(scores)

        print(f"  {cls_name}: 图像级分数原始范围 [{score_min:.3f}, {score_max:.3f}]")

        # 归一化该类别下的每个图像级分数。
        for score, idx in zip(scores, indices):
            if score_max > score_min:
                normalized_score = (score - score_min) / (score_max - score_min)
            else:
                # 所有值相同时置为 0.5。
                normalized_score = 0.5

            normalized_scores[idx] = normalized_score

    print(f"已完成 {len(class_scores)} 个类别的图像级分数归一化")
    return normalized_scores
