"""异常检测评估与分数统计工具。"""
import os
import numpy as np
import torch
from .visualization import generate_overall_analysis_chart, generate_class_wise_analysis_charts
from .scoring import reduce_anomaly_map, DEFAULT_TOPK_RATIO


def get_classification_from_segmentation(all_anomaly_maps, all_cls_names, results=None,
                                        normalized_cls_scores=None, weight=0.0,
                                        topk_ratio=DEFAULT_TOPK_RATIO,
                                        verbose=True):
    """
    从像素级异常图得到图像级异常分数，并返回可视化用的归一化异常图。

    当传入 results 时，会同步更新其中的图像级预测分数，供指标计算使用。
    """
    from .normalization import normalize_anomaly_maps_per_image

    # 第一步：直接使用原始异常图计算图像级异常分数。
    if verbose:
        print("\n正在使用原始异常图计算图像级异常分数...")
    classification_scores = compute_and_fuse_scores(
        all_anomaly_maps, normalized_cls_scores, weight, topk_ratio, verbose
    )

    # 第二步：按图归一化异常图，仅用于可视化。
    if verbose:
        print("\n正在归一化异常图，用于可视化...")
    normalized_anomaly_maps = normalize_anomaly_maps_per_image(all_anomaly_maps)

    # 第三步：更新 results 中的图像级预测分数。
    if results is not None:
        if verbose:
            print("\n正在更新指标计算所需的图像级预测分数...")
        update_results_with_fused_scores(results, classification_scores, all_cls_names, verbose)

    return classification_scores, normalized_anomaly_maps


def compute_and_fuse_scores(anomaly_maps, normalized_cls_scores=None, weight=0.5,
                            topk_ratio=DEFAULT_TOPK_RATIO,
                            verbose=True):
    """
    计算异常图聚合分数，并可选地与已有分类分数融合。
    """
    # 使用 Top-K 均值聚合异常图，降低大面积背景噪声影响。
    seg_scores = []

    for anomaly_map in anomaly_maps:
        reduced_score = reduce_anomaly_map(anomaly_map, mode="topk_mean", topk_ratio=topk_ratio)
        seg_scores.append(reduced_score.item())

    if verbose:
        print(f"已计算 {len(seg_scores)} 个样本的异常图聚合分数 (Top-K ratio={topk_ratio:.3f})")

    # 没有额外分类分数时，直接返回异常图聚合分数。
    if normalized_cls_scores is None or weight == 0:
        if verbose:
            print(f"仅使用异常图聚合分数 (weight={weight})")
            seg_mean = np.mean(seg_scores)
            seg_std = np.std(seg_scores)
            seg_min = np.min(seg_scores)
            seg_max = np.max(seg_scores)
            print(f"  异常图分数统计: mean={seg_mean:.3f}, std={seg_std:.3f}, min={seg_min:.3f}, max={seg_max:.3f}")
        return seg_scores

    # 融合外部分数和异常图聚合分数。
    if len(normalized_cls_scores) != len(seg_scores):
        raise ValueError(f"分类分数数量 ({len(normalized_cls_scores)}) 与异常图分数数量 ({len(seg_scores)}) 不一致")

    fused_scores = []

    for cls_score, seg_score in zip(normalized_cls_scores, seg_scores):
        # 融合公式：weight * 分类分数 + (1 - weight) * 异常图分数。
        fused_score = weight * cls_score + (1 - weight) * seg_score
        fused_scores.append(fused_score)

    # 输出融合后的统计信息。
    cls_mean = np.mean(normalized_cls_scores)
    seg_mean = np.mean(seg_scores)
    fused_mean = np.mean(fused_scores)

    if verbose:
        print(f"已融合 {len(fused_scores)} 个样本的分数 (weight={weight})")
        print(f"  分类分数均值: {cls_mean:.3f}")
        print(f"  异常图分数均值: {seg_mean:.3f}")
        print(f"  融合分数均值: {fused_mean:.3f}")

    return fused_scores


def update_results_with_fused_scores(results, fused_scores, cls_names, verbose=True):
    """
    用融合后的图像级分数更新 results，供指标计算使用。
    """
    # 按类别整理图像级分数。
    class_fused_scores = {}
    for i, cls_name in enumerate(cls_names):
        if cls_name not in class_fused_scores:
            class_fused_scores[cls_name] = []
        class_fused_scores[cls_name].append(fused_scores[i])

    # 将每个类别的分数写回 results。
    updated_count = 0
    for cls_name, scores in class_fused_scores.items():
        if cls_name in results:
            # 转为张量后替换原图像级预测分数。
            fused_tensor = torch.tensor(scores, dtype=torch.float32)
            results[cls_name]['pr_sp'] = fused_tensor
            updated_count += len(scores)

    if verbose:
        print(f"已更新 {len(class_fused_scores)} 个类别、共 {updated_count} 个样本的图像级预测分数")


def analyze_classification_distribution(classification_scores, cls_names, anomaly_labels, save_dir):
    """
    分析图像级异常分数分布，并按类别生成统计图。
    """
    os.makedirs(save_dir, exist_ok=True)

    # 转成 numpy，便于统计。
    scores = np.array(classification_scores)
    labels = np.array(anomaly_labels)

    # 按类别整理正常/异常样本分数。
    class_data = {}
    for i, cls_name in enumerate(cls_names):
        if cls_name not in class_data:
            class_data[cls_name] = {'normal_scores': [], 'anomaly_scores': [], 'all_scores': []}
        class_data[cls_name]['all_scores'].append(scores[i])
        if labels[i] == 0:
            class_data[cls_name]['normal_scores'].append(scores[i])
        else:
            class_data[cls_name]['anomaly_scores'].append(scores[i])

    # 输出整体统计。
    normal_scores = scores[labels == 0]
    anomaly_scores = scores[labels == 1]

    print("\n图像级异常分数分布分析:")
    print(f"样本总数: {len(scores)}")
    print(f"正常样本: {len(normal_scores)} ({len(normal_scores)/len(scores)*100:.1f}%)")
    print(f"异常样本: {len(anomaly_scores)} ({len(anomaly_scores)/len(scores)*100:.1f}%)")

    if len(normal_scores) > 0:
        print("\n正常样本分数统计:")
        print(f"  均值: {normal_scores.mean():.3f}, 标准差: {normal_scores.std():.3f}")
        print(f"  最小值: {normal_scores.min():.3f}, 最大值: {normal_scores.max():.3f}")
        print(f"  中位数: {np.median(normal_scores):.3f}")

    if len(anomaly_scores) > 0:
        print("\n异常样本分数统计:")
        print(f"  均值: {anomaly_scores.mean():.3f}, 标准差: {anomaly_scores.std():.3f}")
        print(f"  最小值: {anomaly_scores.min():.3f}, 最大值: {anomaly_scores.max():.3f}")
        print(f"  中位数: {np.median(anomaly_scores):.3f}")

    # 按类别输出详细统计。
    print("\n按类别详细分析:")
    threshold = 0.0
    class_stats = []

    for cls_name in sorted(class_data.keys()):
        data = class_data[cls_name]
        normal_scores_cls = np.array(data['normal_scores'])
        anomaly_scores_cls = np.array(data['anomaly_scores'])
        all_scores_cls = np.array(data['all_scores'])

        total_samples = len(all_scores_cls)
        normal_count = len(normal_scores_cls)
        anomaly_count = len(anomaly_scores_cls)

        # 统计当前阈值下的分类偏向。
        predicted_anomaly = all_scores_cls > threshold
        anomaly_ratio = np.mean(predicted_anomaly)
        bias = "偏异常" if anomaly_ratio > 0.5 else "偏正常"

        print(f"\n类别 {cls_name}:")
        print(f"   样本总数: {total_samples}")
        print(f"   正常: {normal_count} ({normal_count/total_samples*100:.1f}%), 异常: {anomaly_count} ({anomaly_count/total_samples*100:.1f}%)")

        if len(normal_scores_cls) > 0:
            print(f"   正常样本分数: mean={normal_scores_cls.mean():.3f}, std={normal_scores_cls.std():.3f}")
        if len(anomaly_scores_cls) > 0:
            print(f"   异常样本分数: mean={anomaly_scores_cls.mean():.3f}, std={anomaly_scores_cls.std():.3f}")

        print(f"   分类偏向: {anomaly_ratio:.3f} ({bias})")

        class_stats.append({
            'name': cls_name,
            'total': total_samples,
            'normal_count': normal_count,
            'anomaly_count': anomaly_count,
            'normal_scores': normal_scores_cls,
            'anomaly_scores': anomaly_scores_cls,
            'all_scores': all_scores_cls,
            'anomaly_ratio': anomaly_ratio,
            'bias': bias
        })

    # 生成整体分析图。
    generate_overall_analysis_chart(normal_scores, anomaly_scores, class_stats, save_dir)

    # 为每个类别生成详细分析图。
    generate_class_wise_analysis_charts(class_stats, save_dir)

    # 输出分类偏向汇总。
    print(f"\n分类偏向汇总 (threshold={threshold}):")
    print(f"{'类别':<15} {'样本数':<8} {'异常比例':<12} {'偏向'}")
    print("-" * 50)

    # 按异常比例从高到低排序。
    sorted_stats = sorted(class_stats, key=lambda x: x['anomaly_ratio'], reverse=True)
    for stat in sorted_stats:
        print(f"{stat['name']:<15} {stat['total']:<8} {stat['anomaly_ratio']:<12.3f} {stat['bias']}")

    overall_anomaly_ratio = np.mean(scores > threshold)
    overall_bias = "偏异常" if overall_anomaly_ratio > 0.5 else "偏正常"
    print(f"{'整体':<15} {len(scores):<8} {overall_anomaly_ratio:<12.3f} {overall_bias}")

    print(f"\n分析图已保存到: {save_dir}/")
