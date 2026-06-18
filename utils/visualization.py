"""可视化工具：导出原图、GT 掩码、热力图对比图，并生成分数分析图。"""

import csv
import os
import re

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import warnings


# 配置字体，避免中文环境下的绘图告警。
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


def _safe_filename(value, max_len=160):
    value = str(value).replace("\\", "_").replace("/", "_")
    value = re.sub(r"[^A-Za-z0-9_.=-]+", "_", value)
    return value[:max_len].strip("._") or "sample"


def _prepare_image_uint8(original_image):
    img = original_image.squeeze().cpu().numpy()
    if img.ndim == 3 and img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))
    img_min, img_max = img.min(), img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)
    else:
        img = np.zeros_like(img)
    return (img * 255).clip(0, 255).astype(np.uint8)


def _prepare_heatmap_uint8(anomaly_map, target_shape):
    amap = anomaly_map.squeeze().cpu().numpy()
    amap_min, amap_max = amap.min(), amap.max()
    if amap_max > amap_min:
        amap = (amap - amap_min) / (amap_max - amap_min)
    else:
        amap = np.zeros_like(amap)
    amap_uint8 = (amap * 255).clip(0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(amap_uint8, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    if heatmap.shape[:2] != target_shape[:2]:
        heatmap = cv2.resize(heatmap, (target_shape[1], target_shape[0]))
    return heatmap


def _prepare_gt_uint8(gt_mask, target_shape):
    gt = gt_mask.squeeze().cpu().numpy()
    gt = (gt > 0.5).astype(np.uint8) * 255
    if gt.shape[:2] != target_shape[:2]:
        gt = cv2.resize(gt, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.stack([gt, gt, gt], axis=-1)


def _make_original_gt_heatmap_comparison(image_uint8, gt_uint8, heatmap_uint8):
    overlay = cv2.addWeighted(heatmap_uint8, 0.5, image_uint8, 0.5, 0)
    separator = np.full((image_uint8.shape[0], 8, 3), 255, dtype=np.uint8)
    return np.concatenate([image_uint8, separator, gt_uint8, separator, overlay], axis=1)


def export_per_image_heatmaps_and_scores(original_images, anomaly_maps, gt_masks, classification_scores,
                                         cls_names, img_paths, anomaly_labels,
                                         dataset_name, save_dir):
    """
    为每张测试图导出三列对比图：左侧原图，中间 GT，右侧热力图叠加结果。

    同时生成逐图异常分数 CSV，便于后续筛选和复查样本。
    """
    heatmap_root = os.path.join(save_dir, "heatmaps", dataset_name)
    os.makedirs(heatmap_root, exist_ok=True)

    rows = []
    for idx, (image, anomaly_map, gt_mask, score, cls_name, img_path, label) in enumerate(
        zip(original_images, anomaly_maps, gt_masks, classification_scores, cls_names, img_paths, anomaly_labels)
    ):
        label_name = "anomaly" if int(label) == 1 else "normal"
        cls_dir = os.path.join(heatmap_root, _safe_filename(cls_name))
        os.makedirs(cls_dir, exist_ok=True)

        source_stem = os.path.splitext(os.path.basename(img_path))[0]
        filename = _safe_filename(f"{idx:06d}_score_{float(score):.6f}_{label_name}_{source_stem}") + ".png"
        heatmap_path = os.path.join(cls_dir, filename)

        img_uint8 = _prepare_image_uint8(image)
        gt_uint8 = _prepare_gt_uint8(gt_mask, img_uint8.shape)
        heatmap = _prepare_heatmap_uint8(anomaly_map, img_uint8.shape)
        comparison = _make_original_gt_heatmap_comparison(img_uint8, gt_uint8, heatmap)
        cv2.imwrite(heatmap_path, cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))

        rows.append({
            "index": idx,
            "dataset": dataset_name,
            "class_name": cls_name,
            "anomaly_label": int(label),
            "label_name": label_name,
            "anomaly_score": float(score),
            "image_path": img_path,
            "heatmap_path": heatmap_path,
        })

    csv_path = os.path.join(save_dir, f"{dataset_name}_anomaly_scores.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as csv_file:
        fieldnames = [
            "index", "dataset", "class_name", "anomaly_label", "label_name",
            "anomaly_score", "image_path", "heatmap_path"
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"已保存 {len(rows)} 张原图/GT/热力图对比图到: {heatmap_root}")
    print(f"逐图异常分数 CSV 已保存到: {csv_path}")
    return csv_path, heatmap_root


def visualize_anomaly_results(original_images, anomaly_maps, gt_masks,
                              classification_scores, cls_names, img_paths,
                              anomaly_labels, dataset_name, save_dir):
    """供可选分析模式使用，复用当前三列对比图导出格式。"""
    return export_per_image_heatmaps_and_scores(
        original_images, anomaly_maps, gt_masks, classification_scores,
        cls_names, img_paths, anomaly_labels, dataset_name, save_dir
    )


def generate_overall_analysis_chart(normal_scores, anomaly_scores, class_stats, save_dir):
    """生成整体分数分布、样本数量和分类偏向分析图。"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    if len(normal_scores) > 0 and len(anomaly_scores) > 0:
        axes[0, 0].hist(normal_scores, bins=30, alpha=0.7, label=f"Normal ({len(normal_scores)})", color="blue")
        axes[0, 0].hist(anomaly_scores, bins=30, alpha=0.7, label=f"Anomaly ({len(anomaly_scores)})", color="red")
        axes[0, 0].set_xlabel("异常分数")
        axes[0, 0].set_ylabel("频数")
        axes[0, 0].set_title("整体分数分布")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

    class_names = [stat["name"] for stat in class_stats]
    normal_counts = [stat["normal_count"] for stat in class_stats]
    anomaly_counts = [stat["anomaly_count"] for stat in class_stats]

    x = np.arange(len(class_names))
    width = 0.35
    axes[0, 1].bar(x - width / 2, normal_counts, width, label="Normal", alpha=0.7, color="blue")
    axes[0, 1].bar(x + width / 2, anomaly_counts, width, label="Anomaly", alpha=0.7, color="red")
    axes[0, 1].set_xlabel("类别")
    axes[0, 1].set_ylabel("样本数")
    axes[0, 1].set_title("各类别样本数量")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(class_names, rotation=45)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    normal_means = [np.mean(stat["normal_scores"]) if len(stat["normal_scores"]) > 0 else 0 for stat in class_stats]
    anomaly_means = [np.mean(stat["anomaly_scores"]) if len(stat["anomaly_scores"]) > 0 else 0 for stat in class_stats]

    axes[1, 0].bar(x - width / 2, normal_means, width, label="Normal", alpha=0.7, color="blue")
    axes[1, 0].bar(x + width / 2, anomaly_means, width, label="Anomaly", alpha=0.7, color="red")
    axes[1, 0].set_xlabel("类别")
    axes[1, 0].set_ylabel("平均分数")
    axes[1, 0].set_title("各类别平均异常分数")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(class_names, rotation=45)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    anomaly_ratios = [stat["anomaly_ratio"] for stat in class_stats]
    colors = ["red" if ratio > 0.5 else "blue" for ratio in anomaly_ratios]
    axes[1, 1].barh(range(len(class_names)), anomaly_ratios, color=colors, alpha=0.7)
    axes[1, 1].set_yticks(range(len(class_names)))
    axes[1, 1].set_yticklabels(class_names)
    axes[1, 1].set_xlabel("预测为异常的比例")
    axes[1, 1].set_title("按类别统计的分类偏向")
    axes[1, 1].axvline(x=0.5, color="black", linestyle="--", alpha=0.5)
    axes[1, 1].grid(True, alpha=0.3)

    for i, ratio in enumerate(anomaly_ratios):
        axes[1, 1].text(ratio + 0.01, i, f"{ratio:.3f}", va="center")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "classification_overall_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()


def generate_class_wise_analysis_charts(class_stats, save_dir):
    """为每个类别生成详细分数分析图。"""
    for stat in class_stats:
        cls_name = stat["name"]
        normal_scores = stat["normal_scores"]
        anomaly_scores = stat["anomaly_scores"]
        all_scores = stat["all_scores"]

        if len(all_scores) == 0:
            continue

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f"类别: {cls_name} - 详细分析", fontsize=16)

        if len(normal_scores) > 0:
            axes[0, 0].hist(normal_scores, bins=20, alpha=0.7, label=f"Normal ({len(normal_scores)})", color="blue")
        if len(anomaly_scores) > 0:
            axes[0, 0].hist(anomaly_scores, bins=20, alpha=0.7, label=f"Anomaly ({len(anomaly_scores)})", color="red")
        axes[0, 0].set_xlabel("异常分数")
        axes[0, 0].set_ylabel("频数")
        axes[0, 0].set_title("分数分布")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        data_to_plot = []
        labels_plot = []
        if len(normal_scores) > 0:
            data_to_plot.append(normal_scores)
            labels_plot.append("Normal")
        if len(anomaly_scores) > 0:
            data_to_plot.append(anomaly_scores)
            labels_plot.append("Anomaly")
        if data_to_plot:
            box_plot = axes[0, 1].boxplot(data_to_plot, tick_labels=labels_plot, patch_artist=True)
            for patch, color in zip(box_plot["boxes"], ["lightblue", "lightcoral"][:len(box_plot["boxes"])]):
                patch.set_facecolor(color)
            axes[0, 1].set_ylabel("异常分数")
            axes[0, 1].set_title("箱线图")
            axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(range(len(all_scores)), all_scores, "o-", markersize=3, alpha=0.7)
        axes[1, 0].axhline(y=0.0, color="red", linestyle="--", alpha=0.5, label="阈值=0.0")
        axes[1, 0].set_xlabel("样本序号")
        axes[1, 0].set_ylabel("异常分数")
        axes[1, 0].set_title("样本分数序列")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].axis("off")
        info_text = f"""
类别: {cls_name}
样本总数: {len(all_scores)}
正常样本: {len(normal_scores)}
异常样本: {len(anomaly_scores)}
平均分数: {np.mean(all_scores):.3f}
标准差: {np.std(all_scores):.3f}
最小值: {np.min(all_scores):.3f}
最大值: {np.max(all_scores):.3f}
异常预测比例: {stat["anomaly_ratio"]:.3f}
偏向: {stat["bias"]}
        """
        axes[1, 1].text(
            0.1, 0.9, info_text.strip(), transform=axes[1, 1].transAxes,
            fontsize=10, verticalalignment="top", fontfamily="monospace"
        )

        plt.tight_layout()
        filename = _safe_filename(f"classification_{cls_name}_analysis") + ".png"
        plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches="tight")
        plt.close()

        print(f"已保存类别 {cls_name} 的详细分析图")
