"""指标计算与 CSV 保存工具。"""

import csv
import os

import numpy as np
from skimage import measure
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
from tabulate import tabulate


def _has_binary_classes(labels):
    return labels.size > 0 and np.unique(labels).size >= 2


def _safe_roc_auc(labels, scores):
    return roc_auc_score(labels, scores) if _has_binary_classes(labels) else 0.0


def _safe_average_precision(labels, scores):
    return average_precision_score(labels, scores) if _has_binary_classes(labels) else 0.0


def _safe_f1_from_pr(labels, scores):
    if not _has_binary_classes(labels):
        return 0.0
    precisions, recalls, _ = precision_recall_curve(labels, scores)
    return np.max(2 * (precisions * recalls) / (precisions + recalls + 1e-8))


def cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3):
    """计算 AUPRO，默认主流程未启用，避免显著增加测试耗时。"""
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = np.min(amaps), np.max(amaps)
    delta = (max_th - min_th) / max_step
    pros, fprs = [], []

    for th in np.arange(min_th, max_th, delta):
        binary_amaps[:] = amaps > th
        pro = []
        for i in range(len(amaps)):
            mask = masks[i]
            amap = binary_amaps[i]
            if np.sum(mask) == 0:
                continue
            labeled_mask = measure.label(mask)
            for region in measure.regionprops(labeled_mask):
                coords = region.coords
                tp = np.sum(amap[coords[:, 0], coords[:, 1]])
                pro.append(tp / region.area)

        pros.append(np.mean(pro) if pro else 0)
        fp = np.sum(binary_amaps * (1 - masks))
        total_fp_pixels = np.sum(1 - masks)
        fprs.append(fp / total_fp_pixels if total_fp_pixels != 0 else 0)

    pros, fprs = np.array(pros), np.array(fprs)
    valid = fprs <= expect_fpr
    if not np.any(valid):
        return 0.0

    fpr_valid = fprs[valid]
    pro_valid = pros[valid]
    if len(fpr_valid) < 2:
        return 0.0

    fpr_norm = (fpr_valid - fpr_valid.min()) / (fpr_valid.max() - fpr_valid.min())
    return auc(fpr_norm, pro_valid)


def compute_metrics(results, obj_list, logger, log_table=True):
    """按类别计算像素级和图像级指标，并追加均值行。"""
    table_rows = []

    for obj in obj_list:
        obj_data = results[obj]
        if not obj_data["imgs_masks"]:
            continue

        # 像素级数据。
        gt_px, pr_px = [], []
        masks, amaps = [], []
        for mask_batch, anomaly_map_batch in zip(obj_data["imgs_masks"], obj_data["anomaly_maps"]):
            mask_np = mask_batch.squeeze().cpu().numpy()
            amap_np = anomaly_map_batch.squeeze().cpu().numpy()
            gt_px.extend(mask_np.flatten())
            pr_px.extend(amap_np.flatten())
            masks.append(mask_np)
            amaps.append(amap_np)

        gt_px = np.array(gt_px)
        pr_px = np.array(pr_px)
        masks = np.stack(masks)
        amaps = np.stack(amaps)

        # 图像级数据。
        gt_sp = np.array(obj_data["gt_sp"])
        pr_sp = np.array(obj_data["pr_sp"])

        # 计算指标。
        pixel_auroc = _safe_roc_auc(gt_px, pr_px)
        pixel_ap = _safe_average_precision(gt_px, pr_px)
        pixel_aupro = 0
        sample_auroc = _safe_roc_auc(gt_sp, pr_sp)
        sample_ap = _safe_average_precision(gt_sp, pr_sp)
        pixel_f1 = _safe_f1_from_pr(gt_px, pr_px)
        sample_f1 = _safe_f1_from_pr(gt_sp, pr_sp)

        table_rows.append([
            obj,
            f"{pixel_auroc * 100:.1f}",
            f"{pixel_f1 * 100:.1f}",
            f"{pixel_ap * 100:.1f}",
            f"{pixel_aupro * 100:.1f}",
            f"{sample_auroc * 100:.1f}",
            f"{sample_f1 * 100:.1f}",
            f"{sample_ap * 100:.1f}",
        ])

    if len(table_rows) == 0:
        return None

    # 计算均值行。
    numeric_data = [[float(value.strip("%")) for value in row[1:]] for row in table_rows]
    mean_values = [f"{value:.1f}" for value in np.array(numeric_data).mean(axis=0)]
    table_rows.append(["Mean"] + mean_values)

    headers = [
        "Class", "Pixel-AUROC", "Pixel-F1", "Pixel-AP", "Pixel-AUPRO",
        "Sample-AUROC", "Sample-F1", "Sample-AP",
    ]
    if log_table:
        logger.info("\n%s", tabulate(table_rows, headers=headers, tablefmt="pipe"))
    return headers, table_rows


def save_metrics_csv(headers, rows, save_path):
    """将类别指标和均值指标保存为 CSV 文件。"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"指标 CSV 已保存到: {save_path}")
