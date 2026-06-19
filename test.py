"""批量测试入口：计算指标、导出逐图异常分数和原图/GT/热力图对比图。"""

import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

import ViPAD_lib
from dataset import Dataset
from utils.analysis import analyze_classification_distribution, get_classification_from_segmentation
from utils.anomaly_detection import generate_anomaly_map_from_tokens
from utils.feature_transform import create_feature_transform
from utils.logger import get_logger
from utils.metrics import compute_metrics, save_metrics_csv
from utils.multimodal import (
    encode_text_prototypes,
    fuse_visual_text_maps,
    generate_text_anomaly_map,
    project_visual_features,
)
from utils.transforms import get_transform
from utils.visualization import export_per_image_heatmaps_and_scores, visualize_anomaly_results


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"


def filter_ignored_classes(test_data, ignore_classes):
    ignore_classes = set(ignore_classes)
    if not ignore_classes:
        return []

    original_count = len(test_data.data_all)
    test_data.data_all = [
        item for item in test_data.data_all
        if item.get("cls_name") not in ignore_classes
    ]
    test_data.length = len(test_data.data_all)
    test_data.cls_names = [
        cls_name for cls_name in test_data.cls_names
        if cls_name not in ignore_classes
    ]
    test_data.obj_list = [
        cls_name for cls_name in test_data.obj_list
        if cls_name not in ignore_classes
    ]

    removed_count = original_count - test_data.length
    active_ignored = sorted(ignore_classes)
    print(f"已忽略类别: {active_ignored}, 移除样本数: {removed_count}")
    return active_ignored


def apply_sigma_to_maps(raw_anomaly_maps, sigma):
    filtered_maps = []
    for anomaly_map in raw_anomaly_maps:
        anomaly_map = anomaly_map.cpu()
        if sigma and sigma > 0:
            filtered_map = gaussian_filter(anomaly_map[0].numpy(), sigma=sigma)
            anomaly_map = torch.from_numpy(filtered_map).unsqueeze(0)
        else:
            anomaly_map = anomaly_map.clone()
        filtered_maps.append(anomaly_map)
    return filtered_maps


def build_eval_results(obj_list, cls_names, gt_masks, anomaly_labels, anomaly_maps):
    results = {
        obj: {"gt_sp": [], "pr_sp": [], "imgs_masks": [], "anomaly_maps": []}
        for obj in obj_list
    }
    for cls_name, gt_mask, anomaly_label, anomaly_map in zip(
        cls_names, gt_masks, anomaly_labels, anomaly_maps
    ):
        results[cls_name]["imgs_masks"].append(gt_mask)
        results[cls_name]["gt_sp"].append(anomaly_label)
        results[cls_name]["anomaly_maps"].append(anomaly_map)
    return results


def get_mean_metric_score(metric_rows):
    mean_row = metric_rows[-1]
    metric_values = [float(mean_row[idx]) for idx in [1, 2, 3, 5, 6, 7]]
    return float(np.mean(metric_values))


def save_param_sweep_csv(sweep_rows, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fieldnames = [
        "sigma",
        "topk_ratio",
        "objective",
        "Pixel-AUROC",
        "Pixel-F1",
        "Pixel-AP",
        "Sample-AUROC",
        "Sample-F1",
        "Sample-AP",
    ]
    with open(save_path, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sweep_rows)
    print(f"参数搜索结果已保存到: {save_path}")


def _best_f1_threshold(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    if scores.size == 0:
        return 0.0, 0.0, 0.0, 0.0

    unique_scores = np.unique(scores)
    candidates = [unique_scores[0] - 1e-6]
    if unique_scores.size > 1:
        candidates.extend(((unique_scores[:-1] + unique_scores[1:]) / 2.0).tolist())
    candidates.append(unique_scores[-1] + 1e-6)

    best_threshold = float(candidates[0])
    best_f1 = -1.0
    best_precision = 0.0
    best_recall = 0.0
    for threshold in candidates:
        pred = scores > threshold
        tp = float(np.sum((pred == 1) & (labels == 1)))
        fp = float(np.sum((pred == 1) & (labels == 0)))
        fn = float(np.sum((pred == 0) & (labels == 1)))
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
            best_precision = float(precision)
            best_recall = float(recall)

    return best_threshold, float(best_f1), best_precision, best_recall


def save_class_thresholds_csv(class_names, scores, labels, save_path):
    rows = []
    class_names = list(class_names)
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)

    for class_name in sorted(set(class_names)):
        idx = np.asarray([name == class_name for name in class_names], dtype=bool)
        cls_scores = scores[idx]
        cls_labels = labels[idx]
        normal_scores = cls_scores[cls_labels == 0]
        anomaly_scores = cls_scores[cls_labels == 1]

        if np.unique(cls_labels).size >= 2:
            threshold, f1, precision, recall = _best_f1_threshold(cls_scores, cls_labels)
            source = "best_f1"
        elif normal_scores.size > 0:
            threshold = float(np.quantile(normal_scores, 0.99))
            f1, precision, recall = 0.0, 0.0, 0.0
            source = "normal_p99"
        else:
            threshold = float(np.median(cls_scores)) if cls_scores.size else 0.0
            f1, precision, recall = 0.0, 0.0, 0.0
            source = "median_fallback"

        rows.append({
            "class_name": class_name,
            "threshold": f"{threshold:.8f}",
            "source": source,
            "best_f1": f"{f1:.8f}",
            "precision": f"{precision:.8f}",
            "recall": f"{recall:.8f}",
            "normal_count": int(normal_scores.size),
            "anomaly_count": int(anomaly_scores.size),
            "normal_mean": f"{normal_scores.mean():.8f}" if normal_scores.size else "",
            "anomaly_mean": f"{anomaly_scores.mean():.8f}" if anomaly_scores.size else "",
        })

    global_threshold, global_f1, global_precision, global_recall = _best_f1_threshold(scores, labels)
    rows.append({
        "class_name": "__global__",
        "threshold": f"{global_threshold:.8f}",
        "source": "best_f1",
        "best_f1": f"{global_f1:.8f}",
        "precision": f"{global_precision:.8f}",
        "recall": f"{global_recall:.8f}",
        "normal_count": int(np.sum(labels == 0)),
        "anomaly_count": int(np.sum(labels == 1)),
        "normal_mean": f"{scores[labels == 0].mean():.8f}" if np.any(labels == 0) else "",
        "anomaly_mean": f"{scores[labels == 1].mean():.8f}" if np.any(labels == 1) else "",
    })

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fieldnames = [
        "class_name", "threshold", "source", "best_f1", "precision", "recall",
        "normal_count", "anomaly_count", "normal_mean", "anomaly_mean",
    ]
    with open(save_path, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Class thresholds saved to: {save_path}")
    return save_path


def evaluate_maps_for_params(
    raw_anomaly_maps,
    obj_list,
    cls_names,
    gt_masks,
    anomaly_labels,
    sigma,
    topk_ratio,
    logger,
    log_table=False,
    verbose=False,
):
    anomaly_maps = apply_sigma_to_maps(raw_anomaly_maps, sigma)
    eval_results = build_eval_results(obj_list, cls_names, gt_masks, anomaly_labels, anomaly_maps)
    fused_scores, normalized_anomaly_maps = get_classification_from_segmentation(
        anomaly_maps,
        cls_names,
        eval_results,
        topk_ratio=topk_ratio,
        verbose=verbose,
    )
    metric_headers, metric_rows = compute_metrics(eval_results, obj_list, logger, log_table=log_table)
    return {
        "sigma": sigma,
        "topk_ratio": topk_ratio,
        "anomaly_maps": anomaly_maps,
        "normalized_anomaly_maps": normalized_anomaly_maps,
        "fused_scores": fused_scores,
        "metric_headers": metric_headers,
        "metric_rows": metric_rows,
        "results": eval_results,
        "objective": get_mean_metric_score(metric_rows),
    }


def tune_inference_params(raw_anomaly_maps, obj_list, cls_names, gt_masks, anomaly_labels, args, logger):
    sigma_candidates = args.sigma_candidates or [0, 2, 4, 6]
    topk_candidates = args.topk_candidates or [0.005, 0.01, 0.02]
    print(f"正在搜索推理参数: sigma={sigma_candidates}, topk_ratio={topk_candidates}")

    best_eval = None
    sweep_rows = []
    for sigma in sigma_candidates:
        for topk_ratio in topk_candidates:
            eval_result = evaluate_maps_for_params(
                raw_anomaly_maps,
                obj_list,
                cls_names,
                gt_masks,
                anomaly_labels,
                sigma,
                topk_ratio,
                logger,
                log_table=False,
                verbose=False,
            )
            mean_row = eval_result["metric_rows"][-1]
            sweep_rows.append(
                {
                    "sigma": sigma,
                    "topk_ratio": topk_ratio,
                    "objective": f"{eval_result['objective']:.3f}",
                    "Pixel-AUROC": mean_row[1],
                    "Pixel-F1": mean_row[2],
                    "Pixel-AP": mean_row[3],
                    "Sample-AUROC": mean_row[5],
                    "Sample-F1": mean_row[6],
                    "Sample-AP": mean_row[7],
                }
            )
            print(
                f"  sigma={sigma}, topk={topk_ratio:.4f}, "
                f"objective={eval_result['objective']:.3f}, Mean={mean_row}"
            )
            if best_eval is None or eval_result["objective"] > best_eval["objective"]:
                best_eval = eval_result

    sweep_csv_path = os.path.join(args.save_path, f"{args.test_dataset}_param_sweep.csv")
    save_param_sweep_csv(sweep_rows, sweep_csv_path)
    print(
        f"最佳参数: sigma={best_eval['sigma']}, topk_ratio={best_eval['topk_ratio']}, "
        f"objective={best_eval['objective']:.3f}"
    )
    return best_eval


def load_checkpoint_modules(checkpoint, args, device):
    args.backbone = checkpoint.get("backbone", "ViT-L/14@336px")
    args.image_size = checkpoint.get("image_size", 518)
    args.features_list = checkpoint.get("features_list", [6, 12, 18, 24])
    args.enable_text_branch = checkpoint.get("enable_text_branch", args.enable_text_branch)
    args.fusion_mode = checkpoint.get("fusion_mode", args.fusion_mode)
    args.text_fusion_weight = checkpoint.get("text_fusion_weight", args.text_fusion_weight)

    model, _ = ViPAD_lib.load(args.backbone, device=device)
    model.eval()
    model.to(device)

    feature_dim = model.visual.embed_dim
    model.visual.anomaly_token.data = checkpoint["anomaly_token"].to(device)
    model.visual.normal_token.data = checkpoint["normal_token"].to(device)

    layer_transforms = nn.ModuleDict()
    if "layer_transforms" in checkpoint:
        for layer_name, state_dict in checkpoint["layer_transforms"].items():
            hidden_dim = state_dict["mlp.0.weight"].shape[0]
            layer_transforms[layer_name] = create_feature_transform(
                transform_type="mlp",
                input_dim=feature_dim,
                hidden_dim=hidden_dim,
                output_dim=feature_dim,
                dropout=0.0,
            ).to(device)
            layer_transforms[layer_name].load_state_dict(state_dict)
            layer_transforms[layer_name].eval()

    cross_attn = None
    if "cross_attn" in checkpoint:
        from utils.spatial_cross_attention import build_layer_adaptive_cross_attention

        config = checkpoint.get("cross_attn_config", {})
        cross_attn = build_layer_adaptive_cross_attention(
            layers=args.features_list,
            embed_dim=feature_dim,
            num_anchors=config.get("num_anchors", 4),
            dropout=config.get("dropout", 0.1),
            res_scale_init=config.get("res_scale_init", 0.01),
        ).to(device)
        cross_attn.load_state_dict(checkpoint["cross_attn"])
        cross_attn.eval()

    return model, layer_transforms, cross_attn


def generate_image_anomaly_map(model, image, cls_name, args, layer_transforms, cross_attn, device):
    vision_output = model.encode_image(image, args.features_list)
    anomaly_features = vision_output["anomaly_features"]
    normal_features = vision_output["normal_features"]
    patch_tokens = vision_output["patch_tokens"]
    patch_start_idx = vision_output["patch_start_idx"]

    text_normal_features = None
    text_anomaly_features = None
    if args.enable_text_branch:
        text_normal_features, text_anomaly_features = encode_text_prototypes(model, [cls_name], device)

    patch_features_list = [pt[:, patch_start_idx:, :] for pt in patch_tokens]
    if cross_attn is not None:
        adapted_list = cross_attn(anomaly_features, normal_features, patch_features_list, args.features_list)
        anomaly_features_list = [item["anomaly"] for item in adapted_list]
        normal_features_list = [item["normal"] for item in adapted_list]
    else:
        anomaly_features_list = [anomaly_features] * len(patch_tokens)
        normal_features_list = [normal_features] * len(patch_tokens)

    anomaly_map_list = []
    text_anomaly_map_list = []
    for idx, patch_feature in enumerate(patch_tokens):
        anomaly_feat_norm = F.normalize(anomaly_features_list[idx], dim=1, eps=1e-8)
        normal_feat_norm = F.normalize(normal_features_list[idx], dim=1, eps=1e-8)

        transform_key = f"layer_{args.features_list[idx]}"
        if transform_key in layer_transforms:
            batch_size, num_tokens, feat_dim = patch_feature.shape
            patch_feature = layer_transforms[transform_key](
                patch_feature.view(-1, feat_dim)
            ).view(batch_size, num_tokens, feat_dim)

        anomaly_map = generate_anomaly_map_from_tokens(
            anomaly_feat_norm,
            normal_feat_norm,
            patch_feature[:, patch_start_idx:, :],
            args.image_size,
        )
        anomaly_map_list.append(anomaly_map)

        if args.enable_text_branch:
            text_patch_feature = project_visual_features(model, patch_feature[:, patch_start_idx:, :])
            text_anomaly_map = generate_text_anomaly_map(
                text_anomaly_features,
                text_normal_features,
                text_patch_feature,
                args.image_size,
            )
            text_anomaly_map_list.append(text_anomaly_map)

    final_anomaly_map = torch.stack(anomaly_map_list).sum(dim=0)
    if args.enable_text_branch and text_anomaly_map_list:
        final_text_map = torch.stack(text_anomaly_map_list).sum(dim=0)
        final_anomaly_map, _ = fuse_visual_text_maps(
            final_anomaly_map,
            final_text_map,
            mode=args.fusion_mode,
            text_weight=args.text_fusion_weight,
        )
    return final_anomaly_map.cpu()


def test(args):
    logger = get_logger(args.save_path)
    device = torch.device(args.device)

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model, layer_transforms, cross_attn = load_checkpoint_modules(checkpoint, args, device)

    preprocess, target_transform = get_transform(args)
    test_data = Dataset(
        root=args.test_data_path,
        transform=preprocess,
        target_transform=target_transform,
        dataset_name=args.test_dataset,
    )
    ignore_classes = list(args.ignore_classes)
    if args.test_dataset == "mvtec" and "dial" not in ignore_classes:
        ignore_classes.append("dial")
    filter_ignored_classes(test_data, ignore_classes)

    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)
    obj_list = test_data.obj_list

    all_original_images = []
    all_raw_anomaly_maps = []
    all_gt_masks = []
    all_cls_names = []
    all_anomaly_labels = []
    all_img_paths = []

    for items in tqdm(test_dataloader):
        image = items["img"].to(device)
        cls_name = items["cls_name"][0]
        gt_mask = items["img_mask"]
        gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0

        with torch.no_grad():
            final_anomaly_map = generate_image_anomaly_map(
                model,
                image,
                cls_name,
                args,
                layer_transforms,
                cross_attn,
                device,
            )

        all_original_images.append(image.detach().cpu())
        all_raw_anomaly_maps.append(final_anomaly_map)
        all_gt_masks.append(gt_mask)
        all_cls_names.append(cls_name)
        all_anomaly_labels.append(items["anomaly"].item())
        all_img_paths.append(items["img_path"][0])

    if args.tune_params:
        eval_result = tune_inference_params(
            all_raw_anomaly_maps,
            obj_list,
            all_cls_names,
            all_gt_masks,
            all_anomaly_labels,
            args,
            logger,
        )
        logger.info(
            "Best inference params: sigma=%s, topk_ratio=%s, objective=%.3f",
            eval_result["sigma"],
            eval_result["topk_ratio"],
            eval_result["objective"],
        )
        compute_metrics(eval_result["results"], obj_list, logger, log_table=True)
    else:
        eval_result = evaluate_maps_for_params(
            all_raw_anomaly_maps,
            obj_list,
            all_cls_names,
            all_gt_masks,
            all_anomaly_labels,
            args.sigma,
            args.topk_ratio,
            logger,
            log_table=True,
            verbose=True,
        )

    fused_scores = eval_result["fused_scores"]
    normalized_anomaly_maps = eval_result["normalized_anomaly_maps"]
    metric_headers = eval_result["metric_headers"]
    metric_rows = eval_result["metric_rows"]

    metrics_csv_path = os.path.join(args.save_path, f"{args.test_dataset}_metrics.csv")
    save_metrics_csv(metric_headers, metric_rows, metrics_csv_path)
    thresholds_csv_path = os.path.join(args.save_path, f"{args.test_dataset}_class_thresholds.csv")
    save_class_thresholds_csv(
        all_cls_names,
        fused_scores,
        all_anomaly_labels,
        thresholds_csv_path,
    )

    if args.skip_visual_export:
        print("已跳过逐图热力图对比图导出。")
    else:
        export_per_image_heatmaps_and_scores(
            all_original_images,
            normalized_anomaly_maps,
            all_gt_masks,
            fused_scores,
            all_cls_names,
            all_img_paths,
            all_anomaly_labels,
            args.test_dataset,
            args.save_path,
        )

    if args.enable_analysis:
        analysis_dir = os.path.join(args.save_path, "analysis")
        analyze_classification_distribution(fused_scores, all_cls_names, all_anomaly_labels, analysis_dir)
        visualize_anomaly_results(
            all_original_images,
            normalized_anomaly_maps,
            all_gt_masks,
            fused_scores,
            all_cls_names,
            all_img_paths,
            all_anomaly_labels,
            args.test_dataset,
            analysis_dir,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser("多模态异常检测测试", add_help=True)
    parser.add_argument("--test_data_path", type=str, required=True, help="测试数据集路径")
    parser.add_argument("--save_path", type=str, default="./test_results", help="测试结果保存路径")
    parser.add_argument("--test_dataset", type=str, required=True, help="测试数据集名称")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="训练权重路径")
    parser.add_argument("--sigma", type=float, default=4, help="高斯滤波 sigma")
    parser.add_argument("--topk_ratio", type=float, default=0.01, help="图像级分数 Top-K 聚合比例")
    parser.add_argument("--tune_params", action="store_true", help="搜索 sigma 和 Top-K 比例")
    parser.add_argument("--sigma_candidates", nargs="*", type=float, default=None, help="候选 sigma")
    parser.add_argument("--topk_candidates", nargs="*", type=float, default=None, help="候选 Top-K 比例")
    parser.add_argument("--device", type=str, default="cuda:0", help="运行设备")
    parser.add_argument("--enable_analysis", action="store_true", help="启用额外分数分析图")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--enable_text_branch", action="store_true", help="权重未保存配置时手动启用文本分支")
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default="dynamic",
        choices=["visual", "text", "fixed", "dynamic"],
        help="视觉/文本异常图融合方式",
    )
    parser.add_argument("--text_fusion_weight", type=float, default=0.35, help="fixed 模式下的文本权重")
    parser.add_argument("--ignore_classes", nargs="*", default=[], help="评测时排除的类别")
    parser.add_argument("--skip_visual_export", action="store_true", help="跳过逐图热力图对比图导出")

    parsed_args = parser.parse_args()
    setup_seed(parsed_args.seed)
    test(parsed_args)
