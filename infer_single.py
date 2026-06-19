"""Single-image inference for ViPAD with class-specific threshold lookup."""

import argparse
import csv
import os
import random
from types import SimpleNamespace

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter

import ViPAD_lib
from utils.anomaly_detection import generate_anomaly_map_from_tokens
from utils.feature_transform import create_feature_transform
from utils.multimodal import (
    encode_text_prototypes,
    fuse_visual_text_maps,
    generate_text_anomaly_map,
    project_visual_features,
)
from utils.scoring import DEFAULT_TOPK_RATIO, reduce_anomaly_map
from utils.transforms import get_transform


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"


def find_threshold_file(args):
    candidates = []
    if args.threshold_path:
        candidates.append(args.threshold_path)
    candidates.extend([
        os.path.join(args.save_dir, "mvtec_class_thresholds.csv"),
        os.path.join("test_mvtec", "mvtec_class_thresholds.csv"),
        os.path.join("test_results", "vipad_multimodal_visa", "MVTec", "mvtec_class_thresholds.csv"),
    ])
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return ""


def resolve_threshold(args):
    threshold_path = find_threshold_file(args)
    if not threshold_path:
        return float(args.threshold), "manual", ""

    fallback = None
    with open(threshold_path, "r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            class_name = (row.get("class_name") or "").strip()
            try:
                threshold = float(row.get("threshold", ""))
            except ValueError:
                continue
            if class_name == args.class_name:
                return threshold, "class_threshold", threshold_path
            if class_name == "__global__":
                fallback = threshold

    if fallback is not None:
        return fallback, "global_threshold", threshold_path
    return float(args.threshold), "manual_fallback", threshold_path


def load_runtime(args, device):
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    backbone = checkpoint.get("backbone", "ViT-L/14@336px")
    image_size = checkpoint.get("image_size", args.image_size)
    features_list = checkpoint.get("features_list", [6, 12, 18, 24])

    model, _ = ViPAD_lib.load(backbone, device=device)
    model.eval()
    model.to(device)

    model.visual.anomaly_token.data = checkpoint["anomaly_token"].to(device)
    model.visual.normal_token.data = checkpoint["normal_token"].to(device)

    feature_dim = model.visual.embed_dim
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
            layers=features_list,
            embed_dim=feature_dim,
            num_anchors=config.get("num_anchors", 4),
            dropout=config.get("dropout", 0.1),
            res_scale_init=config.get("res_scale_init", 0.01),
        ).to(device)
        cross_attn.load_state_dict(checkpoint["cross_attn"])
        cross_attn.eval()

    return SimpleNamespace(
        model=model,
        image_size=image_size,
        features_list=features_list,
        enable_text_branch=checkpoint.get("enable_text_branch", args.enable_text_branch),
        fusion_mode=checkpoint.get("fusion_mode", args.fusion_mode),
        text_fusion_weight=checkpoint.get("text_fusion_weight", args.text_fusion_weight),
        layer_transforms=layer_transforms,
        cross_attn=cross_attn,
    )


def load_image(image_path, image_size):
    pil_image = Image.open(image_path).convert("RGB")
    vis_image = np.array(pil_image.resize((image_size, image_size), Image.BICUBIC))
    preprocess, _ = get_transform(SimpleNamespace(image_size=image_size))
    image_tensor = preprocess(pil_image).unsqueeze(0)
    return image_tensor, vis_image


def load_gt_mask(gt_path, image_size):
    if not gt_path:
        return np.zeros((image_size, image_size), dtype=np.uint8), "GT: not provided"
    if not os.path.exists(gt_path):
        print(f"GT mask not found, using a blank GT mask: {gt_path}")
        return np.zeros((image_size, image_size), dtype=np.uint8), "GT: missing"

    gt = Image.open(gt_path).convert("L")
    gt = gt.resize((image_size, image_size), Image.NEAREST)
    gt_np = (np.array(gt) > 0).astype(np.uint8) * 255
    return gt_np, "GT mask"


def normalize_map(anomaly_map):
    amap = anomaly_map.squeeze().detach().cpu().numpy()
    amap_min, amap_max = amap.min(), amap.max()
    if amap_max > amap_min:
        return (amap - amap_min) / (amap_max - amap_min)
    return np.zeros_like(amap)


def make_heatmap(anomaly_map, image_uint8):
    amap = normalize_map(anomaly_map)
    heatmap = cv2.applyColorMap((amap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    if heatmap.shape[:2] != image_uint8.shape[:2]:
        heatmap = cv2.resize(heatmap, (image_uint8.shape[1], image_uint8.shape[0]))
    return heatmap


def infer_single(runtime, image_tensor, class_name, device, sigma, topk_ratio):
    image = image_tensor.to(device)

    with torch.no_grad():
        vision_output = runtime.model.encode_image(image, runtime.features_list)
        anomaly_features = vision_output["anomaly_features"]
        normal_features = vision_output["normal_features"]
        patch_tokens = vision_output["patch_tokens"]
        patch_start_idx = vision_output["patch_start_idx"]

        text_normal_features = None
        text_anomaly_features = None
        if runtime.enable_text_branch:
            text_normal_features, text_anomaly_features = encode_text_prototypes(
                runtime.model, [class_name], device
            )

        patch_features_list = [pt[:, patch_start_idx:, :] for pt in patch_tokens]
        if runtime.cross_attn is not None:
            adapted_list = runtime.cross_attn(
                anomaly_features,
                normal_features,
                patch_features_list,
                runtime.features_list,
            )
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

            transform_key = f"layer_{runtime.features_list[idx]}"
            if transform_key in runtime.layer_transforms:
                batch_size, num_tokens, feat_dim = patch_feature.shape
                patch_feature = runtime.layer_transforms[transform_key](
                    patch_feature.view(-1, feat_dim)
                ).view(batch_size, num_tokens, feat_dim)

            anomaly_map = generate_anomaly_map_from_tokens(
                anomaly_feat_norm,
                normal_feat_norm,
                patch_feature[:, patch_start_idx:, :],
                runtime.image_size,
            )
            anomaly_map_list.append(anomaly_map)

            if runtime.enable_text_branch:
                text_patch_feature = project_visual_features(
                    runtime.model, patch_feature[:, patch_start_idx:, :]
                )
                text_anomaly_map = generate_text_anomaly_map(
                    text_anomaly_features,
                    text_normal_features,
                    text_patch_feature,
                    runtime.image_size,
                )
                text_anomaly_map_list.append(text_anomaly_map)

        final_anomaly_map = torch.stack(anomaly_map_list).sum(dim=0)
        if runtime.enable_text_branch and text_anomaly_map_list:
            final_text_map = torch.stack(text_anomaly_map_list).sum(dim=0)
            final_anomaly_map, _ = fuse_visual_text_maps(
                final_anomaly_map,
                final_text_map,
                mode=runtime.fusion_mode,
                text_weight=runtime.text_fusion_weight,
            )

    final_anomaly_map = final_anomaly_map.cpu()
    if sigma and sigma > 0:
        filtered_map = gaussian_filter(final_anomaly_map[0].numpy(), sigma=sigma)
        final_anomaly_map = torch.from_numpy(filtered_map).unsqueeze(0)

    score = float(
        reduce_anomaly_map(
            final_anomaly_map,
            mode="topk_mean",
            topk_ratio=topk_ratio,
        ).item()
    )
    return final_anomaly_map, score


def save_visualization(image_uint8, gt_uint8, anomaly_map, score, pred_label, gt_title, output_path):
    heatmap = make_heatmap(anomaly_map, image_uint8)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    axes[0].imshow(image_uint8)
    axes[0].set_title("Original image")
    axes[0].axis("off")

    axes[1].imshow(heatmap)
    axes[1].set_title(f"Pred heatmap | {pred_label} | score: {score:.4f}")
    axes[1].axis("off")

    axes[2].imshow(gt_uint8, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(gt_title)
    axes[2].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def open_visualization(output_path):
    try:
        if os.name == "nt":
            os.startfile(os.path.abspath(output_path))
        else:
            Image.open(output_path).show()
    except Exception as exc:
        print(f"Visualization saved, but auto-open failed: {exc}")


def save_result_csv(args, score, threshold, threshold_source, threshold_path, pred_label, output_image_path):
    csv_path = os.path.join(args.save_dir, "single_image_result.csv")
    os.makedirs(args.save_dir, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "image_path",
                "gt_path",
                "class_name",
                "anomaly_score",
                "threshold",
                "threshold_source",
                "threshold_path",
                "pred_label",
                "visualization_path",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "image_path": args.image_path,
            "gt_path": args.gt_path or "",
            "class_name": args.class_name,
            "anomaly_score": f"{score:.6f}",
            "threshold": f"{threshold:.6f}",
            "threshold_source": threshold_source,
            "threshold_path": threshold_path,
            "pred_label": pred_label,
            "visualization_path": output_image_path,
        })
    return csv_path


def main(args):
    setup_seed(args.seed)
    device = torch.device(args.device)
    runtime = load_runtime(args, device)
    image_tensor, image_uint8 = load_image(args.image_path, runtime.image_size)
    gt_uint8, gt_title = load_gt_mask(args.gt_path, runtime.image_size)

    anomaly_map, score = infer_single(
        runtime,
        image_tensor,
        args.class_name,
        device,
        args.sigma,
        args.topk_ratio,
    )
    threshold, threshold_source, threshold_path = resolve_threshold(args)
    pred_label = "anomaly" if score > threshold else "normal"

    image_stem = os.path.splitext(os.path.basename(args.image_path))[0]
    output_image_path = os.path.join(
        args.save_dir,
        f"{image_stem}_pred_{pred_label}_score_{score:.4f}.png",
    )
    save_visualization(
        image_uint8,
        gt_uint8,
        anomaly_map,
        score,
        pred_label,
        gt_title,
        output_image_path,
    )
    csv_path = save_result_csv(
        args,
        score,
        threshold,
        threshold_source,
        threshold_path,
        pred_label,
        output_image_path,
    )

    print(f"Prediction: {pred_label}")
    print(f"Anomaly score: {score:.6f}")
    print(f"Threshold: {threshold:.6f} ({threshold_source})")
    if threshold_path:
        print(f"Threshold file: {threshold_path}")
    print(f"Visualization saved to: {output_image_path}")
    print(f"Result CSV saved to: {csv_path}")

    if args.show_visualization:
        open_visualization(output_image_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("single image anomaly detection", add_help=True)
    parser.add_argument("--image_path", type=str, required=True, help="input image path")
    parser.add_argument("--gt_path", type=str, default="", help="optional GT mask path")
    parser.add_argument("--class_name", type=str, required=True, help="image class name")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="checkpoint path")
    parser.add_argument("--save_dir", type=str, default="single_image_results", help="output directory")
    parser.add_argument("--device", type=str, default="cuda:0", help="runtime device")
    parser.add_argument("--image_size", type=int, default=518, help="fallback image size")
    parser.add_argument("--sigma", type=float, default=4, help="Gaussian smoothing sigma")
    parser.add_argument("--topk_ratio", type=float, default=DEFAULT_TOPK_RATIO, help="Top-K ratio for image score")
    parser.add_argument("--threshold", type=float, default=0.0, help="manual fallback threshold")
    parser.add_argument("--threshold_path", type=str, default="", help="class threshold CSV path")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--enable_text_branch", action="store_true", help="enable text branch if checkpoint lacks config")
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default="dynamic",
        choices=["visual", "text", "fixed", "dynamic"],
        help="visual/text map fusion mode",
    )
    parser.add_argument("--text_fusion_weight", type=float, default=0.35, help="text weight for fixed fusion")
    parser.add_argument(
        "--show_visualization",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="auto-open visualization image after inference",
    )
    main(parser.parse_args())
