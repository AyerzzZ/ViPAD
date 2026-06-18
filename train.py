import ViPAD_lib
import torch
from torch.cuda.amp import GradScaler, autocast
import argparse
import torch.nn.functional as F
from utils.loss import FocalLoss, BinaryDiceLoss, ContrastiveLoss
from dataset import Dataset
from utils.logger import get_logger
from utils.training_utils import (
    print_training_parameters, validate_training_setup, setup_model_training,
    create_optimizer, setup_feature_transforms, check_for_nan,
    compute_segmentation_loss, validate_gradients, save_checkpoint
)
from tqdm import tqdm
import numpy as np
import os
import random
from utils.transforms import get_transform
from utils.scoring import reduce_anomaly_map, DEFAULT_TOPK_RATIO
from utils.multimodal import (
    encode_text_prototypes,
    generate_text_anomaly_map,
    project_visual_features,
    visual_text_alignment_loss,
)
torch.use_deterministic_algorithms(True, warn_only=False)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # 固定更多底层随机性，保证复现实验时结果尽量一致。
    torch.use_deterministic_algorithms(True, warn_only=False)
    import os
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'


def generate_anomaly_map_from_tokens(anomaly_features, normal_features, patch_tokens, image_size):
    """
    基于异常/正常 token 与 patch 特征的相似度生成像素级异常图。

    anomaly_features: [B, dim]，异常 token 特征。
    normal_features: [B, dim]，正常 token 特征。
    patch_tokens: [B, num_patches, dim]，图像 patch 特征。
    image_size: 输出异常图尺寸。
    """
    B = anomaly_features.shape[0]
    
    # 归一化特征，避免余弦相似度计算中的数值不稳定。
    anomaly_features_norm = F.normalize(anomaly_features, dim=1, eps=1e-8)
    normal_features_norm = F.normalize(normal_features, dim=1, eps=1e-8)
    patch_tokens_norm = F.normalize(patch_tokens, dim=2, eps=1e-8)
    
    # 分别计算每个 patch 与异常/正常 token 的相似度。
    anomaly_sim = torch.cosine_similarity(
        patch_tokens_norm, anomaly_features_norm.unsqueeze(1), dim=2
    )  # [B, num_patches]
    
    normal_sim = torch.cosine_similarity(
        patch_tokens_norm, normal_features_norm.unsqueeze(1), dim=2
    )  # [B, num_patches]
    
    # 异常得分取异常相似度减去正常相似度。
    anomaly_score = anomaly_sim - normal_sim  # [B, num_patches]
    
    # 遇到 NaN 时置零，避免污染后续损失。
    if torch.isnan(anomaly_score).any():
        print("警告：anomaly_score 中检测到 NaN")
        anomaly_score = torch.nan_to_num(anomaly_score, nan=0.0)
    
    # 将一维 patch 得分还原为空间网格。
    num_patches = anomaly_score.shape[1]
    patch_size_from_model = int(np.sqrt(num_patches))
    
    anomaly_map = anomaly_score.reshape(B, patch_size_from_model, patch_size_from_model)
    
    # 上采样到目标图像尺寸。
    anomaly_map = F.interpolate(
        anomaly_map.unsqueeze(1), 
        size=(image_size, image_size), 
        mode='bilinear', 
        align_corners=False
    ).squeeze(1)
    
    return anomaly_map


def compute_classification_loss_V2(anomaly_maps_list, labels, device):
    """
    计算与推理阶段一致的图像级分类损失。

    多层异常图先求和，再用 Top-K 均值聚合为图像级异常分数。
    """
    if not anomaly_maps_list:
        return torch.tensor(0.0, device=device)
    
    # 多层异常图按层累加，保持训练和推理的聚合方式一致。
    final_anomaly_maps = torch.stack(anomaly_maps_list).sum(dim=0)  # [B, H, W]
    
    # 使用 Top-K 均值降低背景噪声对图像级得分的影响。
    seg_scores = reduce_anomaly_map(
        final_anomaly_maps,
        mode="topk_mean",
        topk_ratio=DEFAULT_TOPK_RATIO
    )  # [B]
    labels_float = labels.float().to(device)
    loss = F.binary_cross_entropy_with_logits(seg_scores, labels_float)
    
    return loss


def train(args):
    logger = get_logger(args.save_path)
    device = args.device

    # 加载冻结的视觉主干和可训练的异常/正常 token。
    try:
        model, _ = ViPAD_lib.load(args.backbone, device=device)
    except RuntimeError as exc:
        logger.error(f"Failed to load backbone {args.backbone}: {exc}")
        raise

    model.train()
    model.to(device)

    preprocess, target_transform = get_transform(args)

    print_training_parameters(args, logger)

    validate_training_setup(args, model, device, logger)

    # 空间感知交叉注意力，用 patch 上下文增强异常/正常 token。
    from utils.spatial_cross_attention import build_layer_adaptive_cross_attention
    cross_attn = build_layer_adaptive_cross_attention(
        layers=args.features_list,
        embed_dim=model.visual.embed_dim,
        num_anchors=4,
        dropout=0.1,
        res_scale_init=0.01
    ).to(device)
    cross_attn.train()

    # 加载训练数据。
    train_data = Dataset(root=args.train_data_path, transform=preprocess,
                       target_transform=target_transform, dataset_name=args.train_dataset)
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True)

    # 初始化各层特征变换模块，并设置可训练参数。
    feature_dim = model.visual.embed_dim
    layer_transforms = setup_feature_transforms(args.features_list, device, feature_dim)

    setup_model_training(model)

    optimizer = create_optimizer(model, layer_transforms, args, cross_attn=cross_attn)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch, eta_min=args.learning_rate * 0.1)

    amp_enabled = False
    scaler = GradScaler(enabled=amp_enabled)

    # 初始化分割、分类、token 关系和文本对齐相关损失。
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()
    loss_token_relation = ContrastiveLoss(temperature=0.1, margin=0.5)
    
    for epoch in tqdm(range(args.epoch)):
        # 保持训练模式以计算梯度。
        model.train()

        loss_list = []
        image_loss_list = []
        token_relation_loss_list = []
        text_loss_list = []

        for items in tqdm(train_dataloader):
            image = items['img'].to(device)
            label = items['anomaly']
            # 仅压缩通道维度，保留 batch 维度。
            gt = items['img_mask'].squeeze(1).to(device)  # [B, 1, H, W] -> [B, H, W]
            gt[gt > 0.5] = 1
            gt[gt <= 0.5] = 0

            def compute_losses():
                vision_output = model.encode_image(image, args.features_list)
                anomaly_features = vision_output['anomaly_features']
                normal_features = vision_output['normal_features']
                patch_tokens = vision_output['patch_tokens']
                patch_start_idx = vision_output['patch_start_idx']

                # 使用空间感知交叉注意力增强每层 token。
                patch_features_list = [pt[:, patch_start_idx:, :] for pt in patch_tokens]

                adapted_list = cross_attn(
                    anomaly_features, normal_features,
                    patch_features_list, args.features_list
                )
                anomaly_features_list = [adapted['anomaly'] for adapted in adapted_list]
                normal_features_list = [adapted['normal'] for adapted in adapted_list]

                # 对比损失使用最后一层增强后的异常/正常 token。
                final_anomaly_features = anomaly_features_list[-1]
                final_normal_features = normal_features_list[-1]

                final_anomaly_features_norm = F.normalize(final_anomaly_features, dim=1, eps=1e-8)
                final_normal_features_norm = F.normalize(final_normal_features, dim=1, eps=1e-8)

                if (check_for_nan(final_anomaly_features_norm, "normalized anomaly features", logger, epoch) or
                    check_for_nan(final_normal_features_norm, "normalized normal features", logger, epoch)):
                    return None

                token_relation_val = loss_token_relation(final_anomaly_features_norm, final_normal_features_norm)
                if check_for_nan(token_relation_val, "contrastive_loss", logger, epoch):
                    return None

                # 单次循环同时生成分割图和分类图，减少重复计算。
                similarity_map_list = []
                anomaly_maps_list = []
                text_similarity_map_list = []
                text_anomaly_maps_list = []

                text_align_val = torch.tensor(0.0, device=device)
                text_image_val = torch.tensor(0.0, device=device)
                text_seg_val = torch.tensor(0.0, device=device)
                text_normal_features = None
                text_anomaly_features = None

                if args.enable_text_branch:
                    text_normal_features, text_anomaly_features = encode_text_prototypes(
                        model, items['cls_name'], device
                    )
                    text_align_val = visual_text_alignment_loss(
                        project_visual_features(model, final_normal_features),
                        project_visual_features(model, final_anomaly_features),
                        text_normal_features,
                        text_anomaly_features,
                        margin=args.text_align_margin,
                    )
                    if check_for_nan(text_align_val, "text_alignment_loss", logger, epoch):
                        return None

                for idx_layer, patch_feature in enumerate(patch_tokens):
                    # 每一层使用对应的增强 token。
                    anomaly_feat_norm = F.normalize(anomaly_features_list[idx_layer], dim=1, eps=1e-8)
                    normal_feat_norm = F.normalize(normal_features_list[idx_layer], dim=1, eps=1e-8)

                    current_layer = args.features_list[idx_layer]
                    transform_key = f'layer_{current_layer}'

                    # 应用该层的轻量特征变换。
                    if transform_key in layer_transforms:
                        batch_size, num_patches, feat_dim = patch_feature.shape
                        patch_feature_flat = patch_feature.view(-1, feat_dim)
                        transformed_feature = layer_transforms[transform_key](patch_feature_flat)
                        patch_feature = transformed_feature.view(batch_size, num_patches, feat_dim)

                    # 生成当前层异常图。
                    anomaly_map = generate_anomaly_map_from_tokens(
                        anomaly_feat_norm, normal_feat_norm,
                        patch_feature[:, patch_start_idx:, :], args.image_size
                    )

                    # 分割损失使用正常/异常两通道概率图。
                    anomaly_map_sigmoid = torch.sigmoid(anomaly_map)
                    similarity_map = torch.stack([1 - anomaly_map_sigmoid, anomaly_map_sigmoid], dim=1)
                    similarity_map_list.append(similarity_map)

                    # 分类损失复用同一张异常图。
                    anomaly_maps_list.append(anomaly_map)

                    if args.enable_text_branch:
                        text_patch_feature = project_visual_features(
                            model, patch_feature[:, patch_start_idx:, :]
                        )
                        text_anomaly_map = generate_text_anomaly_map(
                            text_anomaly_features,
                            text_normal_features,
                            text_patch_feature,
                            args.image_size
                        )
                        text_anomaly_map_sigmoid = torch.sigmoid(text_anomaly_map)
                        text_similarity_map = torch.stack(
                            [1 - text_anomaly_map_sigmoid, text_anomaly_map_sigmoid], dim=1
                        )
                        text_similarity_map_list.append(text_similarity_map)
                        text_anomaly_maps_list.append(text_anomaly_map)

                image_val = compute_classification_loss_V2(anomaly_maps_list, label, device)
                if check_for_nan(image_val, "image_loss", logger, epoch):
                    return None

                seg_val = torch.tensor(0.0, device=device)
                if similarity_map_list and (anomaly_features.requires_grad or normal_features.requires_grad):
                    seg_val = compute_segmentation_loss(similarity_map_list, gt, loss_focal, loss_dice)

                if args.enable_text_branch:
                    text_image_val = compute_classification_loss_V2(text_anomaly_maps_list, label, device)
                    if check_for_nan(text_image_val, "text_image_loss", logger, epoch):
                        return None
                    if text_similarity_map_list:
                        text_seg_val = compute_segmentation_loss(text_similarity_map_list, gt, loss_focal, loss_dice)
                    if check_for_nan(text_seg_val, "text_segmentation_loss", logger, epoch):
                        return None

                loss_components = []
                if image_val.requires_grad:
                    loss_components.append(image_val)
                if token_relation_val.requires_grad:
                    loss_components.append(token_relation_val)
                if seg_val.requires_grad:
                    loss_components.append(seg_val)
                text_total_val = text_align_val * args.text_align_loss_weight
                text_total_val = text_total_val + (text_image_val + text_seg_val) * args.text_map_loss_weight
                if args.enable_text_branch and text_total_val.requires_grad:
                    loss_components.append(text_total_val)

                if not loss_components:
                    logger.error("No loss component requires gradients!")
                    return None

                total = sum(loss_components)
                return total, seg_val, image_val, token_relation_val, text_align_val, text_image_val, text_seg_val

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=amp_enabled):
                result = compute_losses()

            if result is None:
                optimizer.zero_grad(set_to_none=True)
                continue

            total_loss, seg_loss_val, image_loss_val, token_relation_loss_val, text_align_loss_val, text_image_loss_val, text_seg_loss_val = result

            seg_loss_value = float(seg_loss_val.detach().item())
            image_loss_value = float(image_loss_val.detach().item())
            token_relation_loss_value = float(token_relation_loss_val.detach().item())
            text_loss_value = float((
                text_align_loss_val * args.text_align_loss_weight +
                (text_image_loss_val + text_seg_loss_val) * args.text_map_loss_weight
            ).detach().item())

            if amp_enabled:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
            else:
                total_loss.backward()

            # 反向传播后检查梯度是否有效。
            if not validate_gradients(model, logger, epoch):
                optimizer.zero_grad(set_to_none=True)
                continue

            if amp_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            if check_for_nan(model.visual.anomaly_token, "anomaly_token after update", logger, epoch) or \
               check_for_nan(model.visual.normal_token, "normal_token after update", logger, epoch):
                break

            loss_list.append(seg_loss_value)
            image_loss_list.append(image_loss_value)
            token_relation_loss_list.append(token_relation_loss_value)
            text_loss_list.append(text_loss_value)

        scheduler.step()

        # 记录训练进度。
        if (epoch + 1) % args.print_freq == 0:
            logger.info(f'Epoch [{epoch+1}/{args.epoch}] - seg: {np.mean(loss_list):.4f}, '
                       f'cls: {np.mean(image_loss_list):.4f}, contra: {np.mean(token_relation_loss_list):.4f}, '
                       f'text: {np.mean(text_loss_list):.4f}')

        # 按频率保存中间权重。
        if (epoch + 1) % args.save_freq == 0:
            save_checkpoint(model, layer_transforms, args, epoch + 1,
                          os.path.join(args.save_path, f'epoch_{epoch + 1}.pth'),
                          cross_attn=cross_attn)

    # 保存最终权重。
    final_ckp_path = os.path.join(args.save_path, 'final_model.pth')
    save_checkpoint(model, layer_transforms, args, args.epoch, final_ckp_path,
                   cross_attn=cross_attn)

    logger.info(f'训练完成，模型已保存到 {final_ckp_path}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser("Multimodal AD Training", add_help=True)
    parser.add_argument("--train_data_path", type=str, default="/home/hyn/work/dataset/AD/mvtec", help="train dataset path")
    parser.add_argument("--save_path", type=str, default='./checkpoints', help='path to save results')
    parser.add_argument("--train_dataset", type=str, default='mvtec', help="train dataset name")
    parser.add_argument("--backbone", type=str, default="ViT-L/14@336px",
                        choices=ViPAD_lib.available_models(), help="CLIP backbone to use")
    parser.add_argument("--feature_config", type=str, default=os.path.join('configs', 'backbone_layers.yaml'),
                        help="YAML file specifying default feature layers per backbone")
    parser.add_argument("--features_list", type=int, nargs="*", default=[6, 12, 18, 24],
                        help="Override feature layers (falls back to YAML config if omitted)")
    parser.add_argument("--epoch", type=int, default=15, help="epochs")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=8, help="batch size")
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--print_freq", type=int, default=1, help="print frequency")
    parser.add_argument("--save_freq", type=int, default=1, help="save frequency")
    parser.add_argument("--seed", type=int, default=111, help="random seed")
    parser.add_argument("--device", type=str, default="cuda:1", help="device to use")
    parser.add_argument("--enable_text_branch", action="store_true",
                        help="enable CLIP text prototypes, text anomaly maps, and visual-text alignment")
    parser.add_argument("--text_align_loss_weight", type=float, default=0.2,
                        help="loss weight for aligning visual tokens to text normal/anomaly prototypes")
    parser.add_argument("--text_map_loss_weight", type=float, default=0.5,
                        help="loss weight for text anomaly map segmentation/classification losses")
    parser.add_argument("--text_align_margin", type=float, default=0.2,
                        help="margin used by visual-text negative alignment terms")
    parser.add_argument("--fusion_mode", type=str, default="dynamic",
                        choices=["visual", "text", "fixed", "dynamic"],
                        help="default visual/text map fusion mode stored in multimodal checkpoints")
    parser.add_argument("--text_fusion_weight", type=float, default=0.35,
                        help="fixed text-map weight used when fusion_mode=fixed")

    args = parser.parse_args()
    setup_seed(args.seed)
    device = torch.device(args.device)
    train(args)

