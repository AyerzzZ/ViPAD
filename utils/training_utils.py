"""
训练辅助函数：参数检查、优化器构建、特征变换和分割监督损失。
"""
import torch
import torch.nn as nn
from .feature_transform import create_feature_transform


def print_training_parameters(args, logger):
    """训练开始前打印关键参数。"""
    logger.info(f"Training: {args.train_dataset} | Backbone: {args.backbone} | "
                f"Epochs: {args.epoch} | BS: {args.batch_size} | LR: {args.learning_rate} | "
                f"Image: {args.image_size} | Layers: {args.features_list}")


def validate_training_setup(args, model, device, logger):
    """检查训练设备、模型前向和数据路径是否可用。"""
    if isinstance(device, str):
        device = torch.device(device)

    if device.type == 'cuda':
        dummy_input = torch.randn(args.batch_size, 3, args.image_size, args.image_size).to(device)
        with torch.no_grad():
            _ = model.encode_image(dummy_input, args.features_list)
        del dummy_input
        torch.cuda.empty_cache()

    import os
    if not os.path.exists(args.train_data_path):
        raise FileNotFoundError(f"Training data path does not exist: {args.train_data_path}")


def setup_model_training(model):
    """冻结主干参数，仅开放需要训练的轻量模块。"""
    for param in model.parameters():
        param.requires_grad = False

    model.visual.anomaly_token.requires_grad = True
    model.visual.normal_token.requires_grad = True

    ln_post = getattr(model.visual, "ln_post", None)
    if ln_post is not None:
        ln_post.weight.requires_grad = True
        ln_post.bias.requires_grad = True


def create_optimizer(model, layer_transforms, args, cross_attn=None):
    """为不同模块设置学习率并创建优化器。"""
    optimizer_params = [
        {'params': [model.visual.anomaly_token], 'lr': args.learning_rate, 'weight_decay': 0.01},
        {'params': [model.visual.normal_token], 'lr': args.learning_rate, 'weight_decay': 0.01},
    ]

    ln_post = getattr(model.visual, "ln_post", None)
    if ln_post is not None:
        optimizer_params.append({
            'params': [ln_post.weight, ln_post.bias],
            'lr': args.learning_rate * 0.1,
            'weight_decay': 0.01
        })

    for transform in layer_transforms.values():
        optimizer_params.append({
            'params': transform.parameters(),
            'lr': args.learning_rate * 0.1,
            'weight_decay': 0.01
        })

    if cross_attn is not None:
        optimizer_params.append({
            'params': cross_attn.parameters(),
            'lr': args.learning_rate * 0.1,
            'weight_decay': 0.01
        })

    return torch.optim.AdamW(optimizer_params, betas=(0.9, 0.999))


def setup_feature_transforms(features_list, device, feature_dim):
    """为指定层创建特征变换模块。"""
    layer_transforms = nn.ModuleDict()
    for layer_idx in features_list:
        hidden_dim = int(feature_dim * 1.0)
        layer_transforms[f'layer_{layer_idx}'] = create_feature_transform(
            transform_type="mlp", input_dim=feature_dim,
            hidden_dim=hidden_dim,
            output_dim=feature_dim, dropout=0.1
        ).to(device)
    return layer_transforms


def check_for_nan(tensor, name, logger, epoch=None):
    """检查张量中是否出现 NaN，并写入日志。"""
    if torch.isnan(tensor).any():
        msg = f"NaN detected in {name}"
        if epoch is not None:
            msg += f" at epoch {epoch+1}"
        logger.error(msg)
        return True
    return False


def compute_segmentation_loss(similarity_map_list, gt, loss_focal, loss_dice):
    """根据相似度图计算分割监督损失。"""
    seg_losses = []
    for similarity_map in similarity_map_list:
        # Focal 和 Dice 在这里等权使用。
        seg_losses.append(loss_focal(similarity_map, gt))
        # Dice 只使用异常通道，避免正常/异常互补通道重复计数。
        seg_losses.append(loss_dice(similarity_map[:, 1, :, :], gt))
    return sum(seg_losses) if seg_losses else torch.tensor(0.0, device=gt.device, requires_grad=False)


def validate_gradients(model, logger, epoch):
    """检查并裁剪关键可训练参数的梯度。"""
    if model.visual.anomaly_token.grad is not None:
        if check_for_nan(model.visual.anomaly_token.grad, "anomaly_token gradient", logger, epoch):
            return False
        torch.nn.utils.clip_grad_norm_([model.visual.anomaly_token], max_norm=1.0)
    
    if model.visual.normal_token.grad is not None:
        if check_for_nan(model.visual.normal_token.grad, "normal_token gradient", logger, epoch):
            return False
        torch.nn.utils.clip_grad_norm_([model.visual.normal_token], max_norm=1.0)
    
    return True


def save_checkpoint(model, layer_transforms, args, epoch, checkpoint_path, cross_attn=None):
    """Save model checkpoint"""
    transform_state_dict = {name: t.state_dict() for name, t in layer_transforms.items()}

    ln_post = getattr(model.visual, "ln_post", None)
    checkpoint_data = {
        "anomaly_token": model.visual.anomaly_token.data.clone(),
        "normal_token": model.visual.normal_token.data.clone(),
        "ln_post_weight": ln_post.weight.data.clone() if ln_post else None,
        "ln_post_bias": ln_post.bias.data.clone() if ln_post else None,
        "features_list": args.features_list,
        "image_size": args.image_size,
        "epoch": epoch,
        "backbone": args.backbone,
        "layer_transforms": transform_state_dict,
        "transform_type": "mlp",
        "enable_text_branch": getattr(args, "enable_text_branch", False),
        "text_align_loss_weight": getattr(args, "text_align_loss_weight", 0.0),
        "text_map_loss_weight": getattr(args, "text_map_loss_weight", 0.0),
        "text_align_margin": getattr(args, "text_align_margin", 0.2),
        "fusion_mode": getattr(args, "fusion_mode", "dynamic"),
        "text_fusion_weight": getattr(args, "text_fusion_weight", 0.35),
    }

    if cross_attn is not None:
        checkpoint_data["cross_attn"] = cross_attn.state_dict()
        checkpoint_data["cross_attn_config"] = {
            "num_anchors": 4,
            "dropout": 0.1,
            "res_scale_init": 0.01,
        }

    torch.save(checkpoint_data, checkpoint_path)
