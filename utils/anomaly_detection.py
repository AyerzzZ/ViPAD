"""异常图生成工具。"""
import torch
import torch.nn.functional as F
import numpy as np


def generate_anomaly_map_from_tokens(anomaly_features, normal_features, patch_tokens, image_size):
    """
    使用异常/正常 token 与 patch 特征的余弦相似度生成像素级异常图。
    """
    B = anomaly_features.shape[0]
    
    # 分别计算每个 patch 与异常/正常 token 的相似度。
    anomaly_sim = torch.cosine_similarity(
        patch_tokens, anomaly_features.unsqueeze(1), dim=2
    )  # [B, num_patches]
    
    normal_sim = torch.cosine_similarity(
        patch_tokens, normal_features.unsqueeze(1), dim=2
    )  # [B, num_patches]
    
    # 异常得分取异常相似度减去正常相似度。
    anomaly_score = anomaly_sim - normal_sim  # [B, num_patches]
    
    # 将一维 patch 得分还原为空间网格。
    patch_size = int(np.sqrt(anomaly_score.shape[1]))
    anomaly_map = anomaly_score.reshape(B, patch_size, patch_size)
    
    # 上采样到目标图像尺寸。
    anomaly_map = F.interpolate(
        anomaly_map.unsqueeze(1), 
        size=(image_size, image_size), 
        mode='bilinear', 
        align_corners=False
    ).squeeze(1)
    
    return anomaly_map
