"""特征变换模块：提供线性层、MLP、残差 MLP 和轻量 Adapter。"""

import torch
import torch.nn as nn


class SimpleLinearTransform(nn.Module):
    """简单线性特征变换层。"""
    def __init__(self, input_dim, output_dim=None, dropout=0.0):
        super().__init__()
        if output_dim is None:
            output_dim = input_dim

        self.transform = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        )

        # 初始化权重。
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.transform(x)


class FeatureTransformMLP(nn.Module):
    """两层 MLP 特征变换模块。"""
    def __init__(self, input_dim, hidden_dim=None, output_dim=None, dropout=0.1):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = input_dim // 2
        if output_dim is None:
            output_dim = input_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.Dropout(dropout)
        )

        # 初始化权重。
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.mlp(x)


class ResidualMLPTransform(nn.Module):
    """带残差分支的 MLP，在增强表达能力的同时保留原始视觉特征。"""

    def __init__(self, input_dim, hidden_dim=None, output_dim=None, dropout=0.1):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(16, input_dim // 2)
        if output_dim is None:
            output_dim = input_dim

        self.norm = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.Dropout(dropout)
        )

        self.residual_proj = None
        if output_dim != input_dim:
            self.residual_proj = nn.Linear(input_dim, output_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        residual = x if self.residual_proj is None else self.residual_proj(x)
        x = self.norm(x)
        x = self.mlp(x)
        return residual + x


class ResidualAdapterTransform(nn.Module):
    """轻量残差 Adapter，用少量参数微调特征并保留预训练语义。"""

    def __init__(self, input_dim, hidden_dim=None, output_dim=None, dropout=0.1, init_scale=1e-3):
        super().__init__()
        if output_dim is None:
            output_dim = input_dim
        if output_dim != input_dim:
            raise ValueError("ResidualAdapterTransform 要求 output_dim 与 input_dim 一致，才能做残差相加")
        if hidden_dim is None:
            hidden_dim = max(16, input_dim // 4)

        self.pre_norm = nn.LayerNorm(input_dim)
        self.down_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.act = nn.GELU()
        self.up_proj = nn.Linear(hidden_dim, input_dim, bias=False)

        self.context_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
            nn.Sigmoid()
        )

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.res_scale = nn.Parameter(torch.ones(1) * init_scale)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.down_proj.weight)
        nn.init.zeros_(self.up_proj.weight)
        for module in self.context_gate:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        residual = x
        x = self.pre_norm(x)
        adapter = self.down_proj(x)
        gate = self.context_gate(adapter)
        adapter = self.act(adapter)
        adapter = adapter * gate
        adapter = self.up_proj(adapter)
        adapter = self.dropout(adapter)
        return residual + self.res_scale * adapter


class LeakyReLUTransform(nn.Module):
    """Linear + LeakyReLU 组成的特征变换层。"""
    def __init__(self, input_dim, hidden_dim=None, output_dim=None, dropout=0.1, negative_slope=0.01):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = input_dim // 2
        if output_dim is None:
            output_dim = input_dim

        self.transform = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=negative_slope),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LeakyReLU(negative_slope=negative_slope),
            nn.Dropout(dropout)
        )

        # 初始化权重。
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.01, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.transform(x)


def create_feature_transform(transform_type="linear", input_dim=1024, hidden_dim=None, output_dim=None, dropout=0.1, negative_slope=0.01):
    """
    根据配置创建特征变换模块。

    transform_type 可选："linear"、"mlp"、"mlp_residual"、"adapter"、"leakyrelu"。
    """
    if transform_type == "linear":
        return SimpleLinearTransform(input_dim, output_dim, dropout)
    elif transform_type == "mlp":
        return FeatureTransformMLP(input_dim, hidden_dim, output_dim, dropout)
    elif transform_type == "mlp_residual":
        return ResidualMLPTransform(input_dim, hidden_dim, output_dim, dropout)
    elif transform_type == "adapter":
        return ResidualAdapterTransform(input_dim, hidden_dim, output_dim, dropout)
    elif transform_type == "leakyrelu":
        return LeakyReLUTransform(input_dim, hidden_dim, output_dim, dropout, negative_slope)
    else:
        raise ValueError(f"不支持的 transform_type: {transform_type}，请使用 linear/mlp/mlp_residual/adapter/leakyrelu")


# 保留旧类名，兼容已有权重或脚本。
LinearTransform = SimpleLinearTransform
MLPTransform = FeatureTransformMLP
