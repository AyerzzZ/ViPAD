"""空间感知交叉注意力：利用 patch 上下文增强异常/正常 token。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialBottleneckAttention(nn.Module):
    """
    空间瓶颈注意力。

    使用少量可学习锚点查询 patch 特征，再通过 token 引导门控将上下文写回 token。
    """

    def __init__(self, embed_dim, num_anchors=8, dropout=0.1, max_patches=1536, res_scale_init=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_anchors = num_anchors
        self.max_patches = max_patches
        self.res_scale_init = res_scale_init

        # 可学习锚点查询，数量远少于 patch，控制计算量。
        self.anchor_queries = nn.Parameter(torch.randn(num_anchors, embed_dim) * 0.02)

        # 位置编码用于 Key，保留 patch 的空间信息。
        self.pos_encoding = nn.Parameter(torch.randn(1, max_patches, embed_dim) * 0.02)

        # Query/Key/Value 投影。
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # 投影后归一化。
        self.q_norm = nn.LayerNorm(embed_dim)
        self.k_norm = nn.LayerNorm(embed_dim)

        # token 引导门控，用原 token 控制锚点聚合强度。
        self.gate = nn.Sequential(
            nn.Linear(embed_dim, num_anchors),
            nn.Sigmoid(),
        )

        # 输出投影与残差缩放。
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.res_scale = nn.Parameter(torch.ones(1) * res_scale_init)

        self._init_weights()

    def _init_weights(self):
        """初始化权重。"""
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, token_features, patch_tokens):
        """
        token_features: [B, C]，异常或正常 token。
        patch_tokens: [B, N, C]，当前层 patch 特征。
        """
        batch_size, num_patches, channels = patch_tokens.shape

        # 1. 从可学习锚点构造 Query。
        anchor_q = self.anchor_queries.unsqueeze(0).expand(batch_size, -1, -1)
        query = self.q_norm(self.q_proj(anchor_q))

        # 2. patch 加位置编码后构造 Key。
        patch_with_pos = patch_tokens + self.pos_encoding[:, :num_patches, :]
        key = self.k_norm(self.k_proj(patch_with_pos))

        # 3. 直接由 patch 投影得到 Value。
        value = self.v_proj(patch_tokens)

        # 4. 计算缩放点积注意力并聚合 Value。
        attn = torch.bmm(query, key.transpose(1, 2)) * (channels ** -0.5)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        aggregated = torch.bmm(attn, value)

        # 5. 由原 token 产生门控权重，控制各锚点贡献。
        gate_weights = self.gate(token_features).unsqueeze(-1)
        gated_agg = (aggregated * gate_weights).sum(dim=1)

        # 6. 输出投影并做残差连接，避免破坏原 token 表达。
        output = self.dropout(self.out_proj(gated_agg))
        return token_features + self.res_scale * output


class LayerAdaptiveCrossAttention(nn.Module):
    """
    为不同层建立独立的空间注意力模块。

    低层更偏纹理，高层更偏语义，因此各层使用独立参数。
    """

    def __init__(self, layers, embed_dim, num_anchors=8, dropout=0.1, max_patches=1536,
                 res_scale_init=0.1):
        super().__init__()
        self.layers = layers
        self.layer_attentions = nn.ModuleDict()
        for layer_id in layers:
            self.layer_attentions[f"layer_{layer_id}"] = SpatialBottleneckAttention(
                embed_dim=embed_dim,
                num_anchors=num_anchors,
                dropout=dropout,
                max_patches=max_patches,
                res_scale_init=res_scale_init,
            )

    def forward(self, anomaly_token, normal_token, patch_tokens_list, layer_ids):
        """对每层 patch 特征分别增强异常/正常 token。"""
        enhanced_features = []

        for layer_id, patch_tokens in zip(layer_ids, patch_tokens_list):
            layer_key = f"layer_{layer_id}"
            attn_module = self.layer_attentions[layer_key]
            enhanced_features.append({
                "anomaly": attn_module(anomaly_token, patch_tokens),
                "normal": attn_module(normal_token, patch_tokens),
                "patches": patch_tokens,
            })

        return enhanced_features

    def get_num_parameters(self):
        """返回模块参数量。"""
        return sum(p.numel() for p in self.parameters())


def build_layer_adaptive_cross_attention(layers, embed_dim, num_anchors=8, dropout=0.1,
                                          max_patches=1536, res_scale_init=0.1):
    """创建分层自适应交叉注意力模块。"""
    return LayerAdaptiveCrossAttention(
        layers=layers,
        embed_dim=embed_dim,
        num_anchors=num_anchors,
        dropout=dropout,
        max_patches=max_patches,
        res_scale_init=res_scale_init,
    )
