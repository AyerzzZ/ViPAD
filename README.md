# ViPAD 工程框架说明

本文档说明迁移并改名后的 `ViPAD` 工程结构、核心模块、训练流程、批量测试流程、单图推理流程和当前实现中需要注意的行为。

## 1. 工程定位

ViPAD 是一个面向工业异常检测的多模态工程。当前实现保留冻结 CLIP ViT 视觉主干，在视觉侧训练正常/异常 token 和轻量增强模块；同时可以启用 CLIP 文本编码器，用类别名构造正常/异常文本原型，生成文本异常图，并与视觉异常图融合。

整体目标：

- 输出像素级异常热力图。
- 输出图像级异常分数。
- 支持跨数据集测试。
- 支持逐图可视化和 CSV 结果保存。
- 支持单张图片快速推理。

## 2. 顶层目录

```text
ViPAD/
  train.py
  test.py
  infer_single.py
  dataset.py
  README_CN.md
  PROJECT_FRAMEWORK_CN.md
  requirements.txt
  ViPAD_lib/
  utils/
  generate_dataset_json/
  scripts/
  test_mvtec/
```

主要职责：

| 路径 | 作用 |
| --- | --- |
| `train.py` | 训练入口，加载 CLIP/ViPAD、数据集、损失函数和优化器，保存 checkpoint。 |
| `test.py` | 批量测试入口，加载 checkpoint，计算指标，导出 CSV 和三列可视化图。 |
| `infer_single.py` | 单张图片推理入口，输出原图、GT、预测热力图和预测类别。 |
| `dataset.py` | 读取数据集 `meta.json`，返回图像、mask、类别名、图像级标签和路径。 |
| `ViPAD_lib/` | ViPAD 模型定义、CLIP 权重加载、tokenizer、图像变换和常量。 |
| `utils/` | 异常图、损失、指标、训练辅助、多模态融合、可视化等工具模块。 |
| `generate_dataset_json/` | 生成不同数据集的 `meta.json`。 |
| `scripts/` | PowerShell/Bash 运行脚本。 |
| `test_mvtec/` | 当前保留的 MVTec 测试输出。 |

## 3. 数据模块

### 3.1 meta.json 格式

工程统一从每个数据集根目录下读取 `meta.json`，典型格式如下：

```json
{
  "train": {
    "class_name": [
      {
        "img_path": "relative/path/to/image.png",
        "mask_path": "relative/path/to/mask.png",
        "cls_name": "class_name",
        "specie_name": "defect_type",
        "anomaly": 0
      }
    ]
  },
  "test": {
    "class_name": []
  }
}
```

字段含义：

| 字段 | 含义 |
| --- | --- |
| `img_path` | 相对数据集根目录的图片路径。 |
| `mask_path` | 相对数据集根目录的 GT mask 路径。正常图通常为空或占位。 |
| `cls_name` | 类别名，例如 `bottle`、`capsule`、`candle`。 |
| `specie_name` | 缺陷类型或子类名。 |
| `anomaly` | 图像级标签，`0` 表示 normal，`1` 表示 anomaly。 |

### 3.2 Dataset 返回值

`dataset.py` 中的 `Dataset` 返回如下字典：

```python
{
    "img": img,
    "img_mask": img_mask,
    "cls_name": cls_name,
    "anomaly": anomaly,
    "img_path": absolute_image_path,
    "cls_id": cls_id,
}
```

MVTec 标签逻辑通常为：

```text
good -> anomaly=0
其他缺陷类型 -> anomaly=1
```

VisA 标签逻辑为：

```text
normal -> anomaly=0
anomaly -> anomaly=1
```

## 4. 模型模块

模型相关代码位于：

```text
ViPAD_lib/
  ViPAD.py
  build_model.py
  model_load.py
  simple_tokenizer.py
  transform.py
  constants.py
  bpe_simple_vocab_16e6.txt.gz
```

### 4.1 ViPAD_lib/ViPAD.py

该文件定义核心网络结构，包括：

- `LayerNorm`
- `QuickGELU`
- `ResidualAttentionBlock`
- `Transformer`
- `VisionTransformer`
- `ViPAD`

视觉输入经过 CLIP ViT patch embedding 后，当前工程会在 token 序列前加入两个可训练 token：

```text
[anomaly_token, normal_token, class_token, patch_1, patch_2, ..., patch_N]
```

含义：

| token | 作用 |
| --- | --- |
| `anomaly_token` | 学习异常视觉原型。 |
| `normal_token` | 学习正常视觉原型。 |
| `class_token` | 保留 CLIP 原始类别 token。 |
| `patch_tokens` | 图像局部区域特征。 |

`encode_image` 返回：

```python
{
    "anomaly_features": anomaly_features,
    "normal_features": normal_features,
    "class_features": class_features,
    "patch_tokens": patch_tokens,
    "patch_start_idx": 3,
}
```

其中 `patch_start_idx=3` 表示 patch token 从序列第 3 个位置之后开始。

### 4.2 模型加载

`ViPAD_lib/model_load.py` 负责：

- 根据 backbone 名称找到 CLIP 权重。
- 调用 `build_model.py` 构造 ViPAD。
- 加载 CLIP state dict。
- 返回模型和预处理 transform。

`ViPAD_lib/build_model.py` 负责：

- 从 CLIP 权重推断 ViT 配置。
- 构造 `ViPAD`。
- 将原始位置编码映射到新的位置编码结构。
- 初始化 `anomaly_token`、`normal_token`、`anomaly_pos`、`normal_pos`。

## 5. 视觉增强模块

### 5.1 空间感知交叉注意力

文件：

```text
utils/spatial_cross_attention.py
```

核心类：

- `SpatialBottleneckAttention`
- `LayerAdaptiveCrossAttention`

作用：

- 使用 patch token 的空间上下文增强 `anomaly_token` 和 `normal_token`。
- 针对不同 ViT 层使用独立参数。
- 通过残差写回 token，降低对原始 CLIP 表达的破坏。

当前默认使用层：

```python
features_list = [6, 12, 18, 24]
```

### 5.2 层级特征变换

文件：

```text
utils/feature_transform.py
```

提供多种轻量特征变换模块：

- `SimpleLinearTransform`
- `FeatureTransformMLP`
- `ResidualMLPTransform`
- `ResidualAdapterTransform`
- `LeakyReLUTransform`

训练时会为每个特征层创建 MLP，用来调整不同层的 patch feature，使其更适合异常图计算。

## 6. 文本多模态模块

文件：

```text
utils/multimodal.py
```

核心函数：

- `clean_class_name`
- `tokenize`
- `build_prompt_pair`
- `encode_text_prototypes`
- `generate_text_anomaly_map`
- `project_visual_features`
- `visual_text_alignment_loss`
- `fuse_visual_text_maps`

### 6.1 文本原型

normal prompt 模板：

```text
a photo of a normal {}.
a close-up photo of an intact {}.
a photo of a flawless {}.
a photo of a good {}.
```

anomaly prompt 模板：

```text
a photo of a defective {}.
a close-up photo of a damaged {}.
a photo of an anomalous {}.
a photo of a broken {}.
```

流程：

```text
class_name
  -> normal/anomaly prompt
  -> tokenizer
  -> CLIP text encoder
  -> normalize
  -> prompt mean pooling
  -> normal_text_proto / anomaly_text_proto
```

### 6.2 文本异常图

文本异常图计算方式：

```text
text_anomaly_similarity = cos(patch_feature, text_anomaly_proto)
text_normal_similarity  = cos(patch_feature, text_normal_proto)
text_anomaly_score      = text_anomaly_similarity - text_normal_similarity
```

然后将 patch 级得分 reshape 成二维图，并上采样到 `image_size`。

### 6.3 视觉/文本融合

`fuse_visual_text_maps` 支持四种模式：

| 模式 | 含义 |
| --- | --- |
| `visual` | 只使用视觉异常图。 |
| `text` | 只使用文本异常图。 |
| `fixed` | 使用固定文本权重。 |
| `dynamic` | 根据两张异常图的置信度动态分配权重。 |

动态置信度：

```text
confidence = topk_mean(sigmoid(map)) - global_mean(sigmoid(map))
```

文本权重：

```text
text_weight = text_conf / (visual_conf + text_conf)
```

当前实现会将动态权重限制在 `[0.15, 0.85]`。

## 7. 异常图与图像级分数

### 7.1 视觉异常图

文件：

```text
utils/anomaly_detection.py
```

核心函数：

```python
generate_anomaly_map_from_tokens(
    anomaly_features,
    normal_features,
    patch_tokens,
    image_size,
)
```

计算逻辑：

```text
anomaly_sim = cosine_similarity(patch_tokens, anomaly_features)
normal_sim  = cosine_similarity(patch_tokens, normal_features)
score       = anomaly_sim - normal_sim
```

然后将 patch 分数上采样为像素级 anomaly map。

### 7.2 图像级异常分数

文件：

```text
utils/scoring.py
```

核心函数：

```python
reduce_anomaly_map(...)
```

支持：

| 模式 | 含义 |
| --- | --- |
| `topk_mean` | 取异常图最高 Top-K 区域均值，当前默认使用。 |
| `softmax` | 用 softmax 权重聚合异常图。 |
| `mean` | 全图平均。 |

默认：

```python
DEFAULT_TOPK_RATIO = 0.01
```

## 8. 训练流程

入口：

```text
train.py
```

整体流程：

```text
解析参数
  -> 固定随机种子
  -> 加载 CLIP/ViPAD
  -> 构建图像预处理
  -> 构建空间交叉注意力
  -> 读取 Dataset
  -> 构建 layer_transforms
  -> 冻结主干，只开放轻量参数
  -> 创建优化器
  -> 训练循环
  -> 保存 checkpoint
```

可训练参数主要包括：

- `model.visual.anomaly_token`
- `model.visual.normal_token`
- `model.visual.ln_post`
- `layer_transforms`
- `cross_attn`

CLIP ViT 主干大部分保持冻结。

训练损失包括：

- 图像级分类损失：异常图经 Top-K 聚合后与 `items["anomaly"]` 做 BCE。
- 像素级分割损失：使用 GT mask 计算 Focal Loss 和 Dice Loss。
- token 对比损失：拉开 normal/anomaly token。
- 文本分支损失：启用 `--enable_text_branch` 后包含视觉文本对齐损失、文本异常图分类损失和文本异常图分割损失。

checkpoint 保存内容包括：

- 正常/异常 token。
- 特征层列表和图像尺寸。
- layer transforms。
- cross attention。
- 文本分支配置。
- backbone 名称。

## 9. 批量测试流程

入口：

```text
test.py
```

整体流程：

```text
解析参数
  -> 加载 checkpoint
  -> 恢复 backbone/image_size/features_list/text config
  -> 加载 ViPAD 主干
  -> 恢复 normal/anomaly token
  -> 恢复 layer_transforms 和 cross_attn
  -> 构建 Dataset
  -> 遍历测试集
  -> 生成视觉异常图
  -> 可选生成文本异常图
  -> 融合异常图
  -> 高斯平滑
  -> Top-K 聚合图像级分数
  -> 计算指标
  -> 导出 CSV 和可视化图
```

MVTec 测试时，`test.py` 默认忽略 `dial` 类：

```python
if args.test_dataset == "mvtec" and "dial" not in ignore_classes:
    ignore_classes.append("dial")
```

主要输出：

```text
save_path/
  log.txt
  mvtec_metrics.csv
  mvtec_anomaly_scores.csv
  heatmaps/
    mvtec/
      bottle/
      cable/
      ...
```

指标 CSV 包含：

- `Pixel-AUROC`
- `Pixel-F1`
- `Pixel-AP`
- `Pixel-AUPRO`
- `Sample-AUROC`
- `Sample-F1`
- `Sample-AP`

注意：当前 `Pixel-AUPRO` 在 `compute_metrics` 中仍为 `0`，代码保留了 `cal_pro_score`，但默认没有启用实际 AUPRO 计算。

## 10. 单图推理流程

入口：

```text
infer_single.py
```

整体流程：

```text
读取 image_path
  -> 读取可选 gt_path
  -> 加载 checkpoint
  -> 恢复模型轻量模块
  -> 生成视觉异常图
  -> 可选生成文本异常图
  -> 融合异常图
  -> 高斯平滑
  -> Top-K 聚合异常分数
  -> score > threshold 判定为 anomaly，否则 normal
  -> 保存三列可视化图和 CSV
```

输出：

```text
single_image_results/
  image_name_pred_anomaly_score_xxxx.png
  single_image_result.csv
```

可视化图顺序：

```text
Original image | GT | Prediction heatmap
```

第三列标题包含：

```text
Prediction: normal/anomaly | score: xxxx
```

## 11. 脚本说明

工程内脚本：

| 脚本 | 作用 |
| --- | --- |
| `ViPAD/scripts/run_multimodal_ad.ps1` | Windows 下训练 VisA 并测试 BTAD/MVTec。 |
| `ViPAD/scripts/infer_single_image.ps1` | Windows 下单图推理示例。 |
| `ViPAD/scripts/CLIP.sh` | Bash 版训练和测试脚本。 |

仓库根目录脚本：

| 脚本 | 作用 |
| --- | --- |
| `scripts/ViPAD_multimodal.ps1` | 从仓库根目录启动完整训练和测试流程。 |
| `scripts/CLIP.sh` | 从仓库根目录启动 Bash 版完整流程。 |

脚本路径都按当前位置自动推导：

- 数据集：`../dataset/`
- 权重：`../checkpoints/vipad_multimodal_visa/`
- 工程：`ViPAD/`

PowerShell 脚本中的 Python 解释器仍为：

```powershell
D:\Anaconda\envs\VisualAD\python.exe
```

这是当前机器上的可用虚拟环境名称，不是工程名。

## 12. Zero-shot 与多模态说明

ViPAD 保持跨数据集使用能力的原因：

- CLIP ViT 主干保持冻结。
- 训练主要更新少量 token 和轻量模块。
- 文本分支基于 `class_name` 动态构造 prompt，不依赖固定分类头。
- 测试时可以对未训练数据集类别生成文本 normal/anomaly 原型。

需要注意：

- 如果训练时使用了目标测试数据集的异常样本，就不再是严格的 cross-dataset zero-shot。
- 当前 `Dataset` 默认 `mode="test"`，如果 `train.py` 未显式传入 `mode="train"`，训练会读取 `meta.json` 的 test split。这个行为如果要严格做训练集训练，需要在 `train.py` 中显式设置。
- 单图推理默认阈值 `threshold=0.0` 只是默认值，实际项目中建议用验证集或业务标准确定阈值。

## 13. 推荐阅读顺序

建议按以下顺序看代码：

1. `README_CN.md`
2. `PROJECT_FRAMEWORK_CN.md`
3. `dataset.py`
4. `ViPAD_lib/ViPAD.py`
5. `ViPAD_lib/model_load.py`
6. `utils/multimodal.py`
7. `utils/spatial_cross_attention.py`
8. `utils/feature_transform.py`
9. `train.py`
10. `test.py`
11. `infer_single.py`
12. `utils/metrics.py`
13. `utils/visualization.py`
