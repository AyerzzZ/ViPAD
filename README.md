# ViPAD 多模态异常检测工程

ViPAD 是一个面向工业异常检测的训练、批量测试和单张图片推理工程。当前版本基于冻结的 CLIP ViT 视觉主干，在视觉侧学习正常/异常 token，并结合空间交叉注意力、多层特征变换、CLIP 文本原型和视觉/文本异常图动态融合，输出图像级异常分数与像素级异常热力图。

## 1. 工程结构

```text
ViPAD/
  train.py                         # 训练入口
  test.py                          # 批量测试入口
  infer_single.py                  # 单张图片推理入口
  dataset.py                       # meta.json 数据读取
  ViPAD_lib/                       # 模型定义、CLIP 加载、tokenizer、transform
  utils/                           # 损失、指标、异常图、多模态融合、可视化等工具
  generate_dataset_json/           # 数据集 meta.json 生成脚本
  scripts/
    run_multimodal_ad.ps1          # 训练 + 批量测试示例
    infer_single_image.ps1         # 单张图片推理示例
    CLIP.sh                        # Bash 运行示例
  test_mvtec/
    mvtec_class_thresholds.csv     # 每个类别的推理阈值
```

## 2. 核心思路

模型使用冻结的 CLIP ViT 作为视觉主干，并在 token 序列中加入两个可训练 token：

```text
[anomaly_token, normal_token, class_token, patch_1, patch_2, ..., patch_N]
```

- `normal_token`：学习正常视觉原型。
- `anomaly_token`：学习异常视觉原型。
- `patch_tokens`：表示图像局部区域。

推理时，每个 patch 分别与 normal/anomaly token 计算相似度，得到视觉异常图。启用文本分支时，模型还会根据类别名构造文本 prompt，例如：

```text
a photo of a normal bottle.
a photo of a defective bottle.
```

然后用 CLIP text encoder 生成正常/异常文本原型，进一步生成文本异常图。最终视觉异常图和文本异常图会通过动态融合得到最终 anomaly map。

## 3. 训练

示例脚本：

```powershell
cd D:\Exeperiment\VisualAD-main\ViPAD
.\scripts\run_multimodal_ad.ps1
```

该脚本默认：

- 使用 `dataset/VisA` 训练。
- 保存权重到 `checkpoints/vipad_multimodal_visa/final_model.pth`。
- 测试 BTAD 和 MVTec。
- MVTec 测试时默认忽略 `dial` 类。

训练核心参数在脚本中：

```powershell
--epoch 15
--batch_size 2
--image_size 518
--enable_text_branch
--fusion_mode dynamic
--text_align_loss_weight 0.2
--text_map_loss_weight 0.5
--text_fusion_weight 0.35
```

## 4. 批量测试

手动运行 MVTec 测试：

```powershell
cd D:\Exeperiment\VisualAD-main\ViPAD
D:\Anaconda\envs\VisualAD\python.exe test.py `
  --test_data_path ..\dataset\mvtec_anomaly_detection `
  --test_dataset mvtec `
  --checkpoint_path ..\checkpoints\vipad_multimodal_visa\final_model.pth `
  --save_path test_mvtec `
  --device cuda:0 `
  --sigma 4 `
  --topk_ratio 0.01
```

如果只想重新生成指标和阈值，不想重复导出每张图的热力图，可以加：

```powershell
--skip_visual_export
```

批量测试输出：

```text
test_mvtec/
  log.txt
  mvtec_metrics.csv
  mvtec_class_thresholds.csv
  mvtec_anomaly_scores.csv              # 未跳过可视化导出时生成
  heatmaps/mvtec/{class_name}/          # 未跳过可视化导出时生成
```

### 类别阈值文件

`test.py` 会根据批量测试得到的图像级异常分数和真实标签，为每个类别估计一个最佳 F1 阈值，并保存到：

```text
ViPAD/test_mvtec/mvtec_class_thresholds.csv
```

示例：

```text
class_name,threshold,source,best_f1,...
bottle,0.61134914,best_f1,0.94736842,...
```

这个文件会被单张图片推理自动读取，用于判断 `normal/anomaly`。

## 5. 单张图片推理

运行：

```powershell
cd D:\Exeperiment\VisualAD-main\ViPAD
.\scripts\infer_single_image.ps1
```

单张推理脚本中需要关注的配置：

```powershell
$ImagePath = Join-Path $RepoRoot "dataset\mvtec_anomaly_detection\bottle\test\broken_small\000.png"
$GtPath = Join-Path $RepoRoot "dataset\mvtec_anomaly_detection\bottle\ground_truth\broken_small\000_mask.png"
$ClassName = "bottle"
$ThresholdPath = Join-Path $ProjectRoot "test_mvtec\mvtec_class_thresholds.csv"
```

如果推理的是 MVTec 的 `good` 样本，因为 good 类没有 GT mask，需要把 `$GtPath` 留空：

```powershell
$ImagePath = Join-Path $RepoRoot "dataset\mvtec_anomaly_detection\bottle\test\good\000.png"
$GtPath = ""
$ClassName = "bottle"
```

脚本会把阈值文件传给 `infer_single.py`：

```powershell
--threshold_path test_mvtec\mvtec_class_thresholds.csv
```

`infer_single.py` 会根据 `class_name` 自动匹配对应类别阈值。如果找不到类别阈值，会尝试使用 `__global__` 阈值；再找不到时才回退到脚本里的手动阈值：

```powershell
--threshold 0.0
```

单张推理输出：

```text
single_image_results/
  {image_name}_pred_{normal/anomaly}_score_{score}.png
  single_image_result.csv
```

`single_image_result.csv` 会记录：

- 图片路径
- GT 路径
- 类别名
- 异常分数
- 实际使用的 threshold
- threshold 来源
- threshold 文件路径
- 预测类别
- 可视化图片路径

可视化图片包含三列：

```text
Original image | Pred heatmap | GT mask
```

## 6. 阈值逻辑说明

单图推理中的 `threshold` 不再只靠手动填写。当前优先级如下：

1. 如果传入 `--threshold_path`，从 CSV 中读取当前类别的阈值。
2. 如果当前类别不存在，读取 `__global__` 阈值。
3. 如果阈值文件不存在或不可用，使用 `--threshold` 的手动值。

判断逻辑：

```python
pred_label = "anomaly" if score > threshold else "normal"
```

因此，threshold 只影响最终 `normal/anomaly` 判断，不影响异常热力图和异常分数本身。

## 7. 结果指标

`mvtec_metrics.csv` 包含：

- `Pixel-AUROC`
- `Pixel-F1`
- `Pixel-AP`
- `Pixel-AUPRO`
- `Sample-AUROC`
- `Sample-F1`
- `Sample-AP`

注意：当前代码中 `Pixel-AUPRO` 默认仍为 `0`，虽然保留了 AUPRO 计算函数，但主流程没有启用实际 AUPRO 计算。

## 8. 常见问题

### good 类没有 GT 怎么办？

把 `$GtPath` 设为空：

```powershell
$GtPath = ""
```

程序会自动生成空白 GT mask，并继续推理。

### 为什么脚本里还有 `--threshold 0.0`？

这是兜底阈值。只要 `test_mvtec/mvtec_class_thresholds.csv` 存在，单图推理会优先使用类别阈值，而不是这个手动值。

### 换类别时需要改哪里？

至少改这三项：

```powershell
$ImagePath = ...
$GtPath = ...
$ClassName = "目标类别名"
```

类别名需要和 `mvtec_class_thresholds.csv` 中的 `class_name` 对应，例如 `bottle`、`cable`、`capsule`。

### Python 环境路径为什么还是 VisualAD？

脚本使用：

```powershell
D:\Anaconda\envs\VisualAD\python.exe
```

这是当前机器上可用的虚拟环境名称，不是工程名称。工程名称已经是 `ViPAD`。

## 9. 推荐运行顺序

1. 确认数据集和权重存在。
2. 跑批量测试生成指标和类别阈值：

```powershell
D:\Anaconda\envs\VisualAD\python.exe test.py `
  --test_data_path ..\dataset\mvtec_anomaly_detection `
  --test_dataset mvtec `
  --checkpoint_path ..\checkpoints\vipad_multimodal_visa\final_model.pth `
  --save_path test_mvtec `
  --device cuda:0 `
  --sigma 4 `
  --topk_ratio 0.01 `
  --skip_visual_export
```

3. 跑单张图片推理：

```powershell
.\scripts\infer_single_image.ps1
```
