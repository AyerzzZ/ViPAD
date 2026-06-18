$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$RepoRoot = Resolve-Path (Join-Path $ProjectRoot "..")
Set-Location $ProjectRoot

$Python = "D:\Anaconda\envs\VisualAD\python.exe"
$Device = "cuda:0"

# Edit these paths and class name before running.
$ImagePath = Join-Path $RepoRoot "dataset\mvtec_anomaly_detection\bottle\test\broken_large\000.png"
$GtPath = Join-Path $RepoRoot "dataset\mvtec_anomaly_detection\bottle\ground_truth\broken_large\000_mask.png"
$ClassName = "bottle"
$Checkpoint = Join-Path $RepoRoot "checkpoints\vipad_multimodal_visa\final_model.pth"

$SaveDir = Join-Path $ProjectRoot "single_image_results"

& $Python infer_single.py `
    --image_path $ImagePath `
    --gt_path $GtPath `
    --class_name $ClassName `
    --checkpoint_path $Checkpoint `
    --save_dir $SaveDir `
    --device $Device `
    --sigma 4 `
    --topk_ratio 0.01 `
    --threshold 0.0 `
    --show_visualization

