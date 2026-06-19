$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$RepoRoot = Resolve-Path (Join-Path $ProjectRoot "..")
Set-Location $ProjectRoot

$Python = "D:\Anaconda\envs\VisualAD\python.exe"
$Device = "cuda:0"

# Change these values to run another image.
# For MVTec good images, keep $GtPath empty because good images have no GT mask.
$ImagePath = Join-Path $RepoRoot "dataset\mvtec_anomaly_detection\bottle\test\broken_small\000.png"
$GtPath = Join-Path $RepoRoot "dataset\mvtec_anomaly_detection\bottle\ground_truth\broken_small\000_mask.png"
$ClassName = "bottle"
$Checkpoint = Join-Path $RepoRoot "checkpoints\vipad_multimodal_visa\final_model.pth"
$SaveDir = Join-Path $ProjectRoot "single_image_results"
$ShowVisualization = $true
$ThresholdPath = Join-Path $ProjectRoot "test_mvtec\mvtec_class_thresholds.csv"


if (-not (Test-Path $ImagePath)) {
    throw "Image path does not exist: $ImagePath"
}

if (-not (Test-Path $Checkpoint)) {
    throw "Checkpoint path does not exist: $Checkpoint"
}

$ArgsList = @(
    "infer_single.py",
    "--image_path", [string]$ImagePath,
    "--class_name", [string]$ClassName,
    "--checkpoint_path", [string]$Checkpoint,
    "--save_dir", [string]$SaveDir,
    "--device", [string]$Device,
    "--sigma", "4",
    "--topk_ratio", "0.01",
    "--threshold", "0.0"
)

if ($ShowVisualization) {
    $ArgsList += "--show_visualization"
}
else {
    $ArgsList += "--no-show_visualization"
}

if ($GtPath -and (Test-Path $GtPath)) {
    $ArgsList += @("--gt_path", [string]$GtPath)
}
elseif ($GtPath) {
    Write-Host "GT path does not exist, using blank GT mask: $GtPath"
}

if (Test-Path $ThresholdPath) {
    $ArgsList += @("--threshold_path", [string]$ThresholdPath)
}
else {
    Write-Host "Threshold file does not exist, using manual fallback threshold: $ThresholdPath"
}

& $Python @ArgsList
