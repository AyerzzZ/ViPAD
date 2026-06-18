$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$RepoRoot = Resolve-Path (Join-Path $ProjectRoot "..")
Set-Location $ProjectRoot

$Device = "cuda:0"
$Python = "D:\Anaconda\envs\VisualAD\python.exe"
$Backbone = "ViT-L/14@336px"

$SavePath = Join-Path $RepoRoot "checkpoints\vipad_multimodal_visa"
$ResultRoot = Join-Path $ProjectRoot "test_results\vipad_multimodal_visa"
$Checkpoint = Join-Path $SavePath "final_model.pth"

$VisaRoot = Join-Path $RepoRoot "dataset\VisA"
$BtadRoot = Join-Path $RepoRoot "dataset\BTAD"
$MvtecRoot = Join-Path $RepoRoot "dataset\mvtec_anomaly_detection"

if (-not (Test-Path (Join-Path $MvtecRoot "meta.json"))) {
    & $Python generate_dataset_json/mvtec.py --root $MvtecRoot
}

& $Python train.py `
    --train_data_path $VisaRoot `
    --train_dataset visa `
    --save_path $SavePath `
    --backbone $Backbone `
    --device $Device `
    --epoch 15 `
    --batch_size 2 `
    --image_size 518 `
    --enable_text_branch `
    --fusion_mode dynamic `
    --text_align_loss_weight 0.2 `
    --text_map_loss_weight 0.5 `
    --text_fusion_weight 0.35

& $Python test.py `
    --test_data_path $BtadRoot `
    --test_dataset btad `
    --checkpoint_path $Checkpoint `
    --save_path (Join-Path $ResultRoot "BTAD") `
    --device $Device `
    --sigma 4

& $Python test.py `
    --test_data_path $MvtecRoot `
    --test_dataset mvtec `
    --checkpoint_path $Checkpoint `
    --save_path (Join-Path $ResultRoot "MVTec") `
    --device $Device `
    --sigma 4

