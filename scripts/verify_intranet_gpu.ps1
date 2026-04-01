#Requires -Version 5.1
<#
.SYNOPSIS
  在内网服务器上检测「能否使用 GPU 跑已编译的 llama-server」（无需安装 Visual Studio）。

.DESCRIPTION
  使用前提：
  1) 服务器已安装 NVIDIA 显卡驱动（能运行 nvidia-smi）。
  2) 已从「编译机」拷贝 BitNet 构建产物：至少包含 build\bin\llama-server.exe 及同目录 DLL。
  3) CUDA 版需在带 NVIDIA + VS + CUDA 的机器上编译；AMD/无 NVIDIA 的开发机构不出 CUDA 二进制。

  用法（在服务器上，进入拷贝后的 BitNet 根目录或指定路径）：
    powershell -ExecutionPolicy Bypass -File .\scripts\verify_intranet_gpu.ps1
    powershell -ExecutionPolicy Bypass -File .\scripts\verify_intranet_gpu.ps1 -BinDir "D:\deploy\BitNet\build\bin"
#>
param(
    [string]$BinDir = ""
)

$ErrorActionPreference = "Stop"

function Resolve-BinDir {
    if ($BinDir -and (Test-Path $BinDir)) { return (Resolve-Path $BinDir).Path }
    $here = Split-Path -Parent $MyInvocation.MyCommand.Path
    $root = Split-Path -Parent $here
    $cand = Join-Path $root "BitNet\build\bin"
    if (Test-Path $cand) { return (Resolve-Path $cand).Path }
    $cand2 = Join-Path $root "build\bin"
    if (Test-Path $cand2) { return (Resolve-Path $cand2).Path }
    throw "未找到 build\bin。请用 -BinDir 指定 llama-server.exe 所在目录。"
}

Write-Host "=== 1. NVIDIA 驱动与 GPU 枚举（无 NVIDIA 则无法使用 CUDA 版）===" -ForegroundColor Cyan
try {
    & nvidia-smi -L
    if ($LASTEXITCODE -ne 0) { throw "nvidia-smi 失败，请检查驱动。" }
} catch {
    Write-Host "错误: 未找到 nvidia-smi 或执行失败。服务器须安装 NVIDIA 驱动。" -ForegroundColor Red
    exit 1
}

Write-Host "`n=== 2. 简要 GPU 状态 ===" -ForegroundColor Cyan
& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

$bin = Resolve-BinDir
Write-Host "`n=== 3. 构建产物目录: $bin ===" -ForegroundColor Cyan
$exe = Join-Path $bin "llama-server.exe"
if (-not (Test-Path $exe)) {
    Write-Host "未找到 $exe ，请确认已从编译机拷贝完整 build\bin。" -ForegroundColor Red
    exit 2
}

Write-Host "`n=== 4. 同目录 DLL（CUDA/运行库应与此在一起或已在 PATH）===" -ForegroundColor Cyan
Get-ChildItem -Path $bin -Filter "*.dll" | Select-Object -First 30 Name, Length | Format-Table -AutoSize
$dllCount = (Get-ChildItem -Path $bin -Filter "*.dll").Count
Write-Host "（共 $dllCount 个 DLL，若过少可能缺 CUDA 运行库或 VC++ 运行库）"

Write-Host "`n=== 5. llama-server --help 中与 GPU 相关的提示（前几行）===" -ForegroundColor Cyan
$help = & $exe --help 2>&1 | Out-String
if ($help -match "not compiled with GPU offload") {
    Write-Host "警告: 当前 llama-server 可能为 CPU 版（未编译 GPU offload）。需在带 NVIDIA 的机器上用 GGML_CUDA 重新编译。" -ForegroundColor Yellow
}
$help -split "`n" | Select-String -Pattern "gpu|GPU|cuda|CUDA|ngl|layer" | Select-Object -First 25

Write-Host "`n=== 6. 进一步确认（需自备小型 .gguf 模型时）===" -ForegroundColor Cyan
Write-Host "在服务器上可执行（将 path\\to\\model.gguf 换成真实路径）："
Write-Host "  $exe -m path\\to\\model.gguf --n-gpu-layers 8 -c 128 -n 1"
Write-Host "运行同时另开终端执行 nvidia-smi，若 GPU 显存/利用率上升，说明 GPU 已参与推理。"
Write-Host ""
Write-Host "说明：仅安装「NVIDIA 驱动」通常不够，若启动报缺 cudart/cublas 等 DLL，请从编译机 CUDA 安装目录的 bin 拷贝对应 64 位 DLL，或在服务器安装 CUDA Runtime / VC++ 2015-2022 x64 再试。"
