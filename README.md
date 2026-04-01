# BitNet-offline-deploy

离线部署 BitNet（含 `llama.cpp` 构建脚本）。详见仓库内说明文档。

## 快速说明

- **脚本**：`scripts/deploy.py` — 创建 venv、安装依赖、调用 `BitNet/setup_env.py` 编译。
- **离线 wheels**：将 `.whl` 放入 `BitNet/wheels/`（大文件未纳入 Git，请本地或内网拷贝）。
- **CUDA 构建**：需在安装 **Visual Studio、CUDA Toolkit、NVIDIA 驱动** 的机器上执行；仅 `nvcc` 无 NVIDIA 显卡时脚本会走 CPU 构建。

## 克隆后

```powershell
git clone https://github.com/jeja2023/BitNet-offline-deploy.git
cd BitNet-offline-deploy
# 拷贝 wheels 与模型到对应目录后
python scripts/deploy.py
```
