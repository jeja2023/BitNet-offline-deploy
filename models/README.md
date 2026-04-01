# 模型目录说明 (BitNet 离线部署)

本目录用于存放推理用的 **GGUF** 权重文件。由于模型文件体积较大，默认不纳入 Git 版本控制。

## 📁 目录与命名规范
为了确保 `scripts/server.py` 能够自动找到模型，请严格按照以下结构放置文件：

### 1. 子目录名称
在 `models/` 下创建子目录，名称必须完全匹配：
- **`BitNet-b1.58-2B-4T`**

> [!IMPORTANT]  
> 请勿使用 Hugging Face 仓库名中的 `...-gguf` 作为本地文件夹名，这会导致脚本扫描失败。

### 2. 模型文件名
将模型文件重命名并放入上述子目录中：
- **`ggml-model-i2_s.gguf`**

---

## 🚀 默认路径 (Default Path)
`scripts/server.py` 已配置默认寻址路径：
`models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf`

如果文件已按上述规范放置，您无需再指定 `--model` 参数，直接运行即可启动服务：
```powershell
python scripts/server.py
```

---

## 📥 如何获取权重
**跳板机（联网环境）操作：**
1. 访问 Hugging Face 上的 [Llama-3-8B-Instruct-v0.1-GGUF](https://huggingface.co/microsoft/BitNet-b1.58-2B-4T)（示例路径）。
2. 下载 `i2_s` 量化版本的 `.gguf` 文件。
3. 将其拷贝至本项目的 `models/BitNet-b1.58-2B-4T/` 目录下。

---
> [!TIP]  
> 放置完成后，建议运行一次 `python scripts/deploy.py`，它会自动验证并链接模型内核。
