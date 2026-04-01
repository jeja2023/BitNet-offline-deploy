# bitnet.cpp（本仓库说明）

**bitnet.cpp** 是面向 1-bit LLM（如 BitNet b1.58）的官方 CPU/GPU 推理框架，提供优化内核，在 CPU 与 GPU 上支持快速、无损的 1.58-bit 推理。基于 [llama.cpp](https://github.com/ggerganov/llama.cpp)，内核采用查找表等方法实现。

- 在线演示：[Azure Demo](https://demo-bitnet-h0h8hcfqeqhrf5gf.canadacentral-01.azurewebsites.net/)  
- 上游仓库：<https://github.com/microsoft/BitNet>  
- 技术报告：[arXiv:2410.16144](https://arxiv.org/abs/2410.16144)  

![性能对比](./assets/performance.png)

---

## 文档与语言策略（本目录）

| 类型 | 语言 |
|------|------|
| **本文件**（`BitNet/README.md`） | **简体中文**——面向本仓库目录结构与用法 |
| **[`README.upstream-en.md`](README.upstream-en.md)** | 与官方 README 对齐的**英文**副本（文首有中文说明），便于合并时 diff |
| **`src/README.md`、`gpu/README.md`** | 正文多为上游**英文**技术细节；文首已加**中文导读**（见各文件顶部） |
| **`3rdparty/llama.cpp`** | 上游英文，**不修改**；见 [`3rdparty/README.md`](3rdparty/README.md) |
| **本目录自有源码**（不含 `3rdparty`） | **注释与用户提示为中文**；标识符可为英文（与根目录 `README.md` 一致） |

---

## 在本离线部署仓库中的位置

本目录位于仓库根目录下的 `BitNet/`。**Windows 离线安装、Visual Studio / Clang / Ninja、模型目录名、pip 离线包、产物路径**等，**务必先读**：

- [`../PREREQUISITES.md`](../PREREQUISITES.md)  
- [`../README.md`](../README.md)  
- 脚本：[`../scripts/`](../scripts/)  

---

## 环境要求（摘要）

- Python ≥ 3.9，`pip install -r requirements.txt`（路径见根目录说明）  
- CMake ≥ 3.22，Clang ≥ 18  
- **Windows**：建议使用 **Visual Studio 2022** 并勾选「使用 C++ 的桌面开发」、CMake、**适用于 Windows 的 C++ Clang 编译器**、LLVM 工具集等；命令行请在 **VS 开发者 PowerShell / 开发者命令提示符** 中执行（详见 `PREREQUISITES.md`）。  
- 无法使用 ClangCL 时可按 `PREREQUISITES.md` 使用 **Ninja + LLVM**（`BITNET_USE_NINJA=1`）。

---

## 获取模型与构建

1. 将 **GGUF** 放入 **`../models/BitNet-b1.58-2B-4T/`**（目录名须与官方约定一致，不要用 `...-gguf` 作本地文件夹名；细节见 `PREREQUISITES.md`）。  
   - Hugging Face 仓库 id 仍为 `microsoft/BitNet-b1.58-2B-4T-gguf`，文件名为 `ggml-model-i2_s.gguf`。  

2. 在本目录执行（示例）：

```bash
pip install -r requirements.txt
python setup_env.py -md ../models/BitNet-b1.58-2B-4T -q i2_s
```

成功编译后，Ninja 构建产物一般在 `build/bin/` 下的 `llama-cli.exe`、`llama-server.exe` 等（以 `PREREQUISITES.md` 为准）。

`setup_env.py` 支持从 Hugging Face 拉取模型、选择量化类型等；完整参数见上游文档或运行 `python setup_env.py -h`。

---

## 运行推理（示例）

```bash
python run_inference.py -m ../models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf -p "You are a helpful assistant" -cnv
```

基准测试脚本示例：

```bash
python utils/e2e_benchmark.py -m /path/to/model.gguf -n 200 -p 256 -t 4
```

从 `.safetensors` 转换等进阶流程，见 [`README.upstream-en.md`](README.upstream-en.md) 中 **Convert** 等章节。

---

## 目录结构（简要）

| 路径 | 说明 |
|------|------|
| `setup_env.py` | 准备模型、生成内核代码、CMake 编译 |
| `run_inference.py` | 调用 `llama-cli` 做本地推理 |
| `utils/` | 转换、量化、codegen 等工具脚本 |
| `src/` | BitNet 相关 C++ 源码 |
| `include/` | 头文件与内核配置（如 `gemm-config.h`） |
| `3rdparty/llama.cpp/` | llama.cpp 后端（上游英文文档） |
| `gpu/` | GPU 内核与脚本（说明见 `gpu/README.md`，英文） |

---

## 官方与支持的模型（节选）

更多模型与内核类型（I2_S / TL1 / TL2）对照表、论文链接与更新记录，见 **[`README.upstream-en.md`](README.upstream-en.md)** 中的表格与 **What's New** 一节。

---

## CPU 优化与 GPU 推理

- **CPU 侧优化说明**（并行内核、分块、词嵌入量化等）：[`src/README.md`](src/README.md)（英文）。  
- **GPU 内核与端到端流程**：[`gpu/README.md`](gpu/README.md)（英文）。  

---

## 常见问题（FAQ）

构建 `llama.cpp`、conda 下 Clang、Windows 开发者环境等问题，见 **[`README.upstream-en.md`](README.upstream-en.md)** 末尾 **FAQ** 章节；与本仓库脚本、路径相关的问题以 **`../PREREQUISITES.md`** 为准。
