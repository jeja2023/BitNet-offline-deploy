#!/usr/bin/env python3
"""BitNet 模型目录：预处理 Safetensors、转 GGUF、再量化为 I2_S 的一站式辅助脚本。"""

import sys
import os
import shutil
import subprocess
from pathlib import Path

def run_command(command_list, cwd=None, check=True):
    print(f"执行命令：{' '.join(map(str, command_list))}")
    try:
        process = subprocess.run(command_list, cwd=cwd, check=check, capture_output=False, text=True)
        return process
    except subprocess.CalledProcessError as e:
        print(f"命令执行失败：{' '.join(map(str, e.cmd))}")
        print(f"返回码：{e.returncode}")
        raise

def main():
    if len(sys.argv) < 2:
        script_name = Path(sys.argv[0]).name
        print(f"用法：python {script_name} <模型目录>")
        sys.exit(1)

    model_dir_arg = sys.argv[1]
    model_dir = Path(model_dir_arg).resolve()

    if not model_dir.is_dir():
        print(f"错误：模型目录 '{model_dir}' 不存在或不是目录。")
        sys.exit(1)

    utils_dir = Path(__file__).parent.resolve()
    project_root_dir = utils_dir.parent

    preprocess_script = utils_dir / "preprocess-huggingface-bitnet.py"
    convert_script = utils_dir / "convert-ms-to-gguf-bitnet.py"
    
    llama_quantize_binary = project_root_dir / "build" / "bin" / "llama-quantize"

    input_file = model_dir / "model.safetensors"
    input_backup_file = model_dir / "model.safetensors.backup"
    preprocessed_output_file = model_dir / "model.safetensors"

    gguf_f32_output = model_dir / "ggml-model-f32-bitnet.gguf"
    gguf_i2s_output = model_dir / "ggml-model-i2s-bitnet.gguf"

    if not preprocess_script.is_file():
        print(f"错误：未找到预处理脚本 '{preprocess_script}'")
        sys.exit(1)
    if not convert_script.is_file():
        print(f"错误：未找到转换脚本 '{convert_script}'")
        sys.exit(1)
    if not llama_quantize_binary.is_file():
        print(f"错误：未找到 llama-quantize 可执行文件 '{llama_quantize_binary}'")
        sys.exit(1)

    if not input_file.is_file():
        print(f"错误：未找到输入 Safetensors 文件 '{input_file}'")
        sys.exit(1)

    try:
        print(f"正在将 '{input_file}' 备份为 '{input_backup_file}'")
        if input_backup_file.exists():
             print(f"警告：删除已存在的备份文件 '{input_backup_file}'")
             input_backup_file.unlink()
        shutil.move(input_file, input_backup_file)

        print("正在预处理 Hugging Face 检查点...")
        cmd_preprocess = [
            sys.executable,
            str(preprocess_script),
            "--input", str(input_backup_file),
            "--output", str(preprocessed_output_file)
        ]
        run_command(cmd_preprocess)

        print("正在转换为 GGUF（f32）...")
        cmd_convert = [
            sys.executable,
            str(convert_script),
            str(model_dir),
            "--vocab-type", "bpe",
            "--outtype", "f32",
            "--concurrency", "1",
            "--outfile", str(gguf_f32_output)
        ]
        run_command(cmd_convert)

        print("正在将模型量化为 I2_S...")
        cmd_quantize = [
            str(llama_quantize_binary),
            str(gguf_f32_output),
            str(gguf_i2s_output),
            "I2_S",
            "1"
        ]
        run_command(cmd_quantize)

        print("转换成功。")

    except Exception as e:
        print(f"发生错误：{e}")
    finally:
        print("正在清理中间文件...")
        if preprocessed_output_file.exists() and preprocessed_output_file != input_backup_file:
            print(f"删除预处理生成文件：{preprocessed_output_file}")
            try:
                preprocessed_output_file.unlink()
            except OSError as e:
                print(f"警告：无法删除 {preprocessed_output_file}：{e}")
        
        # if gguf_f32_output.exists():
        #     print(f"删除 f32 GGUF：{gguf_f32_output}")
        #     try:
        #         gguf_f32_output.unlink()
        #     except OSError as e:
        #         print(f"警告：无法删除 {gguf_f32_output}：{e}")
        
        if input_backup_file.exists():
            if not input_file.exists():
                print(f"从 '{input_backup_file}' 还原原始文件 '{input_file}'")
                try:
                    shutil.move(input_backup_file, input_file)
                except Exception as e:
                    print(f"警告：无法从备份还原 {input_file}：{e}")
            else:
                print(f"删除备份 '{input_backup_file}'（原始文件 '{input_file}' 已存在）。")
                try:
                    input_backup_file.unlink()
                except OSError as e:
                    print(f"警告：无法删除备份 {input_backup_file}：{e}")

if __name__ == "__main__":
    main()