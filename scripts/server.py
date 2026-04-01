# -*- coding: utf-8 -*-
import os
import sys
import argparse
from subprocess import call

def findfile(root):
    """
    寻找已编译的推理服务可执行文件 (llama-server.exe)。
    程序会尝试多个常见的构建输出路径。
    """
    # 按照常规构建路径查找
    p1 = os.path.join(root, "build", "bin", "llama-server.exe")
    p2 = os.path.join(root, "build", "bin", "Release", "llama-server.exe")
    p3 = os.path.join(root, "build", "Release", "llama-server.exe")
    if os.path.exists(p1): return p1
    if os.path.exists(p2): return p2
    if os.path.exists(p3): return p3
    return None

def main():
    # 自动计算项目根路径（根据脚本位置）
    sdir = os.path.dirname(os.path.abspath(__file__))
    projectroot = os.path.dirname(sdir)
    bitnetroot = os.path.join(projectroot, "BitNet")
    
    # 定义默认模型路径（固化为相对于项目根目录的相对位置）
    default_model_rel = os.path.join("models", "BitNet-b1.58-2B-4T", "ggml-model-i2_s.gguf")
    default_model_abs = os.path.join(projectroot, default_model_rel)

    # 用 argparse 获取命令行参数
    parser = argparse.ArgumentParser(description="BitNet 推理服务启动器")
    parser.add_argument("--model", default=default_model_abs, help="模型权重文件 (.gguf) 的路径 (默认: %s)" % default_model_rel)
    parser.add_argument("--host", default="0.0.0.0", help="HTTP 服务监听地址")
    parser.add_argument("--port", type=int, default=8080, help="服务端口")
    parser.add_argument("--threads", type=int, default=16, help="用于推理计算的线程数")
    args = parser.parse_args()

    # 规范化模型路径
    mpath = os.path.abspath(args.model)
    if os.path.exists(mpath) is False:
        print("错误：未找到默认或指定的模型文件，请确认位置：\n%s" % mpath)
        sys.exit(1)

    # 查找核心推理引擎 (llama-server.exe)
    exe = findfile(bitnetroot)
    if exe is None:
        print("错误：未在 BitNet 子目录发现编译产物，请先运行 deploy.py 成功完成构建。")
        sys.exit(1)

    print("\n--- BitNet 服务启动中 (离线环境模式) ---")
    print("模型位置：%s" % mpath)
    print("监听端口：%s:%s" % (args.host, args.port))
    
    # 组织 llama-server 的启动命令参数
    cmdlist = [exe, "-m", mpath, "--host", args.host, "--port", str(args.port), "-t", str(args.threads)]
    
    try:
        # 启动进程并交由控制台接管
        call(cmdlist)
    except KeyboardInterrupt:
        print("\n服务已由用户手动停止。")
    except Exception as error:
        print("\n[运行异常]：%s" % str(error))

if __name__ == "__main__":
    main()
