"""使用 llama-bench 对模型做端到端性能测试。"""
import os
import sys
import logging
import argparse
import platform
import subprocess

def run_command(command, shell=False):
    """执行系统命令并确保成功。"""
    try:
        subprocess.run(command, shell=shell, check=True)
    except subprocess.CalledProcessError as e:
        logging.error(f"执行命令出错：{e}")
        sys.exit(1)

def run_benchmark():
    build_dir =  os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build")
    if platform.system() == "Windows":
        bench_path = os.path.join(build_dir, "bin", "Release", "llama-bench.exe")
        if not os.path.exists(bench_path):
            bench_path = os.path.join(build_dir, "bin", "llama-bench")
    else:
        bench_path = os.path.join(build_dir, "bin", "llama-bench")
    if not os.path.exists(bench_path):
        logging.error("未找到基准测试可执行文件，请先完成编译。")
        sys.exit(1)
    command = [
        f'{bench_path}',
        '-m', args.model,
        '-n', str(args.n_token),
        '-ngl', '0',
        '-b', '1',
        '-t', str(args.threads),
        '-p', str(args.n_prompt),
        '-r', '5'
    ]
    run_command(command)

def parse_args():
    parser = argparse.ArgumentParser(description='运行端到端性能基准（llama-bench）')
    parser.add_argument("-m", "--model", type=str, help="模型文件路径", required=True)
    parser.add_argument("-n", "--n-token", type=int, help="生成的 token 数量", required=False, default=128)
    parser.add_argument("-p", "--n-prompt", type=int, help="提示部分 token 数", required=False, default=512)
    parser.add_argument("-t", "--threads", type=int, help="线程数", required=False, default=2)
    return parser.parse_args()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    run_benchmark()
