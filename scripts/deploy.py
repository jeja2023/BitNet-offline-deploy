# -*- coding: utf-8 -*-
import os
import sys
import subprocess
from datetime import datetime


def configure_console_utf8():
    """
    Windows 下将控制台与 stdout/stderr 尽量切到 UTF-8，避免中文与 logging 乱码。
    非 Windows 或失败时静默跳过。
    """
    if os.name != "nt":
        return
    try:
        import ctypes
        # 65001 = UTF-8 代码页（Win10+ 控制台普遍可用）
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        ctypes.windll.kernel32.SetConsoleCP(65001)
    except Exception:
        pass
    os.environ.setdefault("PYTHONUTF8", "1")
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# [基础配置]
# 指定模型所在目录
modeldir = r"models\BitNet-b1.58-2B-4T"
# 构建工具（LLVM和CMake）的默认安装路径
llvmbin = r"C:\Program Files\LLVM\bin"
cmakebin = r"C:\Program Files\CMake\bin"
# 是否启用 Ninja 构建（1 为启用，0 为禁用）
useninja = "1"

# [路径初始化]
scriptsdir = os.path.dirname(os.path.abspath(__file__))
rootroot = os.path.dirname(scriptsdir)
bitnetroot = os.path.join(rootroot, "BitNet")
wheelsdir = os.path.join(bitnetroot, "wheels")
venvdir = os.path.join(rootroot, ".venv")

def run_pip_install(pipexe, wheelsdir, reqfile):
    """
    运行 pip 安装并过滤掉“Requirement already satisfied”日志。
    """
    proc = subprocess.Popen(
        [pipexe, "install", "--no-index", "--find-links", wheelsdir, "-r", reqfile],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='ignore'
    )
    
    if proc.stdout:
        for line in proc.stdout:
            if "already satisfied" in line.lower():
                continue
            line = line.strip()
            if line:
                print(line)
            
    proc.wait()
    return proc.returncode

def run_and_tee(command, *, cwd=None, env=None, log_path=None):
    """
    运行命令并将 stdout/stderr 同时输出到控制台与日志文件（若提供 log_path）。
    返回进程退出码。
    """
    log_f = None
    try:
        if log_path:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            log_f = open(log_path, "w", encoding="utf-8", errors="ignore")

        proc = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="ignore",
            shell=isinstance(command, str),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            # 控制台输出：Windows/GBK 环境下避免 UnicodeEncodeError
            out = line.rstrip("\r\n")
            try:
                print(out)
            except UnicodeEncodeError:
                enc = (getattr(sys.stdout, "encoding", None) or "utf-8")
                sys.stdout.buffer.write((out + "\n").encode(enc, errors="replace"))
            if log_f:
                log_f.write(line)
                log_f.flush()
        proc.wait()
        return proc.returncode
    finally:
        if log_f:
            log_f.flush()
            log_f.close()

def _has_nvidia_gpu():
    """CUDA 仅适用于 NVIDIA GPU；仅有 nvcc 而无 NVIDIA 显卡时不应走 GGML_CUDA。"""
    try:
        r = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            timeout=15,
            check=False,
        )
        if r.returncode != 0:
            return False
        out = (r.stdout or b"").decode("utf-8", errors="ignore")
        return "GPU" in out or "NVIDIA" in out.upper()
    except (OSError, subprocess.TimeoutExpired):
        return False


def main():
    configure_console_utf8()
    print("BitNet 离线部署程序启动...")

    # 1. 自动检测 CUDA 环境（须同时满足：nvcc 可用 + 本机存在 NVIDIA GPU）
    # AMD/Intel 仅安装 CUDA Toolkit 时会有 nvcc，但无法用于本机 CUDA 推理/编译目标
    has_cuda = False
    force_cuda = os.environ.get("BITNET_FORCE_CUDA", "").strip().lower() in ("1", "true", "yes", "on")
    try:
        subprocess.run(["nvcc", "--version"], capture_output=True, check=True)
        has_cuda = True
    except Exception:
        has_cuda = False

    if has_cuda and not force_cuda and not _has_nvidia_gpu():
        print(
            "[CUDA 检测] 已发现 nvcc，但未检测到 NVIDIA GPU（例如本机为 AMD/Intel 显卡）。"
            "CUDA 仅支持 NVIDIA，将跳过 GPU 构建，改为 CPU (AVX2)。"
            "若需在无显卡机器上交叉编译 CUDA，请设置环境变量 BITNET_FORCE_CUDA=1。"
        )
        has_cuda = False
    elif has_cuda:
        print("[CUDA 检测] 发现 NVIDIA GPU 与 nvcc，将自动开启 GPU (CUDA) 加速构建。")
    else:
        print("[CUDA 检测] 未发现完整的 NVIDIA CUDA 编译条件，将仅使用 CPU (AVX2) 进行构建。")

    # 2. 编译器 PATH 配置
    os.environ["PATH"] = llvmbin + ";" + cmakebin + ";" + os.environ.get("PATH", "")

    if has_cuda:
        # CUDA 环境下，Windows 必须使用 Ninja + Native MSVC (cl.exe)，因为 nvcc 11.x 与最新 Clang 可能有冲突
        os.environ["BITNET_USE_NINJA"] = "1"
        os.environ["GGML_CUDA"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
        # 针对 CUDA 11.1 + VS 2022 的版本冲突，强制开启忽略检查
        os.environ["CUDAFLAGS"] = "-allow-unsupported-compiler"
        # 发生过“编译残缺”的情况下，建议默认做一次干净构建，避免 cache 污染
        os.environ.setdefault("BITNET_CLEAN_BUILD", "1")
        # CUDA 下单个 .cu 极耗 MSVC 堆内存；8G 机器上并行 2 易触发 C1060，默认串行编译
        os.environ.setdefault("BITNET_MAX_PARALLEL", "1")
    else:
        # 纯 CPU 模式下，使用 Ninja + Clang 追求极致速度
        os.environ["BITNET_USE_NINJA"] = useninja
        os.environ["LLVM_BIN"] = llvmbin
        os.environ.setdefault("BITNET_CLEAN_BUILD", "0")
        os.environ.setdefault("BITNET_MAX_PARALLEL", "2")

    # 第一步：创建虚拟环境 (venv)
    python_cmd = sys.executable if os.name == 'nt' else "python3"
    if not os.path.exists(venvdir):
        print("正在创建 Python 虚拟环境...")
        subprocess.call([python_cmd, "-m", "venv", venvdir])
    
    binfolder = "Scripts" if os.name == "nt" else "bin"
    pythonexe = os.path.join(venvdir, binfolder, "python.exe")
    pipexe = os.path.join(venvdir, binfolder, "pip.exe")

    # 第二步：安装离线依赖 (Pip Wheels)
    if os.path.exists(wheelsdir):
        reqfile = os.path.join(bitnetroot, "requirements.txt")
        print("正在检查离线依赖 (仅显示新安装日志)...")
        run_pip_install(pipexe, wheelsdir, reqfile)

    # 第三步：运行核心编译脚本 (setup_env.py)
    setuppy = os.path.join(bitnetroot, "setup_env.py")
    if os.path.exists(setuppy):
        print("正在执行核心内核编译 (GPU 加速模式已根据检测结果自动切换)...")
        # 统一把“编译阶段”的完整日志落盘，便于内网部署前排查
        build_logs_dir = os.path.join(bitnetroot, "logs")
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        full_build_log = os.path.join(build_logs_dir, f"deploy-build-{ts}.log")

        # 针对 Windows CUDA 的极致增强：使用 vcvarsall.bat 全面注入 VS 编译环境
        vcvarsall = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat"
        if os.path.exists(vcvarsall):
            # 极致兼容性调整：由于 CUDA 11.1 不支持 VS 2022 最新 STL，
            # 强制指定使用已安装的 VS 2019 (14.29) 工具链进行编译
            cmd_str = f'"{vcvarsall}" x64 -vcvars_ver=14.29 && "{pythonexe}" setup_env.py --model-dir "{os.path.join("..", modeldir)}"'
            rc = run_and_tee(cmd_str, cwd=bitnetroot, env=os.environ, log_path=full_build_log)
        else:
            # 备选方案
            rc = run_and_tee([pythonexe, "setup_env.py", "--model-dir", os.path.join("..", modeldir)], cwd=bitnetroot, env=os.environ, log_path=full_build_log)

        if rc != 0:
            print(f"\n[失败] 编译未完成，详见完整日志：{full_build_log}")
            sys.exit(rc)
    else:
        print("错误：未在 BitNet 目录下找到 setup_env.py 脚本。")
        sys.exit(1)

    print("\n[成功] 离线环境部署与 CUDA 编译尝试完成。")

if __name__ == "__main__":
    main()
