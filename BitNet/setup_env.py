"""下载或准备模型、生成内核代码并用 CMake 编译 BitNet（含 llama-server）。"""
import subprocess
import signal
import sys
import os
import platform
import argparse
import logging
import shutil
from pathlib import Path

logger = logging.getLogger("setup_env")

SUPPORTED_HF_MODELS = {
    "1bitLLM/bitnet_b1_58-large": {
        "model_name": "bitnet_b1_58-large",
    },
    "1bitLLM/bitnet_b1_58-3B": {
        "model_name": "bitnet_b1_58-3B",
    },
    "HF1BitLLM/Llama3-8B-1.58-100B-tokens": {
        "model_name": "Llama3-8B-1.58-100B-tokens",
    },
    "tiiuae/Falcon3-7B-Instruct-1.58bit": {
        "model_name": "Falcon3-7B-Instruct-1.58bit",
    },
    "tiiuae/Falcon3-7B-1.58bit": {
        "model_name": "Falcon3-7B-1.58bit",
    },
    "tiiuae/Falcon3-10B-Instruct-1.58bit": {
        "model_name": "Falcon3-10B-Instruct-1.58bit",
    },
    "tiiuae/Falcon3-10B-1.58bit": {
        "model_name": "Falcon3-10B-1.58bit",
    },
    "tiiuae/Falcon3-3B-Instruct-1.58bit": {
        "model_name": "Falcon3-3B-Instruct-1.58bit",
    },
    "tiiuae/Falcon3-3B-1.58bit": {
        "model_name": "Falcon3-3B-1.58bit",
    },
    "tiiuae/Falcon3-1B-Instruct-1.58bit": {
        "model_name": "Falcon3-1B-Instruct-1.58bit",
    },
    "microsoft/BitNet-b1.58-2B-4T": {
        "model_name": "BitNet-b1.58-2B-4T",
    },
    "tiiuae/Falcon-E-3B-Instruct": {
        "model_name": "Falcon-E-3B-Instruct",
    },
    "tiiuae/Falcon-E-1B-Instruct": {
        "model_name": "Falcon-E-1B-Instruct",
    },
    "tiiuae/Falcon-E-3B-Base": {
        "model_name": "Falcon-E-3B-Base",
    },
    "tiiuae/Falcon-E-1B-Base": {
        "model_name": "Falcon-E-1B-Base",
    },
}

SUPPORTED_QUANT_TYPES = {
    "arm64": ["i2_s", "tl1"],
    "x86_64": ["i2_s", "tl2"]
}

COMPILER_EXTRA_ARGS = {
    "arm64": ["-DBITNET_ARM_TL1=ON"],
    "x86_64": ["-DBITNET_X86_TL2=ON", "-DGGML_AVX2=ON"]
}

OS_EXTRA_ARGS = {
    # 纯 CPU 下使用 ClangCL，显卡加速下 CMake 会主动选择宿主 MSVC
    "Windows": ["-T", "ClangCL"] if os.environ.get("GGML_CUDA", "") != "1" else [],
}

def _vs_clangcl_toolset_available() -> bool:
    """检测是否已安装带 ClangCL 工具集的 Visual Studio（用于 -T ClangCL）。"""
    if platform.system() != "Windows":
        return False
    vswhere = os.path.join(
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        "Microsoft Visual Studio",
        "Installer",
        "vswhere.exe",
    )
    if not os.path.isfile(vswhere):
        return False
    try:
        completed = subprocess.run(
            [
                vswhere,
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Llvm.Clang",
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
            timeout=45,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if completed.returncode != 0:
        return False
    inst = (completed.stdout or "").strip()
    return bool(inst and os.path.isdir(inst))


def _windows_use_ninja() -> bool:
    """
    Windows 上构建方式：
    - BITNET_USE_NINJA=1/true/yes：强制 Ninja + LLVM
    - BITNET_USE_NINJA=0/false/no：强制 VS 生成器 + ClangCL（与旧行为一致）
    - 未设置：若检测到 ClangCL 工具集则用 VS+ClangCL，否则自动用 Ninja
    """
    env = os.environ.get("BITNET_USE_NINJA", "").strip().lower()
    if env in ("1", "true", "yes"):
        return True
    if env in ("0", "false", "no"):
        return False
    return not _vs_clangcl_toolset_available()

ARCH_ALIAS = {
    "AMD64": "x86_64",
    "x86": "x86_64",
    "x86_64": "x86_64",
    "aarch64": "arm64",
    "arm64": "arm64",
    "ARM64": "arm64",
}

def system_info():
    return platform.system(), ARCH_ALIAS[platform.machine()]

def get_model_name():
    if args.hf_repo:
        return SUPPORTED_HF_MODELS[args.hf_repo]["model_name"]
    return os.path.basename(os.path.normpath(args.model_dir))


def _resolve_cuda_architectures():
    """
    控制 ggml 默认的 CMAKE_CUDA_ARCHITECTURES。
    默认会为 52;61;70;75 四个架构各生成一遍设备代码，低配机极慢、像“卡死”。
    - BITNET_CUDA_ARCH_ALL=1：不覆盖，沿用 CMake 默认多架构（可移植，最慢）
    - BITNET_CUDA_ARCH=75 或 75;86：显式指定（分号分隔）
    - 否则尝试 nvidia-smi 读取本机 compute capability，只编单一架构
    """
    if os.environ.get("BITNET_CUDA_ARCH_ALL", "").strip().lower() in ("1", "true", "yes", "on"):
        return None
    manual = os.environ.get("BITNET_CUDA_ARCH", "").strip()
    if manual:
        return manual
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if completed.returncode != 0 or not (completed.stdout or "").strip():
            return None
        line = (completed.stdout or "").strip().splitlines()[0].strip()
        # "8.6" -> "86", "7.5" -> "75"
        if "." in line:
            major, minor = line.split(".", 1)
            if major.isdigit() and minor.strip().isdigit():
                return f"{major}{minor.strip()}"
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        pass
    return None


def run_command(command, shell=False, log_step=None):
    """执行系统命令并确保成功。"""
    if log_step:
        log_file = os.path.join(args.log_dir, log_step + ".log")
        # 长时间任务（如 compile）需流式写入并 flush，否则日志长时间不更新、误以为卡死
        if log_step in ("compile", "generate_build_files"):
            try:
                with open(log_file, "w", encoding="utf-8", errors="replace", newline="") as f:
                    proc = subprocess.Popen(
                        command,
                        shell=shell,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        f.write(line)
                        f.flush()
                        # 同步输出到 stdout，便于 deploy.py / 控制台看到 CMake/Ninja 详情
                        sys.stdout.write(line)
                        sys.stdout.flush()
                    proc.wait()
                    if proc.returncode != 0:
                        raise subprocess.CalledProcessError(proc.returncode, command)
            except subprocess.CalledProcessError as e:
                logging.error(f"执行命令出错：{e}，详见 {log_file}")
                sys.exit(1)
        else:
            with open(log_file, "w", encoding="utf-8", errors="replace", newline="") as f:
                try:
                    subprocess.run(command, shell=shell, check=True, stdout=f, stderr=f)
                except subprocess.CalledProcessError as e:
                    logging.error(f"执行命令出错：{e}，详见 {log_file}")
                    sys.exit(1)
    else:
        try:
            subprocess.run(command, shell=shell, check=True)
        except subprocess.CalledProcessError as e:
            logging.error(f"执行命令出错：{e}")
            sys.exit(1)

def prepare_model():
    _, arch = system_info()
    hf_url = args.hf_repo
    model_dir = args.model_dir
    quant_type = args.quant_type
    quant_embd = args.quant_embd
    if hf_url is not None:
        # 从 Hugging Face 下载模型
        model_dir = os.path.join(model_dir, SUPPORTED_HF_MODELS[hf_url]["model_name"])
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        logging.info(f"正在从 Hugging Face 下载模型 {hf_url} 到 {model_dir}...")
        run_command(["huggingface-cli", "download", hf_url, "--local-dir", model_dir], log_step="download_model")
    elif not os.path.exists(model_dir):
        logging.error(f"模型目录不存在：{model_dir}")
        sys.exit(1)
    else:
        logging.info(f"从目录加载模型：{model_dir}")
    gguf_path = os.path.join(model_dir, "ggml-model-" + quant_type + ".gguf")
    if not os.path.exists(gguf_path) or os.path.getsize(gguf_path) == 0:
        logging.info(f"正在将 HF 模型转换为 GGUF...")
        if quant_type.startswith("tl"):
            run_command([sys.executable, "utils/convert-hf-to-gguf-bitnet.py", model_dir, "--outtype", quant_type, "--quant-embd"], log_step="convert_to_tl")
        else: # i2s
            # 先转为 f32 GGUF
            run_command([sys.executable, "utils/convert-hf-to-gguf-bitnet.py", model_dir, "--outtype", "f32"], log_step="convert_to_f32_gguf")
            f32_model = os.path.join(model_dir, "ggml-model-f32.gguf")
            i2s_model = os.path.join(model_dir, "ggml-model-i2_s.gguf")
            # 再量化为 i2_s
            if platform.system() != "Windows":
                if quant_embd:
                    run_command(["./build/bin/llama-quantize", "--token-embedding-type", "f16", f32_model, i2s_model, "I2_S", "1", "1"], log_step="quantize_to_i2s")
                else:
                    run_command(["./build/bin/llama-quantize", f32_model, i2s_model, "I2_S", "1"], log_step="quantize_to_i2s")
            else:
                if quant_embd:
                    run_command(["./build/bin/Release/llama-quantize", "--token-embedding-type", "f16", f32_model, i2s_model, "I2_S", "1", "1"], log_step="quantize_to_i2s")
                else:
                    run_command(["./build/bin/Release/llama-quantize", f32_model, i2s_model, "I2_S", "1"], log_step="quantize_to_i2s")

        logging.info(f"GGUF 已保存：{gguf_path}")
    else:
        logging.info(f"GGUF 已存在：{gguf_path}")

def setup_gguf():
    """
    离线环境下安装或确认 gguf-py 已就绪。
    """
    import importlib.util
    if importlib.util.find_spec("gguf"):
        logging.info("检测到 gguf 包已安装，跳过源码构建。")
        return

    # 离线环境下的 wheels 目录
    wheels_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wheels")
    install_cmd = [sys.executable, "-m", "pip", "install", "3rdparty/llama.cpp/gguf-py"]
    
    if os.path.exists(wheels_dir):
        install_cmd.extend(["--no-index", "--find-links", wheels_dir])
    
    run_command(install_cmd, log_step="install_gguf")

def gen_code():
    _, arch = system_info()
    
    llama3_f3_models = set([model['model_name'] for model in SUPPORTED_HF_MODELS.values() if model['model_name'].startswith("Falcon") or model['model_name'].startswith("Llama")])

    if arch == "arm64":
        if args.use_pretuned:
            pretuned_kernels = os.path.join("preset_kernels", get_model_name())
            if not os.path.exists(pretuned_kernels):
                logging.error(f"未找到该模型的预调内核：{args.hf_repo}")
                sys.exit(1)
            if args.quant_type == "tl1":
                shutil.copyfile(os.path.join(pretuned_kernels, "bitnet-lut-kernels-tl1.h"), "include/bitnet-lut-kernels.h")
                shutil.copyfile(os.path.join(pretuned_kernels, "kernel_config_tl1.ini"), "include/kernel_config.ini")
            elif args.quant_type == "tl2":
                shutil.copyfile(os.path.join(pretuned_kernels, "bitnet-lut-kernels-tl2.h"), "include/bitnet-lut-kernels.h")
                shutil.copyfile(os.path.join(pretuned_kernels, "kernel_config_tl2.ini"), "include/kernel_config.ini")
        if get_model_name() == "bitnet_b1_58-large":
            run_command([sys.executable, "utils/codegen_tl1.py", "--model", "bitnet_b1_58-large", "--BM", "256,128,256", "--BK", "128,64,128", "--bm", "32,64,32"], log_step="codegen")
        elif get_model_name() in llama3_f3_models:
            run_command([sys.executable, "utils/codegen_tl1.py", "--model", "Llama3-8B-1.58-100B-tokens", "--BM", "256,128,256,128", "--BK", "128,64,128,64", "--bm", "32,64,32,64"], log_step="codegen")
        elif get_model_name() == "bitnet_b1_58-3B":
            run_command([sys.executable, "utils/codegen_tl1.py", "--model", "bitnet_b1_58-3B", "--BM", "160,320,320", "--BK", "64,128,64", "--bm", "32,64,32"], log_step="codegen")
        elif get_model_name() == "BitNet-b1.58-2B-4T":
            run_command([sys.executable, "utils/codegen_tl1.py", "--model", "bitnet_b1_58-3B", "--BM", "160,320,320", "--BK", "64,128,64", "--bm", "32,64,32"], log_step="codegen")
        else:
            raise NotImplementedError()
    else:
        if args.use_pretuned:
            # 将 preset_kernels/<model>/bitnet-lut-kernels_tl2.h 复制到 include/bitnet-lut-kernels.h
            pretuned_kernels = os.path.join("preset_kernels", get_model_name())
            if not os.path.exists(pretuned_kernels):
                logging.error(f"未找到该模型的预调内核：{args.hf_repo}")
                sys.exit(1)
            shutil.copyfile(os.path.join(pretuned_kernels, "bitnet-lut-kernels-tl2.h"), "include/bitnet-lut-kernels.h")
        if get_model_name() == "bitnet_b1_58-large":
            run_command([sys.executable, "utils/codegen_tl2.py", "--model", "bitnet_b1_58-large", "--BM", "256,128,256", "--BK", "96,192,96", "--bm", "32,32,32"], log_step="codegen")
        elif get_model_name() in llama3_f3_models:
            run_command([sys.executable, "utils/codegen_tl2.py", "--model", "Llama3-8B-1.58-100B-tokens", "--BM", "256,128,256,128", "--BK", "96,96,96,96", "--bm", "32,32,32,32"], log_step="codegen")
        elif get_model_name() == "bitnet_b1_58-3B":
            run_command([sys.executable, "utils/codegen_tl2.py", "--model", "bitnet_b1_58-3B", "--BM", "160,320,320", "--BK", "96,96,96", "--bm", "32,32,32"], log_step="codegen")
        elif get_model_name() == "BitNet-b1.58-2B-4T":
            run_command([sys.executable, "utils/codegen_tl2.py", "--model", "bitnet_b1_58-3B", "--BM", "160,320,320", "--BK", "96,96,96", "--bm", "32,32,32"], log_step="codegen")    
        else:
            raise NotImplementedError()


def run_compile():
    # 检查是否已安装 cmake
    cmake_exists = subprocess.run(["cmake", "--version"], capture_output=True)
    if cmake_exists.returncode != 0:
        logging.error("未找到 CMake，请先安装后再试。")
        sys.exit(1)
    _, arch = system_info()
    if arch not in COMPILER_EXTRA_ARGS.keys():
        logging.error(f"尚不支持架构：{arch}")
        exit(0)
    logging.info("正在使用 CMake 编译。")

    # 可选：清理残缺 build 目录，避免上次中断导致的产物不完整/缓存污染
    clean_build = os.environ.get("BITNET_CLEAN_BUILD", "").strip().lower() in ("1", "true", "yes", "on")
    if clean_build and os.path.isdir("build"):
        logging.info("检测到 BITNET_CLEAN_BUILD=1，正在清理 build/ 目录以执行干净编译...")
        shutil.rmtree("build", ignore_errors=True)
    if platform.system() == "Windows":
        use_ninja = _windows_use_ninja()
        env_flag = os.environ.get("BITNET_USE_NINJA", "").strip().lower()
        forced_ninja = env_flag in ("1", "true", "yes")
        forced_vs = env_flag in ("0", "false", "no")
        if use_ninja:
            if forced_ninja:
                logging.info("已设置 BITNET_USE_NINJA，使用 Ninja + Clang。")
            else:
                logging.info("未检测到 VS ClangCL 工具集，自动改用 Ninja + Clang。")
        else:
            if forced_vs:
                logging.info("已设置 BITNET_USE_NINJA=0，使用 Visual Studio 生成器与 ClangCL 工具集。")
            else:
                logging.info("已检测到 Visual Studio ClangCL 工具集，使用 -T ClangCL。")
    else:
        use_ninja = os.environ.get("BITNET_USE_NINJA", "").lower() in ("1", "true", "yes")
    if use_ninja and platform.system() == "Windows":
        llvm_bin = os.environ.get("LLVM_BIN", r"C:\Program Files\LLVM\bin")
        os.environ["PATH"] = llvm_bin + os.pathsep + os.environ.get("PATH", "")

    cmake_configure = [
        "cmake", "-B", "build",
        *COMPILER_EXTRA_ARGS.get(arch, []),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
    ]
    
    # 动态检测并开启 CUDA 支持
    if os.environ.get("GGML_CUDA", "").lower() in ("1", "true", "yes", "on"):
        logging.info("检测到 GGML_CUDA 已开启，正在为 CMake 注入 CUDA 构建参数...")
        cmake_configure.append("-DGGML_CUDA=ON")
        # 兼容性：允许旧版 CUDA + MSVC；/Zm 提高 cl 在编译大 .cu 时的堆上限，缓解 C1060（堆空间不足）
        zm = os.environ.get("BITNET_MSVC_ZM", "200").strip()
        if not zm.isdigit():
            zm = "200"
        cmake_configure.append(
            f"-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler -Xcompiler=/Zm{zm}"
        )
        cuda_arch = _resolve_cuda_architectures()
        if cuda_arch:
            logging.info(
                f"仅编译与本机 GPU 匹配的 CUDA 架构以缩短时间: {cuda_arch} "
                f"（需要默认多架构时请设置 BITNET_CUDA_ARCH_ALL=1，或手动 BITNET_CUDA_ARCH=75 等）"
            )
            cmake_configure.append(f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}")
        if "CUDAToolkit_ROOT" in os.environ:
            cmake_configure.append(f"-DCUDAToolkit_ROOT={os.environ['CUDAToolkit_ROOT']}")
            # 针对 Windows 的 CUDA 构建路径优化
            cmake_configure.append("-DCMAKE_CUDA_COMPILER=nvcc")
    if use_ninja:
        if platform.system() == "Windows":
             # Windows 下使用 LLVM/MSVC 策略
             if os.environ.get("GGML_CUDA", "").lower() in ("1", "true", "yes", "on"):
                 # CUDA 需要 cl.exe 作为 Host 编译器以维持稳定性，已手动修复相关的 C99 VLA 不兼容问题
                 # 核心：增加 /utf-8 解决 C4819 编码问题导致的语法误判；/Zm 与 nvcc 侧一致，减轻 C1060
                 zm = os.environ.get("BITNET_MSVC_ZM", "200").strip()
                 if not zm.isdigit():
                     zm = "200"
                 cmake_configure.extend(
                     [
                         "-G",
                         "Ninja",
                         "-DCMAKE_C_COMPILER=cl",
                         "-DCMAKE_CXX_COMPILER=cl",
                         f"-DCMAKE_C_FLAGS=/utf-8 /Zm{zm}",
                         f"-DCMAKE_CXX_FLAGS=/utf-8 /Zm{zm}",
                     ]
                 )
                 cmake_configure.append("-DCMAKE_CUDA_HOST_COMPILER=cl")
             else:
                 # 纯 CPU 模式维持 clang-cl 最佳性能
                 cmake_configure.extend(["-G", "Ninja", "-DCMAKE_C_COMPILER=clang-cl", "-DCMAKE_CXX_COMPILER=clang-cl"])
        else:
             cmake_configure.extend(["-G", "Ninja", "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++"])
    else:
        cmake_configure.extend(OS_EXTRA_ARGS.get(platform.system(), []))
    
    run_command(cmake_configure, log_step="generate_build_files")
    
    # 使用多核并行编译（支持通过环境变量限制最大并行度，避免低配机器被打满）
    max_parallel_env = os.environ.get("BITNET_MAX_PARALLEL", "").strip()
    if max_parallel_env.isdigit() and int(max_parallel_env) > 0:
        max_parallel = int(max_parallel_env)
    elif os.environ.get("GGML_CUDA", "").lower() in ("1", "true", "yes", "on"):
        # 未显式设置时：CUDA 构建默认串行，避免多路 nvcc+cl 同时耗尽内存触发 C1060
        max_parallel = 1
    else:
        # 纯 CPU：相对保守的并行度，避免低配机假死
        hw = os.cpu_count() or 4
        max_parallel = max(2, hw // 2)

    logging.info(f"使用并行编译任务数: {max_parallel}")
    build_command = ["cmake", "--build", "build", "--parallel", str(max_parallel)]
    if not use_ninja:
        build_command.extend(["--config", "Release"])
    
    run_command(build_command, log_step="compile")

def main():
    setup_gguf()
    gen_code()
    run_compile()
    prepare_model()
    
def parse_args():
    _, arch = system_info()
    parser = argparse.ArgumentParser(description='配置推理运行环境')
    parser.add_argument("--hf-repo", "-hr", type=str, help="用于推理的 Hugging Face 仓库", choices=SUPPORTED_HF_MODELS.keys())
    parser.add_argument("--model-dir", "-md", type=str, help="保存或加载模型的目录", default="models")
    parser.add_argument("--log-dir", "-ld", type=str, help="日志输出目录", default="logs")
    parser.add_argument("--quant-type", "-q", type=str, help="量化类型", choices=SUPPORTED_QUANT_TYPES[arch], default="i2_s")
    parser.add_argument("--quant-embd", action="store_true", help="将词嵌入量化为 f16")
    parser.add_argument("--use-pretuned", "-p", action="store_true", help="使用预调内核参数")
    return parser.parse_args()

def signal_handler(sig, frame):
    logging.info("已按 Ctrl+C，退出...")
    sys.exit(0)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    args = parse_args()
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    main()
