#!/usr/bin/env bash
# PN-RISK 一键安装脚本（Linux / WSL）
# 用法: bash setup.sh [--cpu]
#
# 默认自动检测 CUDA 版本并安装 GPU 版 PyTorch；加 --cpu 强制安装 CPU 版。
set -euo pipefail

# ─── 颜色 ───────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()  { echo -e "${CYAN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }

# ─── 参数解析 ────────────────────────────────────────────────────
FORCE_CPU=0
for arg in "$@"; do
    case "$arg" in
        --cpu) FORCE_CPU=1 ;;
        --help|-h)
            echo "用法: bash setup.sh [--cpu]"
            echo "  --cpu   强制安装 CPU 版 PyTorch（跳过 CUDA 检测）"
            exit 0
            ;;
        *) error "未知参数: $arg"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ─── 1. conda 检查 ──────────────────────────────────────────────
if ! command -v conda &>/dev/null; then
    # 尝试激活常见 conda 安装路径
    for p in "$HOME/miniconda3" "$HOME/anaconda3" "/opt/conda" "$HOME/miniforge3"; do
        if [ -f "$p/etc/profile.d/conda.sh" ]; then
            source "$p/etc/profile.d/conda.sh"
            break
        fi
    done
fi

if ! command -v conda &>/dev/null; then
    error "未找到 conda，请先安装 Miniconda / Anaconda / Miniforge"
    echo "  推荐: https://github.com/conda-forge/miniforge"
    exit 1
fi
ok "conda 已找到: $(conda --version)"

# ─── 2. CUDA 版本检测 ───────────────────────────────────────────
CUDA_VERSION=""
CUDA_MAJOR=""
CUDA_MINOR=""

detect_cuda() {
    if command -v nvidia-smi &>/dev/null; then
        CUDA_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
        # nvidia-smi 输出的 CUDA Version 字段
        local cuda_ver
        cuda_ver=$(nvidia-smi 2>/dev/null | grep -oP 'CUDA Version:\s+\K[0-9]+\.[0-9]+' | head -1)
        if [ -n "$cuda_ver" ]; then
            CUDA_MAJOR=${cuda_ver%%.*}
            CUDA_MINOR=${cuda_ver##*.}
            CUDA_VERSION="$cuda_ver"
        fi
    fi

    if [ -z "$CUDA_VERSION" ] && command -v nvcc &>/dev/null; then
        local nvcc_ver
        nvcc_ver=$(nvcc --version 2>/dev/null | grep -oP 'release \K[0-9]+\.[0-9]+' | head -1)
        if [ -n "$nvcc_ver" ]; then
            CUDA_MAJOR=${nvcc_ver%%.*}
            CUDA_MINOR=${nvcc_ver##*.}
            CUDA_VERSION="$nvcc_ver"
        fi
    fi
}

if [ "$FORCE_CPU" -eq 1 ]; then
    info "已指定 --cpu，跳过 CUDA 检测"
else
    detect_cuda
    if [ -z "$CUDA_VERSION" ]; then
        warn "未检测到 CUDA，将安装 CPU 版 PyTorch"
        FORCE_CPU=1
    else
        ok "检测到 CUDA $CUDA_VERSION"
        # CUDA < 11.8 无法运行 PyTorch 2.4+，且旧 PyTorch 不支持 Python 3.11
        # 自动 fallback 到 CPU 版
        if [ "$CUDA_MAJOR" -lt 11 ] || { [ "$CUDA_MAJOR" -eq 11 ] && [ "$CUDA_MINOR" -lt 8 ]; }; then
            warn "CUDA $CUDA_VERSION 版本较低（最低要求 11.8），将安装 CPU 版 PyTorch"
            warn "如需 GPU 支持，请升级 NVIDIA 驱动和 CUDA toolkit 至 11.8+"
            FORCE_CPU=1
        fi
    fi
fi

# ─── 3. 确定 PyTorch index URL 和版本 ───────────────────────────
# 不同 CUDA 版本对应不同的 PyTorch 版本和 Python 版本
#
#   CUDA 10.2  → PyTorch 1.12.1 (最后支持 CUDA 10.2 的版本)  → Python ≤3.10
#   CUDA 11.8  → PyTorch 最新版                               → Python 3.11
#   CUDA 12.x  → PyTorch 最新版                               → Python 3.11
#
select_pytorch_config() {
    local sys_major=$1 sys_minor=$2
    if [ "$sys_major" -gt 12 ] || { [ "$sys_major" -eq 12 ] && [ "$sys_minor" -ge 8 ]; }; then
        echo "cu128|latest|3.11"
    elif [ "$sys_major" -eq 12 ] && [ "$sys_minor" -ge 6 ]; then
        echo "cu126|latest|3.11"
    elif [ "$sys_major" -eq 12 ] && [ "$sys_minor" -ge 4 ]; then
        echo "cu124|latest|3.11"
    elif [ "$sys_major" -eq 12 ] && [ "$sys_minor" -ge 1 ]; then
        echo "cu121|latest|3.11"
    elif [ "$sys_major" -eq 11 ] && [ "$sys_minor" -ge 8 ]; then
        echo "cu118|latest|3.11"
    elif [ "$sys_major" -eq 11 ] && [ "$sys_minor" -ge 3 ]; then
        echo "cu113|1.12.1|3.10"
    elif [ "$sys_major" -eq 11 ] && [ "$sys_minor" -ge 0 ]; then
        echo "cu111|1.12.1|3.10"
    elif [ "$sys_major" -eq 10 ] && [ "$sys_minor" -ge 2 ]; then
        echo "cu102|1.12.1|3.10"
    else
        echo "||"
    fi
}

if [ "$FORCE_CPU" -eq 1 ]; then
    PT_INDEX_URL="https://download.pytorch.org/whl/cpu"
    PT_CUDA_TAG="cpu"
    PT_VERSION_PIN=""
else
    IFS='|' read -r PT_CUDA_TAG PT_VERSION_PIN PYTHON_VERSION_OVERRIDE <<< "$(select_pytorch_config "$CUDA_MAJOR" "$CUDA_MINOR")"
    if [ -z "$PT_CUDA_TAG" ]; then
        error "系统 CUDA $CUDA_VERSION 版本过低，最低要求 CUDA 10.2"
        error "请升级 NVIDIA 驱动或使用 --cpu 安装 CPU 版"
        exit 1
    fi
    PT_INDEX_URL="https://download.pytorch.org/whl/${PT_CUDA_TAG}"
    if [ "$PT_VERSION_PIN" = "latest" ]; then
        ok "将使用最新 PyTorch (${PT_CUDA_TAG})，Python 3.11"
    else
        ok "将使用 PyTorch ${PT_VERSION_PIN} (${PT_CUDA_TAG})，Python ${PYTHON_VERSION_OVERRIDE}"
    fi
fi

# ─── 4. 创建 / 更新 conda 环境 ──────────────────────────────────
ENV_NAME="PN-RISK"
# Python 版本：由 CUDA 版本决定（旧 CUDA 需要旧 PyTorch，旧 PyTorch 需要旧 Python）
if [ -n "${PYTHON_VERSION_OVERRIDE:-}" ]; then
    PYTHON_VERSION="${PYTHON_VERSION_OVERRIDE}"
else
    PYTHON_VERSION="3.11"
fi

if ! conda env list | grep -q "^${ENV_NAME} "; then
    info "创建 conda 环境 ${ENV_NAME} (Python ${PYTHON_VERSION}) ..."
    conda create -n "$ENV_NAME" -y python="$PYTHON_VERSION" -q
    ok "环境创建完成"
else
    info "环境 ${ENV_NAME} 已存在，将原地升级依赖"
fi

# ─── 5. 安装依赖 ────────────────────────────────────────────────
info "激活环境并安装依赖 ..."
# conda activate 会读取 PS1，SSH 非交互模式下可能未定义，临时关闭 nounset
set +u
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"
set -u

# 华为 ModelArts 等平台通过 .pth 文件注入自带的 numpy/包，临时禁用
export PYTHONPATH=""
SITE_PKGS="$(python -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null)"
if [ -f "${SITE_PKGS}/modelarts.pth" ]; then
    mv "${SITE_PKGS}/modelarts.pth" "${SITE_PKGS}/modelarts.pth.disabled"
    info "已临时禁用 modelarts.pth"
fi

# 基础工具
pip install --upgrade pip setuptools wheel -q

# PyTorch（单独安装，确保从正确的 index 下载）
if [ "$FORCE_CPU" -eq 1 ]; then
    PT_INSTALL_SPEC="torch torchvision"
elif [ "${PT_VERSION_PIN:-}" = "latest" ] || [ -z "${PT_VERSION_PIN:-}" ]; then
    PT_INSTALL_SPEC="torch torchvision"
else
    PT_INSTALL_SPEC="torch==${PT_VERSION_PIN} torchvision"
    # PyTorch 1.12.1 对应的 torchvision 版本
    if [[ "$PT_VERSION_PIN" == 1.12.* ]]; then
        PT_INSTALL_SPEC="torch==${PT_VERSION_PIN}+${PT_CUDA_TAG} torchvision==0.13.1+${PT_CUDA_TAG}"
    fi
fi
info "安装/升级 PyTorch (${PT_CUDA_TAG}) ..."
pip install --upgrade \
    ${PT_INSTALL_SPEC} \
    --index-url "$PT_INDEX_URL" \
    -q

# 其余依赖
info "安装/升级其余依赖 ..."
# numpy 先装，pyradiomics 构建时需要 numpy
pip install --upgrade "numpy>=1.24,<2.0" -q
# pyradiomics 用预编译 wheel，避免源码构建问题
pip install --upgrade "pyradiomics==3.0.1" --only-binary :all: -q

pip install --upgrade \
    "numpy>=1.24,<2.0" \
    "pandas>=2.0" \
    "PyYAML>=6.0" \
    "scikit-learn>=1.3" \
    "scipy>=1.10" \
    "Pillow>=10.4,<12" \
    "opencv-python>=4.8" \
    "SimpleITK>=2.3" \
    "pydicom>=2.4" \
    "nibabel>=5.1" \
    "pylidc>=0.2.3" \
    "monai>=1.3,<2" \
    "timm>=0.9" \
    "pytorch-grad-cam>=1.4" \
    "fastapi>=0.111" \
    "uvicorn[standard]>=0.30" \
    "python-multipart>=0.0.9" \
    "pytest>=7.4" \
    "ruff>=0.4" \
    -q

ok "所有依赖安装完成"

# ─── 6. 验证安装 ────────────────────────────────────────────────
info "验证安装 ..."
python - <<'PYEOF'
import sys

def check(mod_name, import_name=None):
    import importlib
    try:
        m = importlib.import_module(import_name or mod_name)
        ver = getattr(m, "__version__", "?")
        print(f"  ✓ {mod_name:<20s} {ver}")
        return True
    except Exception as e:
        print(f"  ✗ {mod_name:<20s} FAILED: {e}")
        return False

import torch
print(f"\n{'─'*40}")
print(f"  Python: {sys.version.split()[0]}")
print(f"  PyTorch: {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"  CUDA version (runtime): {torch.version.cuda}")
print(f"{'─'*40}\n")

checks = [
    ("torch",),
    ("torchvision",),
    ("numpy",),
    ("pandas",),
    ("sklearn",),
    ("scipy",),
    ("cv2",),
    ("monai",),
    ("timm",),
    ("fastapi",),
    ("uvicorn",),
]
failed = sum(1 for c in checks if not check(*c))

if failed:
    print(f"\n⚠ {failed} 个包验证失败，请检查上方错误信息")
    sys.exit(1)
else:
    print("\n✓ 所有核心依赖验证通过")
PYEOF

# ─── 7. 完成 ────────────────────────────────────────────────────
# 恢复 modelarts.pth（如果之前禁用了）
if [ -f "${SITE_PKGS}/modelarts.pth.disabled" ]; then
    mv "${SITE_PKGS}/modelarts.pth.disabled" "${SITE_PKGS}/modelarts.pth"
fi

echo ""
ok "安装完成！"
echo ""
echo "  激活环境:  conda activate ${ENV_NAME}"
echo "  运行应用:  python -m app.main"
echo "  运行测试:  pytest"
echo ""
