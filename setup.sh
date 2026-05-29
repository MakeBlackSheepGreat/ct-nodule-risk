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
    fi
fi

# ─── 3. 确定 PyTorch index URL ──────────────────────────────────
# PyTorch 2.11 支持的 CUDA 版本: 11.8, 12.1, 12.4, 12.6, 12.8
# 映射规则: 选不超过系统 CUDA 的最高可用版本
select_cuda_tag() {
    local sys_major=$1 sys_minor=$2
    # 按 CUDA 从高到低排列
    if [ "$sys_major" -gt 12 ] || { [ "$sys_major" -eq 12 ] && [ "$sys_minor" -ge 8 ]; }; then
        echo "cu128"
    elif [ "$sys_major" -eq 12 ] && [ "$sys_minor" -ge 6 ]; then
        echo "cu126"
    elif [ "$sys_major" -eq 12 ] && [ "$sys_minor" -ge 4 ]; then
        echo "cu124"
    elif [ "$sys_major" -eq 12 ] && [ "$sys_minor" -ge 1 ]; then
        echo "cu121"
    elif [ "$sys_major" -eq 11 ] && [ "$sys_minor" -ge 8 ]; then
        echo "cu118"
    else
        echo ""
    fi
}

if [ "$FORCE_CPU" -eq 1 ]; then
    PT_INDEX_URL="https://download.pytorch.org/whl/cpu"
    PT_CUDA_TAG="cpu"
else
    PT_CUDA_TAG=$(select_cuda_tag "$CUDA_MAJOR" "$CUDA_MINOR")
    if [ -z "$PT_CUDA_TAG" ]; then
        error "系统 CUDA $CUDA_VERSION 版本过低，最低要求 CUDA 11.8"
        error "请升级 NVIDIA 驱动或使用 --cpu 安装 CPU 版"
        exit 1
    fi
    PT_INDEX_URL="https://download.pytorch.org/whl/${PT_CUDA_TAG}"
    ok "将使用 PyTorch ${PT_CUDA_TAG} 构建"
fi

# ─── 4. 创建 conda 环境 ─────────────────────────────────────────
ENV_NAME="PN-RISK"
PYTHON_VERSION="3.11"

if conda env list | grep -q "^${ENV_NAME} "; then
    warn "环境 ${ENV_NAME} 已存在"
    read -rp "是否删除重建？[y/N] " answer
    if [[ "$answer" =~ ^[Yy]$ ]]; then
        info "删除旧环境 ${ENV_NAME} ..."
        conda env remove -n "$ENV_NAME" -y
    else
        info "保留现有环境，仅更新依赖"
    fi
fi

if ! conda env list | grep -q "^${ENV_NAME} "; then
    info "创建 conda 环境 ${ENV_NAME} (Python ${PYTHON_VERSION}) ..."
    conda create -n "$ENV_NAME" -y python="$PYTHON_VERSION"
    ok "环境创建完成"
fi

# ─── 5. 安装依赖 ────────────────────────────────────────────────
info "激活环境并安装依赖 ..."
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

# 基础工具
pip install --upgrade pip setuptools wheel -q

# PyTorch（单独安装，确保从正确的 index 下载）
info "安装 PyTorch ($PT_CUDA_TAG) ..."
pip install \
    torch torchvision \
    --index-url "$PT_INDEX_URL" \
    -q

# 其余依赖（排除 torch/torchvision 避免重复安装）
info "安装其余依赖 ..."
pip install \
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
    "pyradiomics==3.0.1" \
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
echo ""
ok "安装完成！"
echo ""
echo "  激活环境:  conda activate ${ENV_NAME}"
echo "  运行应用:  python -m app.main"
echo "  运行测试:  pytest"
echo ""
