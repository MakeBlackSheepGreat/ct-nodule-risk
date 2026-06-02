#!/usr/bin/env bash
# 打包完整可运行 demo（含真实模型权重）
# 用法: bash package_demo.sh
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; CYAN='\033[0;36m'; NC='\033[0m'
info()  { echo -e "${CYAN}[INFO]${NC}  $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${ROOT}/dist"
OUT_NAME="pn-risk-demo.tar.gz"
OUT_PATH="${OUT_DIR}/${OUT_NAME}"
STAGE="${ROOT}/.package_stage"

rm -rf "${STAGE}"
mkdir -p "${STAGE}/pn-risk-demo" "${OUT_DIR}"

DEST="${STAGE}/pn-risk-demo"

# ─── 1. 源码 ────────────────────────────────────────────────────
info "复制源码 ..."
cp -r "${ROOT}/app"        "${DEST}/app"
cp -r "${ROOT}/src"        "${DEST}/src"

# 清理 __pycache__
find "${DEST}" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

# ─── 2. 配置文件 ─────────────────────────────────────────────────
info "复制配置文件 ..."
mkdir -p "${DEST}/configs/inference"
cp "${ROOT}/configs/inference/demo.yml"   "${DEST}/configs/inference/demo.yml"
cp "${ROOT}/configs/paths.example.yml"    "${DEST}/configs/paths.example.yml"

# ─── 3. 前端 ────────────────────────────────────────────────────
if [ ! -d "${ROOT}/frontend/dist" ]; then
    error "frontend/dist 不存在，请先在本地 npm run build"
fi
info "复制前端构建产物 ..."
cp -r "${ROOT}/frontend/dist" "${DEST}/frontend_dist"
# 写一个软链接兼容脚本，启动时自动创建 frontend/dist 指向
cat > "${DEST}/_link_frontend.sh" <<'LINK'
#!/usr/bin/env bash
# 内部工具：将 frontend_dist 软链接为 frontend/dist，供 app/api.py 发现
DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "${DIR}/frontend"
ln -sfn "${DIR}/frontend_dist" "${DIR}/frontend/dist"
LINK
chmod +x "${DEST}/_link_frontend.sh"

# ─── 4. 模型权重 ─────────────────────────────────────────────────
info "复制模型权重 ..."
CKPT_SRC="${ROOT}/artifacts/checkpoints"
CKPT_DST="${DEST}/artifacts/checkpoints"
mkdir -p "${CKPT_DST}"

REQUIRED_CHECKPOINTS=(
    "roi-2p5d-unet-segmenter_fold0_best.pt"
    "roi-convnext-small-segmask_20260515T154203Z_fold0.pt"
    "roi-convnext-small-segmask_20260516T161954Z_fold0.pt"
)

MISSING=0
for ckpt in "${REQUIRED_CHECKPOINTS[@]}"; do
    src="${CKPT_SRC}/${ckpt}"
    if [ ! -f "${src}" ]; then
        error "缺少 checkpoint: ${src}"
    fi
    cp "${src}" "${CKPT_DST}/${ckpt}"
    size=$(du -h "${CKPT_DST}/${ckpt}" | cut -f1)
    ok "  ${ckpt}  (${size})"
done

# ─── 5. Demo 数据 ───────────────────────────────────────────────
info "复制 demo 数据和测试 fixtures ..."
mkdir -p "${DEST}/data/interim/demo"
cp "${ROOT}/data/interim/demo/"*.csv "${DEST}/data/interim/demo/"

mkdir -p "${DEST}/tests/fixtures"
cp -r "${ROOT}/tests/fixtures/"* "${DEST}/tests/fixtures/"

# ─── 6. 启动脚本 ─────────────────────────────────────────────────
info "生成启动脚本 ..."
cat > "${DEST}/start_demo.sh" <<'START'
#!/usr/bin/env bash
# PN-RISK Demo 一键启动
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${DIR}"

# 软链接前端
bash _link_frontend.sh

# 创建必要的运行时目录
mkdir -p artifacts/reports artifacts/visual_evidence artifacts/web_uploads artifacts/dicom_uploads

# 复制路径配置（首次运行时）
if [ ! -f configs/paths.local.yml ]; then
    cp configs/paths.example.yml configs/paths.local.yml
    echo "[INFO] 已生成 configs/paths.local.yml，按需编辑路径配置"
fi

# 激活 conda 环境
if command -v conda &>/dev/null; then
    set +u
    eval "$(conda shell.bash hook)"
    conda activate PN-RISK 2>/dev/null || true
    set -u
fi

# 华为 ModelArts 环境会在 sys.path 注入 modelarts-sdk（含旧 numpy），清除它
export PYTHONPATH=""
SITE_PKGS="$(python -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null)"
if [ -f "${SITE_PKGS}/modelarts.pth" ]; then
    mv "${SITE_PKGS}/modelarts.pth" "${SITE_PKGS}/modelarts.pth.disabled"
fi

HOST="${1:-0.0.0.0}"
PORT="${2:-8000}"

echo ""
echo "  ============================================="
echo "   PN-RISK 肺结节 CT 智能分析 Demo"
echo "   http://${HOST}:${PORT}"
echo "  ============================================="
echo ""

python -m app.main --host "${HOST}" --port "${PORT}"
START
chmod +x "${DEST}/start_demo.sh"

# ─── 7. 安装脚本 ─────────────────────────────────────────────────
cp "${ROOT}/setup.sh"          "${DEST}/setup.sh"
cp "${ROOT}/environment.yml"   "${DEST}/environment.yml"
cp "${ROOT}/requirements.txt"  "${DEST}/requirements.txt"

# ─── 8. 打包 ─────────────────────────────────────────────────────
info "打包中 ..."
tar czf "${OUT_PATH}" -C "${STAGE}" pn-risk-demo
rm -rf "${STAGE}"

SIZE=$(du -h "${OUT_PATH}" | cut -f1)
ok "打包完成: ${OUT_PATH}  (${SIZE})"
echo ""
echo "  部署步骤："
echo "    1. 上传到服务器:   scp ${OUT_NAME} user@server:~/"
echo "    2. 解压:           tar xzf ${OUT_NAME}"
echo "    3. 安装依赖:       cd pn-risk-demo && bash setup.sh"
echo "    4. 启动 demo:      bash start_demo.sh"
echo "    5. 浏览器访问:     http://<服务器IP>:8000"
echo ""
