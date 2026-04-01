#!/bin/bash
# 启动实时降噪 Web 服务
# 使用方式：bash web/start.sh [port]

set -e
PORT=${1:-8000}
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

# Activate conda env
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null && conda activate llm 2>/dev/null || true

echo "============================================"
echo "  实时音频降噪 Web 系统"
echo "============================================"
echo ""
echo "  本地访问:    http://localhost:${PORT}"
echo ""
echo "  Cursor SSH 端口转发设置:"
echo "  终端面板 → Ports → 添加端口 ${PORT}"
echo "  或执行:  ssh -L ${PORT}:localhost:${PORT} <user>@<server> -N"
echo ""
echo "  外网访问 (ngrok):"
echo "  ngrok http ${PORT}   →  获得 HTTPS 公网链接（麦克风需要 HTTPS）"
echo ""
echo "  启动服务... Ctrl+C 停止"
echo "============================================"
echo ""

uvicorn web.app:app --host 0.0.0.0 --port "$PORT" --workers 1
