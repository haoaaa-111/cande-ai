#!/bin/bash
set -e

cd "$(dirname "$0")"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}[✓] 启动 CANDE-AI RAG System${NC}"
echo "================================================"

# 检查配置文件
if [ ! -f .env ]; then
    echo -e "${YELLOW}[!] 未找到 .env 文件${NC}"
    echo "  请复制 .env.example 为 .env 并填入配置"
    exit 1
fi

if [ ! -f config/settings.yaml ]; then
    echo -e "${YELLOW}[!] 未找到 config/settings.yaml 文件${NC}"
    echo "  请复制 config/settings.yaml.example 为 config/settings.yaml 并填入配置"
    exit 1
fi

# 停止旧的 Streamlit 进程
pkill -f "streamlit run" 2>/dev/null || true
sleep 1

# 启动 Streamlit
echo -e "${GREEN}[✓] 启动 Streamlit 服务 (端口 8502)...${NC}"
nohup .venv/bin/python -m streamlit run public_qa.py \
    --server.port 8502 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false \
    > logs/streamlit.log 2>&1 &

STREAMLIT_PID=$!
echo "  Streamlit PID: $STREAMLIT_PID"

sleep 4

# 获取访问地址
LOCAL_IP=$(hostname -I | awk '{print $1}')

echo -e "\n${GREEN}================================================${NC}"
echo -e "${GREEN}  服务启动成功！${NC}"
echo -e "${GREEN}================================================${NC}"
echo ""
echo "访问地址:"
echo "  - 本地访问: http://localhost:8502"
echo "  - 局域网访问: http://${LOCAL_IP}:8502"
echo ""
echo -e "${YELLOW}提示:${NC}"
echo "  - 停止服务: kill $STREAMLIT_PID"
echo "  - 查看日志: tail -f logs/streamlit.log"
