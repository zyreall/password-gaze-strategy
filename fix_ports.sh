#!/bin/bash
# 修复端口冲突问题

echo "=== 检查端口占用情况 ==="
echo ""

# 检查端口 8000
echo "检查端口 8000..."
PID_8000=$(lsof -ti:8000 | head -1)
if [ -n "$PID_8000" ]; then
    PROCESS=$(ps -p $PID_8000 -o comm= 2>/dev/null)
    echo "  端口 8000 被进程 $PID_8000 ($PROCESS) 占用"
    
    # 如果是 HTTP 服务器，建议停止它
    if echo "$PROCESS" | grep -q "Python\|python"; then
        echo "  建议：停止占用端口 8000 的 HTTP 服务器，让 API 使用该端口"
        echo "  命令：kill $PID_8000"
        read -p "  是否现在停止该进程？(y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            kill $PID_8000
            echo "  ✓ 已停止进程 $PID_8000"
        fi
    fi
else
    echo "  ✓ 端口 8000 空闲"
fi

echo ""
echo "检查端口 8080..."
PID_8080=$(lsof -ti:8080 | head -1)
if [ -n "$PID_8080" ]; then
    PROCESS=$(ps -p $PID_8080 -o comm= 2>/dev/null)
    echo "  端口 8080 被进程 $PID_8080 ($PROCESS) 占用（这是 UI 服务器，应该保留）"
else
    echo "  ✓ 端口 8080 空闲（可以用于 UI 服务器）"
fi

echo ""
echo "=== 正确的启动方式 ==="
echo ""
echo "1. 启动 API 服务器（端口 8000）："
echo "   cd $(pwd)"
echo "   uvicorn src.api.main:app --reload --port 8000"
echo ""
echo "2. 在另一个终端启动 UI 服务器（端口 8080）："
echo "   cd $(pwd)/ui"
echo "   python3 -m http.server 8080"
echo ""
echo "3. 在浏览器中打开："
echo "   http://localhost:8080"
echo ""

