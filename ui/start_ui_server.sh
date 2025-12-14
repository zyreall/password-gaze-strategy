#!/bin/bash
# 启动 UI 服务器的便捷脚本

echo "正在启动 UI 服务器..."
echo ""

# 切换到 ui 目录
cd "$(dirname "$0")"

# 检查端口是否被占用
if lsof -ti:8080 > /dev/null 2>&1; then
    echo "⚠️  警告：端口 8080 已被占用"
    echo "正在尝试停止占用端口的进程..."
    lsof -ti:8080 | xargs kill 2>/dev/null
    sleep 1
fi

# 检查端口是否现在空闲
if lsof -ti:8080 > /dev/null 2>&1; then
    echo "❌ 无法释放端口 8080，请手动停止占用该端口的进程"
    echo "使用命令：lsof -ti:8080 | xargs kill"
    exit 1
fi

echo "✓ 端口 8080 空闲"
echo "✓ 工作目录: $(pwd)"
echo ""
echo "启动 UI 服务器..."
echo "访问地址：http://localhost:8080"
echo ""
echo "按 Ctrl+C 停止服务器"
echo ""

# 启动 HTTP 服务器
python3 -m http.server 8080

