#!/bin/bash
# 启动 API 服务器的便捷脚本

echo "正在启动 API 服务器..."
echo ""

# 检查端口是否被占用
if lsof -ti:8000 > /dev/null 2>&1; then
    echo "⚠️  警告：端口 8000 已被占用"
    echo "正在尝试停止占用端口的进程..."
    lsof -ti:8000 | xargs kill 2>/dev/null
    sleep 1
fi

# 检查端口是否现在空闲
if lsof -ti:8000 > /dev/null 2>&1; then
    echo "❌ 无法释放端口 8000，请手动停止占用该端口的进程"
    echo "使用命令：lsof -ti:8000 | xargs kill"
    exit 1
fi

echo "✓ 端口 8000 空闲"
echo ""
echo "启动 API 服务器..."
echo "访问地址：http://localhost:8000"
echo "API 文档：http://localhost:8000/docs"
echo ""
echo "按 Ctrl+C 停止服务器"
echo ""

# 启动 uvicorn
uvicorn src.api.main:app --reload --port 8000

