# 故障排除指南

## 问题：点击 "Predict Strategy" 按钮没有反应

### 可能的原因和解决方案

#### 1. API 服务器未运行

**检查方法：**
```bash
# 检查 API 是否在运行
curl http://localhost:8000/health
```

**解决方案：**
```bash
# 启动 API 服务器（在项目根目录）
uvicorn src.api.main:app --reload --port 8000
```

#### 2. 端口冲突

如果端口 8000 被其他服务占用（比如 HTTP 服务器），需要：

**选项 A：停止占用端口的服务**
```bash
# 查找占用端口 8000 的进程
lsof -ti:8000

# 停止该进程（替换 PID 为实际进程 ID）
kill <PID>
```

**选项 B：使用不同的端口**
```bash
# 修改 API 端口为 8001
uvicorn src.api.main:app --reload --port 8001

# 然后修改 ui/index.html 中的 API_BASE_URL
# const API_BASE_URL = 'http://localhost:8001';
```

#### 3. UI 和 API 端口配置

**正确的配置：**
- **API 服务器**：端口 8000（FastAPI）
- **UI HTTP 服务器**：端口 8080（用于提供静态文件）

**启动步骤：**

1. **终端 1 - 启动 API：**
```bash
cd /Users/baronagezhang/password-gaze-strategy
uvicorn src.api.main:app --reload --port 8000
```

2. **终端 2 - 启动 UI 服务器：**
```bash
cd /Users/baronagezhang/password-gaze-strategy/ui
python3 -m http.server 8080
```

3. **打开浏览器：**
```
http://localhost:8080
```

#### 4. 检查浏览器控制台

打开浏览器开发者工具（F12），查看 Console 标签页，检查是否有错误信息：

- `API health check failed` - API 服务器未运行
- `Failed to fetch` - 网络连接问题或 CORS 错误
- `TypeError` - JavaScript 错误

#### 5. 验证 API 是否正常工作

```bash
# 测试健康检查
curl http://localhost:8000/health

# 测试预测端点
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "gaze_valid_ratio": 0.2,
      "fixation_std_duration": 600,
      "gaze_dispersion": 76.0,
      "pupil_mean": 3.6
    }
  }'
```

#### 6. 常见错误消息

- **"Backend API not running"** - API 服务器未启动
- **"无法连接到后端 API"** - 网络问题或端口错误
- **"CORS 错误"** - API 的 CORS 配置问题

### 快速诊断命令

```bash
# 检查所有相关进程
ps aux | grep -E "uvicorn|http.server"

# 检查端口占用
lsof -i:8000
lsof -i:8080

# 测试 API 连接
curl -v http://localhost:8000/health
```

