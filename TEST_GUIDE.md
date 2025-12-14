# 功能测试指南

## 当前服务器状态

✅ **API 服务器**: http://localhost:8000 (运行中)
✅ **UI 服务器**: http://localhost:8080 (运行中)

## 测试步骤

### 1. 打开网站

在浏览器中访问：**http://localhost:8080**

### 2. 测试预测功能

#### 步骤 A：检查页面加载
- [ ] 页面正常显示
- [ ] 可以看到 4 个滑块（Gaze Valid Ratio, Fixation Std Duration, Gaze Dispersion, Pupil Mean）
- [ ] 可以看到 "Predict Strategy" 按钮
- [ ] 打开浏览器开发者工具（F12），查看 Console 标签页

#### 步骤 B：测试预测
1. **调整滑块值**（使用默认值或任意值）：
   - Gaze Valid Ratio: 0.20
   - Fixation Std Duration: 600
   - Gaze Dispersion: 76.0
   - Pupil Mean: 3.60

2. **点击 "Predict Strategy" 按钮**

3. **检查结果**：
   - [ ] 显示策略标签（"Focused / Stable" 或 "Exploratory / Unstable"）
   - [ ] 显示 Cluster ID（0 或 1）
   - [ ] 显示延迟时间（例如 "Latency: 2.16 ms"）
   - [ ] 显示反馈建议（2-3 条）

#### 步骤 C：测试不同输入
尝试不同的滑块组合：
- **高专注度**：Gaze Valid Ratio = 0.3, Pupil Mean = 4.0
- **低专注度**：Gaze Valid Ratio = 0.15, Pupil Mean = 3.0

### 3. 检查控制台日志

在浏览器开发者工具的 Console 中应该看到：
```
UI loaded. API base URL: http://localhost:8000
✓ API health check passed: {status: "healthy", ...}
Predict button clicked!
Input values: {gazeValidRatio: 0.2, ...}
Calling API at: http://localhost:8000/predict
Prediction received: {cluster: 0, label: "...", latency_ms: ...}
Prediction #1 successful: 0 "Exploratory / Unstable" (2.16ms)
```

### 4. 测试错误处理

#### 测试 A：停止 API 服务器
1. 停止 API 服务器（在运行 uvicorn 的终端按 Ctrl+C）
2. 刷新页面
3. 点击 "Predict Strategy"
4. 应该看到错误消息："无法连接到后端 API..."

#### 测试 B：恢复 API 服务器
1. 重新启动 API 服务器
2. 再次点击 "Predict Strategy"
3. 应该正常显示预测结果

## API 直接测试

### 测试健康检查
```bash
curl http://localhost:8000/health
```

预期响应：
```json
{
  "status": "healthy",
  "model_loaded": true,
  "k": 2,
  "n_features": 18
}
```

### 测试预测端点
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "gaze_valid_ratio": 0.2,
      "fixation_std_duration": 600,
      "gaze_dispersion": 76.0,
      "pupil_mean": 3.6,
      "sample_count": 55153.47,
      "gaze_valid_ratio_left": 0.19,
      "gaze_valid_ratio_right": 0.18,
      "fixation_count": 49601.78,
      "fixation_mean_duration": 1506.57,
      "fixation_median_duration": 1132.38,
      "fixation_dispersion": 74.29,
      "saccade_count": 2889.34,
      "saccade_mean_duration": 43.52,
      "blink_count": 0.0,
      "pupil_var": 0.071,
      "gaze_x_missing_rate": 0.806,
      "gaze_y_missing_rate": 0.806,
      "event_duration_missing_rate": 0.0008
    }
  }'
```

预期响应：
```json
{
  "cluster": 0,
  "label": "Exploratory / Unstable",
  "latency_ms": 2.16
}
```

## 预期行为

### 正常情况
- ✅ 按钮点击后立即禁用
- ✅ 显示加载状态（如果有）
- ✅ 1-5 毫秒内返回结果
- ✅ 结果面板显示并高亮（绿色=专注，红色=探索）
- ✅ 按钮重新启用

### 错误情况
- ❌ API 未运行：显示中文错误消息
- ❌ 网络错误：显示连接错误
- ❌ 无效响应：显示格式错误消息

## 性能指标

- **延迟**: < 10 ms（本地）
- **响应时间**: 即时（无网络延迟时）
- **错误处理**: 用户友好的中文错误消息

## 故障排除

如果遇到问题，请检查：
1. API 服务器是否在运行：`curl http://localhost:8000/health`
2. UI 服务器是否在运行：访问 http://localhost:8080
3. 浏览器控制台是否有错误
4. 网络连接是否正常

查看详细故障排除指南：`TROUBLESHOOTING.md`

