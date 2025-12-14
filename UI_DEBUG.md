# UI 显示问题调试指南

## 问题：使用默认值显示 Cluster ID 仍然是 0

### 这是正确的行为！

**原因：**
- 默认滑块值使用的是数据集均值
- 数据集均值在标准化空间中是 z=0（所有特征都是 0）
- 计算到两个聚类中心的距离：
  - 到 Cluster 0 的距离：约 0.748
  - 到 Cluster 1 的距离：约 5.238
- 因此预测为 Cluster 0 是**正确的**

### 验证步骤

1. **打开浏览器开发者工具（F12）**
2. **切换到 Console 标签页**
3. **点击 "Predict Strategy" 按钮**
4. **查看日志输出**，应该看到：
   ```
   Prediction received: {cluster: 0, label: "Exploratory / Unstable", ...}
   Updating UI with prediction: {cluster: 0, label: "...", ...}
   ✓ clusterId updated to: Cluster ID: 0
   ✓ clusterId element: [object HTMLDivElement]
   ✓ clusterId visible: block
   ```

### 如果 UI 没有显示 Cluster ID

**可能的原因：**

1. **结果面板没有显示**
   - 检查 CSS：`.result-panel` 默认是 `display: none`
   - 点击按钮后应该添加 `show` 类，变成 `display: block`
   - 在 Elements 标签页检查 `resultPanel` 是否有 `show` 类

2. **clusterId 元素没有找到**
   - 检查 Console 是否有错误：`❌ clusterId element not found!`
   - 如果有，说明 DOM 元素没有正确加载

3. **浏览器缓存问题**
   - 强制刷新：`Cmd+Shift+R` (Mac) 或 `Ctrl+Shift+R` (Windows)
   - 或者清除浏览器缓存

4. **CSS 样式问题**
   - 检查 `.cluster-id` 的样式是否正确
   - 检查是否有其他 CSS 覆盖了显示

### 如何得到 Cluster 1

要得到 Cluster 1，需要使用以下值：

```
Gaze Valid Ratio: 0.156
Pupil Mean: 3.376
Gaze Dispersion: 132.0
Fixation Std Duration: 1117.94
```

### 测试命令

```bash
# 测试 API 返回
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"gaze_valid_ratio":0.186,"fixation_std_duration":1242.1,"gaze_dispersion":81.978,"pupil_mean":3.581,...}}'

# 应该返回: {"cluster": 0, "label": "Exploratory / Unstable", ...}
```

### 调试检查清单

- [ ] API 服务器正在运行（http://localhost:8000/health）
- [ ] UI 服务器正在运行（http://localhost:8080）
- [ ] 浏览器控制台没有 JavaScript 错误
- [ ] 看到 "Prediction received" 日志
- [ ] 看到 "✓ clusterId updated" 日志
- [ ] `resultPanel` 元素有 `show` 类
- [ ] `clusterId` 元素存在且有内容

