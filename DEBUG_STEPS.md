# 排查步骤：为什么总是显示 Cluster 1

## 问题描述
无论输入什么值，UI 都显示 Cluster ID: 1

## 排查步骤

### 步骤 1: 验证 API 返回
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"gaze_valid_ratio":0.186,...}}'
```
**预期结果**: `{"cluster": 0, ...}`

### 步骤 2: 检查浏览器控制台

打开浏览器开发者工具（F12），查看 Console 标签页，点击 "Predict Strategy" 后应该看到：

1. **API 响应日志**:
   ```
   Raw API response: {"cluster":0,"label":"Exploratory / Unstable","latency_ms":0.18}
   result.cluster type: number
   result.cluster value: 0
   Parsed clusterId: 0
   ```

2. **预测结果日志**:
   ```
   Prediction received: {cluster: 0, label: "Exploratory / Unstable", ...}
   ```

3. **UI 更新日志**:
   ```
   Updating UI with prediction: {cluster: 0, ...}
   ✓ clusterId updated to: Cluster ID: 0
   ```

### 步骤 3: 检查可能的问题

#### 问题 A: API 返回的 cluster 是字符串
- **检查**: 查看 `result.cluster type: number` 日志
- **如果显示 `string`**: 说明 API 返回了字符串 "0" 或 "1"
- **已修复**: 代码已添加 `parseInt` 转换

#### 问题 B: 浏览器缓存了旧代码
- **解决**: 强制刷新页面
  - Mac: `Cmd+Shift+R`
  - Windows: `Ctrl+Shift+R`
- **或者**: 清除浏览器缓存

#### 问题 C: UI 元素没有正确更新
- **检查**: 在 Elements 标签页找到 `id="clusterId"` 元素
- **查看**: `textContent` 属性应该是 "Cluster ID: 0"
- **如果显示 "Cluster ID: 1"**: 说明有其他地方修改了这个值

#### 问题 D: 结果面板没有显示
- **检查**: `id="resultPanel"` 元素是否有 `show` 类
- **应该**: `class="result-panel show"`
- **如果没有 `show` 类**: 说明 CSS 没有正确应用

### 步骤 4: 检查代码中的硬编码

搜索是否有硬编码的 cluster 值：
```bash
grep -n "cluster.*1\|cluster.*=.*1" ui/index.html
```

### 步骤 5: 验证数据流

1. **API 响应** → `result.cluster` (应该是 0)
2. **类型转换** → `clusterId` (应该是数字 0)
3. **返回对象** → `prediction.cluster` (应该是 0)
4. **UI 更新** → `clusterId.textContent` (应该是 "Cluster ID: 0")

### 步骤 6: 如果仍然显示 1

请提供以下信息：
1. 浏览器控制台的完整日志（从点击按钮开始）
2. `result.cluster` 的实际值和类型
3. `prediction.cluster` 的实际值
4. `clusterId.textContent` 的实际值

## 已添加的调试代码

1. ✅ API 响应日志
2. ✅ 类型检查日志
3. ✅ 类型转换（确保是数字）
4. ✅ UI 更新日志
5. ✅ 元素可见性检查

## 下一步

请刷新页面（强制刷新），然后：
1. 打开浏览器控制台
2. 点击 "Predict Strategy"
3. 复制所有日志输出
4. 告诉我具体看到了什么

