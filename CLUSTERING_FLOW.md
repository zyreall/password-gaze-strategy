# 聚类模块调用流程说明

## 完整流程

### 1. 前端收集特征（4个滑块值）
```
用户调整滑块 → 
gaze_valid_ratio: 0.2
fixation_std_duration: 600
gaze_dispersion: 76.0
pupil_mean: 3.6
```

### 2. 前端构建完整特征向量（18个特征）
```javascript
// ui/index.html - predictStrategyAPI 函数
// 使用 modelParams 填充所有18个特征：
- 4个来自滑块（用户输入）
- 14个使用数据集均值（modelParams.scaler_mean）
```

### 3. 前端发送请求到 API
```javascript
POST http://localhost:8000/predict
{
  "features": {
    "gaze_valid_ratio": 0.2,
    "fixation_std_duration": 600,
    "gaze_dispersion": 76.0,
    "pupil_mean": 3.6,
    "sample_count": 55153.47,  // 数据集均值
    "gaze_valid_ratio_left": 0.19,  // 数据集均值
    ... (共18个特征)
  }
}
```

### 4. 后端接收并验证（src/api/main.py 第184-194行）
```python
# 验证所有18个特征是否存在
required_features = set(MODEL_PARAMS['features'])  # 18个特征
provided_features = set(request.features.keys())
missing_features = required_features - provided_features
```

### 5. 后端标准化特征（z-score）（第210-217行）
```python
# 应用标准化: (x - mean) / std
scaler_mean = np.array([MODEL_PARAMS['scaler_mean'][f] for f in MODEL_PARAMS['features']])
scaler_std = np.array([MODEL_PARAMS['scaler_std'][f] for f in MODEL_PARAMS['features']])
feature_vector_z = (feature_array - scaler_mean) / scaler_std
```

### 6. **聚类推理：计算到聚类中心的距离**（第219-224行）
```python
# 这是 KMeans 聚类的核心推理步骤！
centers_z = np.array(MODEL_PARAMS['centers_z'])  # 2个聚类中心，每个18维
distances = []
for center in centers_z:
    dist = np.linalg.norm(feature_vector_z - center)  # 欧氏距离
    distances.append(dist)
```

### 7. **聚类分配：选择最近的聚类**（第226-227行）
```python
# 选择距离最小的聚类（argmin）
cluster_id = int(np.argmin(distances))
```

### 8. 映射到标签并返回（第229-240行）
```python
label = "Focused / Stable" if cluster_id == 1 else "Exploratory / Unstable"
return PredictionResponse(
    cluster=cluster_id,
    label=label,
    latency_ms=round(latency_ms, 2)
)
```

## 关键点

✅ **聚类模块确实被调用了！**

- **位置**: `src/api/main.py` 第219-227行
- **方法**: 
  1. 计算标准化特征向量到每个聚类中心的欧氏距离
  2. 使用 `argmin` 选择距离最小的聚类
- **这是标准的 KMeans 推理过程**（不是训练，是预测/推理）

## 为什么需要18个特征？

KMeans 模型是在18个特征上训练的，所以推理时也需要18个特征：
- 4个来自用户输入（滑块）
- 14个使用数据集均值（相当于 z=0，即标准化后的均值）

这样保证了特征向量与训练时的维度一致。

## 验证方法

在浏览器控制台（F12）中，你应该看到：
```
Using model params to build full feature vector (18 features)
Built feature vector with 18 features
Calling API at: http://localhost:8000/predict
Prediction received: {cluster: 0, label: "Exploratory / Unstable", ...}
```

如果看到 "Model params not loaded"，说明 modelParams 没有正确加载，会fallback到只发送4个特征（这会导致API错误）。

