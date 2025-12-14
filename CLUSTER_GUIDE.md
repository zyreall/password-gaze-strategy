# 如何得到 Cluster 1 (Focused / Stable)

## 问题分析

根据聚类中心分析，要得到 **Cluster 1 (Focused / Stable)**，需要特定的特征值组合。

## 关键特征值要求

### Cluster 0 vs Cluster 1 的特征对比

| 特征 | Cluster 0 中心值 | Cluster 1 中心值 | 得到 Cluster 1 需要 |
|------|-----------------|-----------------|-------------------|
| **gaze_valid_ratio** | 0.190 | 0.156 | **< 0.19** (较低) |
| **pupil_mean** | 3.610 | 3.376 | **< 3.61** (较低) |
| **gaze_dispersion** | 74.832 | 132.000 | **> 75** (较高) |
| **fixation_std_duration** | 1259.837 | 1117.940 | **< 1260** (较低) |

## 推荐设置（得到 Cluster 1）

**使用 Cluster 1 的中心值（最准确）：**
```
Gaze Valid Ratio: 0.156
Pupil Mean: 3.376
Gaze Dispersion: 132.0
Fixation Std Duration: 1117.94
```

**简化设置（在 UI 中测试）：**
```
Gaze Valid Ratio: 0.15-0.16 (较低)
Pupil Mean: 3.3-3.4 (较低)
Gaze Dispersion: 120-135 (较高)
Fixation Std Duration: 1100-1120 (较低)
```

## 测试方法

1. 在 UI 中设置上述值
2. 点击 "Predict Strategy"
3. 应该看到：**Cluster ID: 1** 和 **"Focused / Stable"**

## 为什么默认值总是 Cluster 0？

默认滑块值使用的是数据集均值：
- gaze_valid_ratio: 0.186 (接近 Cluster 0 的 0.190)
- pupil_mean: 3.581 (接近 Cluster 0 的 3.610)
- gaze_dispersion: 81.978 (在两者之间，但更接近 Cluster 0)
- fixation_std_duration: 1242.1 (接近 Cluster 0 的 1259.837)

由于默认值更接近 Cluster 0 的中心，所以总是预测为 Cluster 0。

## 解决方案

### 方案 1：调整滑块值
使用上面推荐的设置来得到 Cluster 1。

### 方案 2：修改默认值
可以修改 UI 中的默认值，使其更接近 Cluster 1 的中心。

### 方案 3：添加提示
在 UI 中添加提示，告诉用户如何调整滑块来得到不同的聚类结果。

