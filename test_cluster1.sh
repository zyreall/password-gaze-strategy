#!/bin/bash
# 测试得到 Cluster 1 的特征值

echo "=== 测试 Cluster 1 预测 ==="
echo ""

# 使用 Cluster 1 中心值（反标准化后的值）
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "sample_count": 83760.25,
      "gaze_valid_ratio_left": 0.167,
      "gaze_valid_ratio_right": 0.146,
      "gaze_valid_ratio": 0.156,
      "fixation_count": 67859.5,
      "fixation_mean_duration": 1123.94,
      "fixation_median_duration": 709.75,
      "fixation_std_duration": 1117.94,
      "fixation_dispersion": 118.35,
      "saccade_count": 6317.25,
      "saccade_mean_duration": 48.47,
      "blink_count": 0.0,
      "gaze_dispersion": 132.0,
      "pupil_mean": 3.376,
      "pupil_var": 0.111,
      "gaze_x_missing_rate": 0.827,
      "gaze_y_missing_rate": 0.827,
      "event_duration_missing_rate": 0.0007
    }
  }' | python3 -m json.tool

echo ""
echo "=== 在 UI 中使用的简化值（只调整4个关键特征）==="
echo "Gaze Valid Ratio: 0.156"
echo "Pupil Mean: 3.376"
echo "Gaze Dispersion: 132.0"
echo "Fixation Std Duration: 1117.94"

