# Supervised Baseline Results

- Dataset size: **62 trials**
- Class distribution:
  - `effortful`: 2
  - `exploratory`: 25
  - `focused`: 28
  - `hesitant`: 7

## Models
- **Logistic Regression (multinomial, L2, class_weight='balanced')**
- **Linear SVM (One-vs-Rest, class_weight='balanced')**
- **Linear Regression baseline (multi-output, argmax over class scores)**

## Macro Metrics (5-fold Stratified CV)

| model | macro_precision | macro_recall | macro_f1 | std_f1 |
|-------|-----------------|-------------|----------|--------|
| logistic_regression | 0.713 | 0.720 | 0.712 | 0.094 |
| svm | 0.733 | 0.735 | 0.732 | 0.020 |
| linear_regression | 0.593 | 0.618 | 0.603 | 0.129 |

## Interpretation

- The best-performing model by macro-F1 is **Linear SVM (One-vs-Rest, class_weight='balanced')** with macro-F1 = **0.732**.
- The strategy classes are imbalanced in the dataset; macro-averaged metrics ensure that each class contributes equally to the reported scores.
- All three linear models achieve comparable macro-F1 scores on this feature set, indicating that linear decision boundaries are sufficient to separate the four strategy labels in this dataset.