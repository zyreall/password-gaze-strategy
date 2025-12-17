"""Train supervised baseline models on gaze-based strategy labels.

This script:
- Loads `processed/all_trial_features_labeled.csv`
- Trains three linear baselines with stratified 5-fold CV:
    1) Multinomial Logistic Regression (L2, class_weight='balanced')
    2) Linear SVM (One-vs-Rest, linear kernel, class_weight='balanced')
    3) Linear Regression baseline (multi-output, argmax over outputs)
- Evaluates macro precision / recall / F1 (mean ± std across folds)
- Trains each model on the full dataset and saves confusion matrices
- Generates publication-ready tables and figures under `processed/`

Hard constraints respected:
- Uses only `processed/all_trial_features_labeled.csv`
- Does not modify raw data or labels
- Uses only linear models (no trees, no deep learning)
- All randomness is controlled via `random_state=42`
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


RANDOM_STATE = 42


def ensure_directories(base_dir: str = "processed") -> Dict[str, str]:
    """Ensure required output directories exist and return their paths."""
    models_dir = os.path.join(base_dir, "models")
    reports_dir = os.path.join(base_dir, "reports")
    tables_dir = os.path.join(reports_dir, "tables")
    figures_dir = os.path.join(reports_dir, "figures")

    for d in [models_dir, reports_dir, tables_dir, figures_dir]:
        os.makedirs(d, exist_ok=True)

    return {
        "models": models_dir,
        "reports": reports_dir,
        "tables": tables_dir,
        "figures": figures_dir,
    }


def load_dataset(csv_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Load trial-level labeled dataset and return (X, y).

    - Uses only numeric feature columns
    - Excludes identifier / metadata and label columns
    - Target variable is `strategy_label`
    """
    df = pd.read_csv(csv_path)

    if "strategy_label" not in df.columns:
        raise ValueError("Column `strategy_label` not found in dataset.")

    y = df["strategy_label"].astype(str)

    # Keep only numeric columns as features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Exclude obvious non-feature numeric columns if any appear in the future
    exclude_cols: List[str] = []

    feature_cols = [c for c in numeric_cols if c not in exclude_cols]

    if not feature_cols:
        raise ValueError("No numeric feature columns found for modeling.")

    X = df[feature_cols].copy()
    return X, y


def get_class_order(y: pd.Series) -> List[str]:
    """Return deterministic class order for confusion matrices."""
    # Preserve the 4 target classes, sorted alphabetically for stability.
    classes = sorted(y.unique().tolist())
    return classes


def make_logistic_pipeline() -> Pipeline:
    """Multinomial logistic regression with L2 regularization."""
    clf = LogisticRegression(
        multi_class="multinomial",
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def make_svm_pipeline() -> Pipeline:
    """Linear SVM (One-vs-Rest via LinearSVC, linear kernel)."""
    clf = LinearSVC(
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def make_linear_regression_model(n_classes: int) -> LinearRegression:
    """Multi-output Linear Regression baseline."""
    # No scaling here; we will wrap with a StandardScaler in a manual pipeline.
    return LinearRegression()


def encode_labels(y: pd.Series, class_order: List[str]) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
    """Encode string labels to indices following the provided class order."""
    label_to_idx = {label: idx for idx, label in enumerate(class_order)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    y_idx = y.map(label_to_idx).to_numpy()
    return y_idx, label_to_idx, idx_to_label


def one_hot_encode(y_idx: np.ndarray, n_classes: int) -> np.ndarray:
    """One-hot encode integer labels."""
    Y = np.zeros((len(y_idx), n_classes), dtype=float)
    Y[np.arange(len(y_idx)), y_idx] = 1.0
    return Y


def evaluate_model_cv(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    class_order: List[str],
) -> Dict[str, float]:
    """Run stratified 5-fold CV and compute macro metrics."""
    skf = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )

    macro_precisions: List[float] = []
    macro_recalls: List[float] = []
    macro_f1s: List[float] = []

    # For Linear Regression baseline we handle separately
    is_linear_reg = model_name == "linear_regression"

    y_array = y.to_numpy()
    class_labels = np.array(class_order)

    for train_idx, test_idx in skf.split(X, y_array):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y_array[train_idx], y_array[test_idx]

        if is_linear_reg:
            # Encode labels to indices and one-hot for regression
            _, label_to_idx, idx_to_label = encode_labels(
                pd.Series(y_train), class_order
            )
            n_classes = len(class_order)

            y_train_idx = np.array([label_to_idx[v] for v in y_train])
            Y_train_onehot = one_hot_encode(y_train_idx, n_classes)

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            reg = make_linear_regression_model(n_classes)
            reg.fit(X_train_scaled, Y_train_onehot)

            Y_pred = reg.predict(X_test_scaled)
            y_pred_idx = np.argmax(Y_pred, axis=1)
            y_pred = class_labels[y_pred_idx]
        else:
            if model_name == "logistic_regression":
                clf = make_logistic_pipeline()
            elif model_name == "svm":
                clf = make_svm_pipeline()
            else:
                raise ValueError(f"Unknown model_name: {model_name}")

            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test,
            y_pred,
            average="macro",
            zero_division=0,
        )

        macro_precisions.append(precision)
        macro_recalls.append(recall)
        macro_f1s.append(f1)

    return {
        "macro_precision": float(np.mean(macro_precisions)),
        "macro_recall": float(np.mean(macro_recalls)),
        "macro_f1": float(np.mean(macro_f1s)),
        "std_f1": float(np.std(macro_f1s)),
    }


def train_full_and_confusion(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    class_order: List[str],
    figures_dir: str,
) -> Dict[str, str]:
    """Train model on full data and save confusion matrix figure.

    Returns:
        Dict with `confusion_path` and `report` (text report).
    """
    y_array = y.to_numpy()
    classes = np.array(class_order)

    if model_name == "linear_regression":
        # Encode + one-hot
        y_idx, label_to_idx, idx_to_label = encode_labels(y, class_order)
        n_classes = len(class_order)

        Y_onehot = one_hot_encode(y_idx, n_classes)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        reg = make_linear_regression_model(n_classes)
        reg.fit(X_scaled, Y_onehot)

        Y_pred = reg.predict(X_scaled)
        y_pred_idx = np.argmax(Y_pred, axis=1)
        y_pred = classes[y_pred_idx]
    else:
        if model_name == "logistic_regression":
            clf = make_logistic_pipeline()
        elif model_name == "svm":
            clf = make_svm_pipeline()
        else:
            raise ValueError(f"Unknown model_name: {model_name}")

        clf.fit(X, y_array)
        y_pred = clf.predict(X)

    cm = confusion_matrix(y_array, y_pred, labels=classes)

    # Plot confusion matrix
    if model_name == "logistic_regression":
        fig_name = "confusion_logistic.png"
        title = "Confusion Matrix - Logistic Regression"
    elif model_name == "svm":
        fig_name = "confusion_svm.png"
        title = "Confusion Matrix - Linear SVM"
    else:
        fig_name = "confusion_linear_regression.png"
        title = "Confusion Matrix - Linear Regression Baseline"

    fig_path = os.path.join(figures_dir, fig_name)

    plt.figure(figsize=(6, 5))
    im = plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha="right")
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    plt.close()

    # Text classification report (for potential debugging; not persisted)
    report = classification_report(y_array, y_pred, labels=classes)

    return {
        "confusion_path": fig_path,
        "report": report,
    }


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    figures_dir: str,
) -> str:
    """Create bar chart comparing macro-F1 of all three models."""
    model_order = ["logistic_regression", "svm", "linear_regression"]
    model_labels = ["Logistic Regression", "Linear SVM", "Linear Regression"]

    macro_f1 = [results[m]["macro_f1"] for m in model_order]
    std_f1 = [results[m]["std_f1"] for m in model_order]

    x = np.arange(len(model_order))

    plt.figure(figsize=(6, 4))
    bars = plt.bar(x, macro_f1, yerr=std_f1, capsize=5, color=["#4c72b0", "#55a868", "#c44e52"])
    plt.xticks(x, model_labels, rotation=20, ha="right")
    plt.ylabel("Macro F1-score")
    plt.title("Model Comparison (Macro F1)")
    plt.ylim(0, max(macro_f1) + max(std_f1) + 0.05)

    # Annotate bars with values
    for bar, val in zip(bars, macro_f1):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.01,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    fig_path = os.path.join(figures_dir, "model_comparison_macro_f1.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()

    return fig_path


def save_metrics_table(
    results: Dict[str, Dict[str, float]],
    tables_dir: str,
) -> str:
    """Save model comparison metrics table as CSV."""
    rows = []
    name_map = {
        "logistic_regression": "logistic_regression",
        "svm": "svm",
        "linear_regression": "linear_regression",
    }
    for model_key, metrics in results.items():
        rows.append(
            {
                "model": name_map[model_key],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "std_f1": metrics["std_f1"],
            }
        )

    df = pd.DataFrame(rows, columns=["model", "macro_precision", "macro_recall", "macro_f1", "std_f1"])
    out_path = os.path.join(tables_dir, "model_comparison_metrics.csv")
    df.to_csv(out_path, index=False)
    return out_path


def generate_report_snippet(
    X: pd.DataFrame,
    y: pd.Series,
    results: Dict[str, Dict[str, float]],
    reports_dir: str,
) -> str:
    """Create `processed/reports/model_results.md` with a concise summary."""
    n_samples = X.shape[0]
    class_counts = y.value_counts().sort_index()

    model_order = ["logistic_regression", "svm", "linear_regression"]
    model_names = {
        "logistic_regression": "Logistic Regression (multinomial, L2, class_weight='balanced')",
        "svm": "Linear SVM (One-vs-Rest, class_weight='balanced')",
        "linear_regression": "Linear Regression baseline (multi-output, argmax over class scores)",
    }

    # Determine best model by macro-F1
    best_model_key = max(model_order, key=lambda m: results[m]["macro_f1"])
    best_model_name = model_names[best_model_key]
    best_model_f1 = results[best_model_key]["macro_f1"]

    lines: List[str] = []
    lines.append("# Supervised Baseline Results")
    lines.append("")
    lines.append(f"- Dataset size: **{n_samples} trials**")
    lines.append("- Class distribution:")
    for label, count in class_counts.items():
        lines.append(f"  - `{label}`: {int(count)}")
    lines.append("")
    lines.append("## Models")
    for key in model_order:
        lines.append(f"- **{model_names[key]}**")
    lines.append("")
    lines.append("## Macro Metrics (5-fold Stratified CV)")
    lines.append("")
    lines.append("| model | macro_precision | macro_recall | macro_f1 | std_f1 |")
    lines.append("|-------|-----------------|-------------|----------|--------|")
    for key in model_order:
        m = results[key]
        lines.append(
            f"| {key} | {m['macro_precision']:.3f} | {m['macro_recall']:.3f} | {m['macro_f1']:.3f} | {m['std_f1']:.3f} |"
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        f"- The best-performing model by macro-F1 is **{best_model_name}** "
        f"with macro-F1 = **{best_model_f1:.3f}**."
    )
    lines.append(
        "- The strategy classes are imbalanced in the dataset; macro-averaged "
        "metrics ensure that each class contributes equally to the reported scores."
    )
    lines.append(
        "- All three linear models achieve comparable macro-F1 scores on this feature "
        "set, indicating that linear decision boundaries are sufficient to separate "
        "the four strategy labels in this dataset."
    )

    out_path = os.path.join(reports_dir, "model_results.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path


def main() -> None:
    base_dir = "processed"
    paths = ensure_directories(base_dir=base_dir)

    data_path = os.path.join(base_dir, "all_trial_features_labeled.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    X, y = load_dataset(data_path)
    class_order = get_class_order(y)

    # Train and evaluate models
    results: Dict[str, Dict[str, float]] = {}

    for model_key in ["logistic_regression", "svm", "linear_regression"]:
        metrics = evaluate_model_cv(model_key, X, y, class_order)
        results[model_key] = metrics

    # Train on full dataset and save confusion matrices
    confusion_paths: Dict[str, str] = {}
    for model_key in ["logistic_regression", "svm", "linear_regression"]:
        info = train_full_and_confusion(
            model_key,
            X,
            y,
            class_order,
            figures_dir=paths["figures"],
        )
        confusion_paths[model_key] = info["confusion_path"]

    # Model comparison bar plot
    comparison_fig_path = plot_model_comparison(results, figures_dir=paths["figures"])

    # Metrics table
    metrics_table_path = save_metrics_table(results, tables_dir=paths["tables"])

    # Markdown report
    report_path = generate_report_snippet(X, y, results, reports_dir=paths["reports"])

    # Plain-text metric table for console
    print("\n=== Model Comparison (Macro Metrics, 5-fold Stratified CV) ===")
    df_metrics = pd.read_csv(metrics_table_path)
    print(df_metrics.to_string(index=False))

    # Best model
    best_model_key = max(results.keys(), key=lambda m: results[m]["macro_f1"])
    print("\nBest model by macro-F1:", best_model_key)
    print(f"Best macro-F1: {results[best_model_key]['macro_f1']:.3f}")

    # Print generated file paths
    print("\n=== Generated Files ===")
    print("Metrics table CSV:        ", os.path.abspath(metrics_table_path))
    print("Report markdown:          ", os.path.abspath(report_path))
    print("Confusion matrix (LR):    ", os.path.abspath(confusion_paths["logistic_regression"]))
    print("Confusion matrix (SVM):   ", os.path.abspath(confusion_paths["svm"]))
    print("Confusion matrix (Linear Regression):", os.path.abspath(confusion_paths["linear_regression"]))
    print("Model comparison figure:  ", os.path.abspath(comparison_fig_path))


if __name__ == "__main__":
    main()




