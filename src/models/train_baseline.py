#!/usr/bin/env python3
"""
Train baseline model to predict password strength from gaze features.

Uses GroupKFold cross-validation to avoid data leakage across participants.
Supports both regression (for numeric ratings) and classification (for binary labels).
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, r2_score,
    accuracy_score, f1_score, classification_report
)
from sklearn.inspection import permutation_importance

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def prepare_features_and_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Prepare feature matrix, labels, and groups."""
    # Drop sensitive columns first (privacy-by-design)
    from src.utils.privacy import drop_sensitive_columns
    df = drop_sensitive_columns(df)
    
    # Separate features from metadata
    feature_cols = [c for c in df.columns if c not in ['trial_id', 'participant_id', 'y_label']]
    
    X = df[feature_cols].copy()
    y = df['y_label'].copy()
    groups = df['participant_id'].copy()
    
    # Handle any remaining NaNs
    X = X.fillna(0.0)
    
    return X, y, groups


def train_regression_model(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> Dict:
    """Train Ridge regression model with GroupKFold."""
    n_splits = min(5, groups.nunique())  # Use 5-fold or fewer if not enough groups
    gkf = GroupKFold(n_splits=n_splits)
    
    mae_scores = []
    r2_scores = []
    fold_models = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = Ridge(alpha=1.0, random_state=42)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_val)
        
        mae = mean_absolute_error(y_val, y_pred)
        r2 = r2_score(y_val, y_pred)
        
        mae_scores.append(mae)
        r2_scores.append(r2)
        fold_models.append(model)
        
        logger.info(f"Fold {fold_idx + 1}: MAE={mae:.4f}, R2={r2:.4f}")
    
    # Train final model on all data for feature importance
    final_model = Ridge(alpha=1.0, random_state=42)
    final_model.fit(X, y)
    
    # Compute permutation importance
    perm_importance = permutation_importance(
        final_model, X, y, n_repeats=10, random_state=42, n_jobs=-1
    )
    
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance_mean': perm_importance.importances_mean,
        'importance_std': perm_importance.importances_std,
    }).sort_values('importance_mean', ascending=False)
    
    return {
        'mae_mean': np.mean(mae_scores),
        'mae_std': np.std(mae_scores),
        'r2_mean': np.mean(r2_scores),
        'r2_std': np.std(r2_scores),
        'scores': {
            'mae': mae_scores,
            'r2': r2_scores,
        },
        'feature_importance': feature_importance,
        'model': final_model,
    }


def train_classification_model(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> Dict:
    """Train classification model with GroupKFold."""
    # Convert y to binary if needed (handle 0.5 placeholder)
    y_binary = y.copy()
    if y_binary.nunique() > 2:
        # If we have continuous values, threshold at median
        threshold = y_binary.median()
        y_binary = (y_binary >= threshold).astype(int)
        logger.info(f"Binarizing labels at threshold {threshold:.2f}")
    
    n_splits = min(5, groups.nunique())
    gkf = GroupKFold(n_splits=n_splits)
    
    accuracy_scores = []
    f1_scores = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y_binary, groups)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y_binary.iloc[train_idx], y_binary.iloc[val_idx]
        
        model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_val)
        
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average='macro')
        
        accuracy_scores.append(acc)
        f1_scores.append(f1)
        
        logger.info(f"Fold {fold_idx + 1}: Accuracy={acc:.4f}, Macro-F1={f1:.4f}")
    
    # Train final model on all data for feature importance
    final_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    final_model.fit(X, y_binary)
    
    # Feature importance from random forest
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': final_model.feature_importances_,
    }).sort_values('importance', ascending=False)
    
    return {
        'accuracy_mean': np.mean(accuracy_scores),
        'accuracy_std': np.std(accuracy_scores),
        'f1_mean': np.mean(f1_scores),
        'f1_std': np.std(f1_scores),
        'scores': {
            'accuracy': accuracy_scores,
            'f1': f1_scores,
        },
        'feature_importance': feature_importance,
        'model': final_model,
        'label_distribution': y_binary.value_counts().to_dict(),
    }


def generate_report(
    df: pd.DataFrame,
    regression_results: Dict,
    classification_results: Dict,
    output_path: Path
) -> None:
    """Generate markdown report with model results."""
    X, y, groups = prepare_features_and_labels(df)
    
    # Determine label definition
    if y.nunique() == 2:
        label_def = f"Binary label from passwordType: {sorted(y.unique())}"
    elif y.nunique() > 2:
        label_def = f"Continuous label from passwordType (median threshold: {y.median():.2f} for classification)"
    else:
        label_def = "Label from passwordType column"
    
    report_lines = [
        "# Baseline Model Report: Password Strength Prediction from Gaze Features",
        "",
        "## Dataset Summary",
        "",
        f"- **Number of trials:** {len(df)}",
        f"- **Number of participants:** {df['participant_id'].nunique()}",
        f"- **Number of features:** {len(X.columns)}",
        f"- **Feature list:** {', '.join(X.columns.tolist())}",
        "",
        "## Label Definition",
        "",
        label_def,
        "",
        f"- **Label distribution:**",
    ]
    
    label_counts = df['y_label'].value_counts().sort_index()
    for label_val, count in label_counts.items():
        report_lines.append(f"  - Label {label_val}: {count} trials ({count/len(df)*100:.1f}%)")
    
    report_lines.extend([
        "",
        "## Cross-Validation Method",
        "",
        "**GroupKFold** split by `participant_id` to avoid data leakage across participants.",
        f"Number of folds: {min(5, groups.nunique())}",
        "",
        "---",
        "",
        "## Regression Results (Ridge Regression)",
        "",
        f"- **Mean Absolute Error (MAE):** {regression_results['mae_mean']:.4f} ± {regression_results['mae_std']:.4f}",
        f"- **R² Score:** {regression_results['r2_mean']:.4f} ± {regression_results['r2_std']:.4f}",
        "",
        "### Per-fold Results",
        "",
        "| Fold | MAE | R² |",
        "|------|-----|-----|",
    ])
    
    for idx, (mae, r2) in enumerate(zip(regression_results['scores']['mae'], regression_results['scores']['r2'])):
        report_lines.append(f"| {idx + 1} | {mae:.4f} | {r2:.4f} |")
    
    report_lines.extend([
        "",
        "### Top Feature Importances (Permutation Importance)",
        "",
        "| Feature | Importance (mean) | Importance (std) |",
        "|---------|-------------------|------------------|",
    ])
    
    top_features = regression_results['feature_importance'].head(10)
    for _, row in top_features.iterrows():
        report_lines.append(f"| {row['feature']} | {row['importance_mean']:.4f} | {row['importance_std']:.4f} |")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Classification Results (Random Forest)",
        "",
        f"- **Accuracy:** {classification_results['accuracy_mean']:.4f} ± {classification_results['accuracy_std']:.4f}",
        f"- **Macro F1-Score:** {classification_results['f1_mean']:.4f} ± {classification_results['f1_std']:.4f}",
        "",
        "### Per-fold Results",
        "",
        "| Fold | Accuracy | Macro F1 |",
        "|------|----------|----------|",
    ])
    
    for idx, (acc, f1) in enumerate(zip(classification_results['scores']['accuracy'], classification_results['scores']['f1'])):
        report_lines.append(f"| {idx + 1} | {acc:.4f} | {f1:.4f} |")
    
    report_lines.extend([
        "",
        "### Top Feature Importances (Random Forest)",
        "",
        "| Feature | Importance |",
        "|---------|------------|",
    ])
    
    top_features = classification_results['feature_importance'].head(10)
    for _, row in top_features.iterrows():
        report_lines.append(f"| {row['feature']} | {row['importance']:.4f} |")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Error Analysis",
        "",
        "### Regression Error Analysis",
        "",
        "The Ridge regression model shows the following feature contributions:",
        "",
    ])
    
    # Add top contributing features
    top_reg_features = regression_results['feature_importance'].head(5)
    report_lines.append("Top 5 features contributing to regression predictions:")
    for idx, (_, row) in enumerate(top_reg_features.iterrows(), 1):
        report_lines.append(f"{idx}. **{row['feature']}**: {row['importance_mean']:.4f} ± {row['importance_std']:.4f}")
    
    report_lines.extend([
        "",
        "### Classification Error Analysis",
        "",
        "The Random Forest classifier shows the following feature contributions:",
        "",
    ])
    
    top_clf_features = classification_results['feature_importance'].head(5)
    report_lines.append("Top 5 features contributing to classification predictions:")
    for idx, (_, row) in enumerate(top_clf_features.iterrows(), 1):
        report_lines.append(f"{idx}. **{row['feature']}**: {row['importance']:.4f}")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Privacy Note",
        "",
        "**✓ Confirmed:** No plaintext password fields were used in this analysis.",
        "",
        "- All sensitive columns (including `password` and any columns containing 'Please enter') were dropped during feature extraction.",
        "- Only gaze/event features and the `passwordType` label (strong/weak) were used.",
        "- No actual password strings or typed content were accessed or stored.",
    ])
    
    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Report written to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Train baseline model to predict password strength from gaze features'
    )
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Input features CSV file path (e.g., data/processed/trials_features.csv)'
    )
    parser.add_argument(
        '--report',
        type=str,
        required=True,
        help='Output report markdown file path (e.g., outputs/reports/baseline.md)'
    )
    
    args = parser.parse_args()
    
    data_path = Path(args.data)
    report_path = Path(args.report)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    logger.info(f"Loading features from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} trials")
    
    # Prepare features and labels
    X, y, groups = prepare_features_and_labels(df)
    logger.info(f"Features: {len(X.columns)}, Labels: {y.nunique()} unique values")
    
    # Train regression model
    logger.info("Training regression model...")
    regression_results = train_regression_model(X, y, groups)
    
    # Train classification model
    logger.info("Training classification model...")
    classification_results = train_classification_model(X, y, groups)
    
    # Generate report
    logger.info("Generating report...")
    generate_report(df, regression_results, classification_results, report_path)
    
    print("\n" + "="*80)
    print("BASELINE MODEL TRAINING SUMMARY")
    print("="*80)
    print(f"\nRegression - MAE: {regression_results['mae_mean']:.4f} ± {regression_results['mae_std']:.4f}")
    print(f"Regression - R²: {regression_results['r2_mean']:.4f} ± {regression_results['r2_std']:.4f}")
    print(f"\nClassification - Accuracy: {classification_results['accuracy_mean']:.4f} ± {classification_results['accuracy_std']:.4f}")
    print(f"Classification - Macro F1: {classification_results['f1_mean']:.4f} ± {classification_results['f1_std']:.4f}")
    print(f"\nReport written to: {report_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

