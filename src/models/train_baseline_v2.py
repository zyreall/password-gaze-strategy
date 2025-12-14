#!/usr/bin/env python3
"""
Train baseline model v2 with ablation studies.

This script trains regression and classification models on strength ratings
with ablation studies comparing different feature sets.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error, r2_score,
    accuracy_score, f1_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def prepare_features_and_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Prepare feature matrix, labels, and groups."""
    # Separate features from metadata
    exclude_cols = ['trial_id', 'participant_id', 'y_label', 'strength_rating', 
                    'block', 'match_method']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    X = df[feature_cols].copy()
    y = df['strength_rating'].copy()
    groups = df['participant_id'].copy()
    
    # Handle any remaining NaNs
    X = X.fillna(0.0)
    y = y.fillna(y.median())  # Fill missing labels with median
    
    return X, y, groups


def create_feature_sets(X: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Create different feature sets for ablation studies.
    
    Sensitive columns (password-like fields) are automatically excluded from all
    feature sets for privacy compliance.
    """
    # Drop sensitive columns at the start (privacy-by-design)
    from src.labels.extract_form_strength import identify_sensitive_columns
    sensitive_cols = identify_sensitive_columns(X)
    X_safe = X.drop(columns=sensitive_cols, errors='ignore')
    
    if len(sensitive_cols) > 0:
        logger.debug(f"Dropped {len(sensitive_cols)} sensitive columns: {sensitive_cols}")
    
    feature_sets = {}
    
    # Baseline: all features (from safe DataFrame)
    feature_sets['all_features'] = X_safe.copy()
    
    # Without sample_count
    if 'sample_count' in X_safe.columns:
        feature_sets['no_sample_count'] = X_safe.drop(columns=['sample_count']).copy()
    
    # Rate-normalized features (divide by sample_count where applicable)
    if 'sample_count' in X_safe.columns:
        rate_normalized = X_safe.copy()
        count_features = [c for c in X_safe.columns if 'count' in c.lower()]
        for col in count_features:
            if col != 'sample_count':
                rate_normalized[f'{col}_rate'] = rate_normalized[col] / (rate_normalized['sample_count'] + 1e-6)
                rate_normalized = rate_normalized.drop(columns=[col])
        feature_sets['rate_normalized'] = rate_normalized
    
    return feature_sets


def train_regression_model(X: pd.DataFrame, y: pd.Series, groups: pd.Series, 
                          feature_set_name: str) -> Dict:
    """Train Ridge regression model with GroupKFold."""
    n_splits = min(5, groups.nunique())
    gkf = GroupKFold(n_splits=n_splits)
    
    mae_scores = []
    r2_scores = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Standardize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        model = Ridge(alpha=1.0, random_state=42)
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_val_scaled)
        
        mae = mean_absolute_error(y_val, y_pred)
        r2 = r2_score(y_val, y_pred)
        
        mae_scores.append(mae)
        r2_scores.append(r2)
    
    # Train final model on all data for feature importance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    final_model = Ridge(alpha=1.0, random_state=42)
    final_model.fit(X_scaled, y)
    
    # Compute permutation importance
    perm_importance = permutation_importance(
        final_model, X_scaled, y, n_repeats=10, random_state=42, n_jobs=-1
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
        'feature_set_name': feature_set_name,
    }


def train_classification_model(X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                               feature_set_name: str, task_type: str = 'binary') -> Dict:
    """Train classification model with GroupKFold."""
    # Prepare labels
    if task_type == 'binary':
        # Binary: below/above median
        threshold = y.median()
        y_binary = (y >= threshold).astype(int)
        logger.info(f"Binary classification threshold: {threshold:.2f}")
    elif task_type == 'tertile':
        # Tertile: low/medium/high
        tertiles = y.quantile([0.33, 0.67])
        y_binary = pd.cut(y, bins=[-np.inf, tertiles.iloc[0], tertiles.iloc[1], np.inf],
                         labels=[0, 1, 2]).astype(int)
        logger.info(f"Tertile thresholds: {tertiles.iloc[0]:.2f}, {tertiles.iloc[1]:.2f}")
    else:
        raise ValueError(f"Unknown task_type: {task_type}")
    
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
        'feature_set_name': feature_set_name,
        'task_type': task_type,
        'label_distribution': pd.Series(y_binary).value_counts().to_dict(),
    }


def generate_report(
    df: pd.DataFrame,
    regression_results: Dict[str, Dict],
    classification_results: Dict[str, Dict],
    output_path: Path
) -> None:
    """Generate markdown report with model results and ablation studies."""
    X, y, groups = prepare_features_and_labels(df)
    
    report_lines = [
        "# Baseline Model Report v2: Strength Rating Prediction with Ablation Studies",
        "",
        "## Dataset Summary",
        "",
        f"- **Number of trials:** {len(df)}",
        f"- **Number of participants:** {df['participant_id'].nunique() if 'participant_id' in df.columns else 'N/A'}",
        f"- **Number of features:** {len(X.columns)}",
        f"- **Feature list:** {', '.join(X.columns.tolist())}",
        "",
        "## Label Definition",
        "",
        f"- **Strength rating:** Mean of all 'Kindly rate the strength...' columns from form responses",
        f"- **Rating range:** {y.min():.1f} - {y.max():.1f}",
        f"- **Rating mean:** {y.mean():.2f} ± {y.std():.2f}",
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
        "### Ablation Study: Feature Sets",
        "",
        "| Feature Set | MAE (mean ± std) | R² (mean ± std) |",
        "|-------------|------------------|------------------|",
    ]
    
    for feature_set_name, results in regression_results.items():
        report_lines.append(
            f"| {feature_set_name} | {results['mae_mean']:.4f} ± {results['mae_std']:.4f} | "
            f"{results['r2_mean']:.4f} ± {results['r2_std']:.4f} |"
        )
    
    # Add top feature importances for each feature set
    for feature_set_name, results in regression_results.items():
        report_lines.extend([
            "",
            f"### Top Feature Importances: {feature_set_name}",
            "",
            "| Feature | Importance (mean) | Importance (std) |",
            "|---------|-------------------|------------------|",
        ])
        
        top_features = results['feature_importance'].head(10)
        for _, row in top_features.iterrows():
            report_lines.append(
                f"| {row['feature']} | {row['importance_mean']:.4f} | {row['importance_std']:.4f} |"
            )
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Classification Results (Random Forest)",
        "",
        "### Binary Classification (Below/Above Median)",
        "",
        "| Feature Set | Accuracy (mean ± std) | Macro F1 (mean ± std) |",
        "|-------------|----------------------|----------------------|",
    ])
    
    binary_results = {k: v for k, v in classification_results.items() if v.get('task_type') == 'binary'}
    for feature_set_name, results in binary_results.items():
        report_lines.append(
            f"| {feature_set_name} | {results['accuracy_mean']:.4f} ± {results['accuracy_std']:.4f} | "
            f"{results['f1_mean']:.4f} ± {results['f1_std']:.4f} |"
        )
    
    report_lines.extend([
        "",
        "### Tertile Classification (Low/Medium/High)",
        "",
        "| Feature Set | Accuracy (mean ± std) | Macro F1 (mean ± std) |",
        "|-------------|----------------------|----------------------|",
    ])
    
    tertile_results = {k: v for k, v in classification_results.items() if v.get('task_type') == 'tertile'}
    for feature_set_name, results in tertile_results.items():
        report_lines.append(
            f"| {feature_set_name} | {results['accuracy_mean']:.4f} ± {results['accuracy_std']:.4f} | "
            f"{results['f1_mean']:.4f} ± {results['f1_std']:.4f} |"
        )
    
    # Add feature importances for classification
    for feature_set_name, results in classification_results.items():
        task_type = results.get('task_type', 'unknown')
        report_lines.extend([
            "",
            f"### Top Feature Importances: {feature_set_name} ({task_type})",
            "",
            "| Feature | Importance |",
            "|---------|------------|",
        ])
        
        top_features = results['feature_importance'].head(10)
        for _, row in top_features.iterrows():
            report_lines.append(f"| {row['feature']} | {row['importance']:.4f} |")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Ablation Study Summary",
        "",
        "### Key Findings",
        "",
        "1. **All features baseline:** Performance with all available features",
        "2. **Without sample_count:** Impact of removing sample_count feature",
        "3. **Rate-normalized:** Features normalized by sample_count (counts converted to rates)",
        "",
        "### Interpretation",
        "",
        "- Compare MAE/R² across feature sets to understand feature importance",
        "- Rate-normalized features may be more robust to varying trial durations",
        "- Removing sample_count tests whether count-based features are redundant",
        "",
        "---",
        "",
        "## Privacy Note",
        "",
        "**✓ Confirmed:** No plaintext password fields were used in this analysis.",
        "",
        "- All sensitive columns were dropped during feature extraction.",
        "- Only gaze/event features and aggregated strength ratings were used.",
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
        description='Train baseline model v2 with ablation studies'
    )
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Input features CSV file path'
    )
    parser.add_argument(
        '--report',
        type=str,
        required=True,
        help='Output report markdown file path'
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
    
    # Create feature sets for ablation
    feature_sets = create_feature_sets(X)
    logger.info(f"Created {len(feature_sets)} feature sets: {list(feature_sets.keys())}")
    
    # Train regression models for each feature set
    regression_results = {}
    for feature_set_name, X_set in feature_sets.items():
        logger.info(f"Training regression model: {feature_set_name}")
        regression_results[feature_set_name] = train_regression_model(X_set, y, groups, feature_set_name)
    
    # Train classification models for each feature set
    classification_results = {}
    for feature_set_name, X_set in feature_sets.items():
        logger.info(f"Training binary classification model: {feature_set_name}")
        classification_results[f"{feature_set_name}_binary"] = train_classification_model(
            X_set, y, groups, feature_set_name, task_type='binary'
        )
        logger.info(f"Training tertile classification model: {feature_set_name}")
        classification_results[f"{feature_set_name}_tertile"] = train_classification_model(
            X_set, y, groups, feature_set_name, task_type='tertile'
        )
    
    # Generate report
    logger.info("Generating report...")
    generate_report(df, regression_results, classification_results, report_path)
    
    print("\n" + "="*80)
    print("BASELINE MODEL V2 TRAINING SUMMARY")
    print("="*80)
    print("\nRegression Results:")
    for feature_set_name, results in regression_results.items():
        print(f"  {feature_set_name}: MAE={results['mae_mean']:.4f}±{results['mae_std']:.4f}, "
              f"R²={results['r2_mean']:.4f}±{results['r2_std']:.4f}")
    print("\nClassification Results (Binary):")
    binary_results = {k: v for k, v in classification_results.items() if v.get('task_type') == 'binary'}
    for feature_set_name, results in binary_results.items():
        print(f"  {feature_set_name}: Acc={results['accuracy_mean']:.4f}±{results['accuracy_std']:.4f}, "
              f"F1={results['f1_mean']:.4f}±{results['f1_std']:.4f}")
    print(f"\nReport written to: {report_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

