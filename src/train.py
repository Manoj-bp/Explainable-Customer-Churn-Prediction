"""Model training, cross-validation, imbalance benchmarking, and hyperparameter tuning.

Features:
- 4 Candidate Models: Logistic Regression, Random Forest, XGBoost, CatBoost.
- Imbalance Strategy Benchmark: Class Weights vs SMOTE (SMOTE strictly inside CV folds).
- Stratified 5-Fold Cross Validation.
- Metrics tracked: ROC-AUC, PR-AUC, F1, Recall, Precision, Accuracy.
- Hyperparameter tuning using Optuna.
- Serializes best model and CV comparison results to models/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.config import (
    CV_FOLDS,
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    logger,
)

# Silence verbose Optuna logs
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_processed_splits() -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load preprocessed parquet splits from data/processed/."""
    train_df = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
    val_df = pd.read_parquet(DATA_PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")

    X_train = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN].astype(int)

    X_val = val_df.drop(columns=[TARGET_COLUMN])
    y_val = val_df[TARGET_COLUMN].astype(int)

    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN].astype(int)

    return X_train, y_train, X_val, y_val, X_test, y_test


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    """Calculate core classification performance metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def get_base_models(scale_pos_weight: float) -> Dict[str, Any]:
    """Instantiate the 4 candidate models with class weighting."""
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=200,
            depth=5,
            learning_rate=0.05,
            auto_class_weights="Balanced",
            verbose=0,
            random_seed=RANDOM_STATE,
            thread_count=-1,
        ),
    }


def get_base_models_unweighted() -> Dict[str, Any]:
    """Instantiate base models without internal weighting (for use with SMOTE)."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=200,
            depth=5,
            learning_rate=0.05,
            verbose=0,
            random_seed=RANDOM_STATE,
            thread_count=-1,
        ),
    }


def benchmark_imbalance_and_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = CV_FOLDS,
) -> pd.DataFrame:
    """Run Stratified 5-Fold Cross-Validation comparing Class Weights vs SMOTE.

    SMOTE is wrapped strictly inside each CV fold via imblearn Pipeline.
    """
    logger.info(f"Starting {n_splits}-Fold CV Benchmark: Models x Imbalance Strategies...")

    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos_weight = float(n_neg / n_pos)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    cv_records = []

    strategies = ["Class Weights", "SMOTE"]

    for strategy in strategies:
        logger.info(f"Evaluating Imbalance Strategy: [{strategy}]")

        if strategy == "Class Weights":
            models = get_base_models(scale_pos_weight)
        else:
            models = get_base_models_unweighted()

        for model_name, model in models.items():
            fold_metrics = []

            for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
                X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
                X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]

                if strategy == "SMOTE":
                    # SMOTE applied strictly to X_tr, y_tr inside the fold
                    pipe = ImbPipeline(
                        steps=[
                            ("smote", SMOTE(random_state=RANDOM_STATE + fold_idx)),
                            ("model", model),
                        ]
                    )
                    pipe.fit(X_tr, y_tr)
                    y_pred = pipe.predict(X_va)
                    y_proba = pipe.predict_proba(X_va)[:, 1]
                else:
                    model.fit(X_tr, y_tr)
                    y_pred = model.predict(X_va)
                    y_proba = model.predict_proba(X_va)[:, 1]

                metrics = evaluate_predictions(y_va.values, y_pred, y_proba)
                fold_metrics.append(metrics)

            # Average metrics across all folds
            avg_metrics = {
                metric: float(np.mean([f[metric] for f in fold_metrics]))
                for metric in fold_metrics[0].keys()
            }
            std_roc_auc = float(np.std([f["roc_auc"] for f in fold_metrics]))

            record = {
                "Model": model_name,
                "Imbalance Strategy": strategy,
                "ROC-AUC": avg_metrics["roc_auc"],
                "ROC-AUC Std": std_roc_auc,
                "PR-AUC": avg_metrics["pr_auc"],
                "F1-Score": avg_metrics["f1"],
                "Recall": avg_metrics["recall"],
                "Precision": avg_metrics["precision"],
                "Accuracy": avg_metrics["accuracy"],
            }
            cv_records.append(record)
            logger.info(
                f"  [{model_name} | {strategy}] -> "
                f"ROC-AUC: {record['ROC-AUC']:.4f} (±{std_roc_auc:.4f}), "
                f"PR-AUC: {record['PR-AUC']:.4f}, "
                f"F1: {record['F1-Score']:.4f}, "
                f"Recall: {record['Recall']:.4f}"
            )

    benchmark_df = pd.DataFrame(cv_records).sort_values(by="ROC-AUC", ascending=False)
    return benchmark_df


def tune_best_model_optuna(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    best_model_name: str,
    n_trials: int = 25,
) -> Dict[str, Any]:
    """Tune hyperparameters for the leading model using Optuna with 5-fold CV."""
    logger.info(f"Tuning {best_model_name} hyperparameters via Optuna ({n_trials} trials)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos = float(n_neg / n_pos)

    def objective(trial: optuna.Trial) -> float:
        if best_model_name == "CatBoost":
            params = {
                "iterations": trial.suggest_int("iterations", 150, 350),
                "depth": trial.suggest_int("depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
                "auto_class_weights": "Balanced",
                "verbose": 0,
                "random_seed": RANDOM_STATE,
                "thread_count": -1,
            }
            model_cls = CatBoostClassifier(**params)
        elif best_model_name == "XGBoost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 300),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "scale_pos_weight": scale_pos,
                "eval_metric": "logloss",
                "random_state": RANDOM_STATE,
                "n_jobs": -1,
            }
            model_cls = XGBClassifier(**params)
        elif best_model_name == "Random Forest":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 300),
                "max_depth": trial.suggest_int("max_depth", 4, 12),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
                "class_weight": "balanced",
                "random_state": RANDOM_STATE,
                "n_jobs": -1,
            }
            model_cls = RandomForestClassifier(**params)
        else:  # Logistic Regression
            params = {
                "C": trial.suggest_float("C", 0.01, 10.0, log=True),
                "penalty": "l2",
                "class_weight": "balanced",
                "max_iter": 1000,
                "random_state": RANDOM_STATE,
            }
            model_cls = LogisticRegression(**params)

        scores = []
        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
            X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]
            model_cls.fit(X_tr, y_tr)
            proba = model_cls.predict_proba(X_va)[:, 1]
            scores.append(roc_auc_score(y_va, proba))

        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    logger.info(f"Optuna Best Trial Score (ROC-AUC): {study.best_value:.4f}")
    logger.info(f"Optuna Best Hyperparameters: {study.best_params}")
    return study.best_params


def run_training_pipeline() -> Dict[str, Any]:
    """Execute complete training workflow: benchmark, tuning, final model fitting & saving."""
    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_splits()

    # 1. Benchmark models & imbalance strategies
    benchmark_df = benchmark_imbalance_and_models(X_train, y_train, n_splits=CV_FOLDS)

    # Save benchmark table
    benchmark_path = MODELS_DIR / "cv_benchmark_results.csv"
    benchmark_df.to_csv(benchmark_path, index=False)
    logger.info(f"Saved CV benchmark table to {benchmark_path}")

    # Identify top model
    top_row = benchmark_df.iloc[0]
    best_model_name = top_row["Model"]
    best_strategy = top_row["Imbalance Strategy"]
    logger.info(f"Selected Top Model: {best_model_name} with {best_strategy} (CV ROC-AUC: {top_row['ROC-AUC']:.4f})")

    # 2. Hyperparameter Tuning on top model
    best_params = tune_best_model_optuna(X_train, y_train, best_model_name, n_trials=20)

    # 3. Fit final tuned model on full training set
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos = float(n_neg / n_pos)

    if best_model_name == "CatBoost":
        final_model = CatBoostClassifier(
            **best_params,
            auto_class_weights="Balanced",
            verbose=0,
            random_seed=RANDOM_STATE,
            thread_count=-1,
        )
    elif best_model_name == "XGBoost":
        final_model = XGBClassifier(
            **best_params,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif best_model_name == "Random Forest":
        final_model = RandomForestClassifier(
            **best_params,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        final_model = LogisticRegression(
            **best_params,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )

    logger.info("Fitting final tuned model on full training partition...")
    final_model.fit(X_train, y_train)

    # Evaluate on validation partition
    y_val_pred = final_model.predict(X_val)
    y_val_proba = final_model.predict_proba(X_val)[:, 1]
    val_metrics = evaluate_predictions(y_val.values, y_val_pred, y_val_proba)

    logger.info(
        f"Validation Set Performance: ROC-AUC={val_metrics['roc_auc']:.4f}, "
        f"PR-AUC={val_metrics['pr_auc']:.4f}, F1={val_metrics['f1']:.4f}, "
        f"Recall={val_metrics['recall']:.4f}"
    )

    # Save model and metadata
    model_save_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(final_model, model_save_path)
    logger.info(f"Saved best model artifact to {model_save_path}")

    # Also fit and save candidate models for comparison plots in evaluate.py
    candidate_models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE).fit(X_train, y_train),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1).fit(X_train, y_train),
        "XGBoost": XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, scale_pos_weight=scale_pos, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1).fit(X_train, y_train),
        "CatBoost": final_model if best_model_name == "CatBoost" else CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05, auto_class_weights="Balanced", verbose=0, random_seed=RANDOM_STATE, thread_count=-1).fit(X_train, y_train),
    }
    joblib.dump(candidate_models, MODELS_DIR / "all_candidate_models.joblib")

    training_summary = {
        "best_model_name": best_model_name,
        "best_imbalance_strategy": best_strategy,
        "best_params": best_params,
        "cv_top_roc_auc": float(top_row["ROC-AUC"]),
        "val_metrics": val_metrics,
        "features": list(X_train.columns),
    }

    with open(MODELS_DIR / "training_summary.json", "w") as f:
        json.dump(training_summary, f, indent=2)

    return training_summary


if __name__ == "__main__":
    summary = run_training_pipeline()
    print("\n=== Model Training & Benchmark Complete ===")
    print(f"Leading Model: {summary['best_model_name']}")
    print(f"Strategy:      {summary['best_imbalance_strategy']}")
    print(f"CV ROC-AUC:    {summary['cv_top_roc_auc']:.4f}")
    print(f"Val ROC-AUC:   {summary['val_metrics']['roc_auc']:.4f}")
    print(f"Val PR-AUC:    {summary['val_metrics']['pr_auc']:.4f}")
    print(f"Val F1:        {summary['val_metrics']['f1']:.4f}")
    print(f"Val Recall:    {summary['val_metrics']['recall']:.4f}")

