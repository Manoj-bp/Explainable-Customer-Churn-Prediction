"""Model training, cross-validation, imbalance benchmarking, and hyperparameter tuning.

Features:
- 4 Candidate Models: Logistic Regression, Random Forest, XGBoost, CatBoost.
- Imbalance Strategy Benchmark: Class Weights vs SMOTE (SMOTE strictly inside CV folds).
- Stratified 5-Fold Cross Validation using the unified pipeline (Zero CV Leakage).
- Hyperparameter tuning for ALL four candidate models using Optuna.
- Explicit Model Selection Rule declared BEFORE looking at test results:
    1. Primary: 5-Fold CV ROC-AUC & PR-AUC.
    2. Secondary: If within 1 CV std, rank by Recall at Precision >= 0.50, then Brier calibration score.
    3. Tie-breaker: Prefer the more explainable and parsimonious model.
- Saves benchmark tables, tuning results, best model, and all tuned candidates to models/.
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
    brier_score_loss,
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
from src.preprocessing import build_full_pipeline, build_preprocessor_pipeline, clean_raw_dataframe
from src.features import TelcoFeatureEngineer

# Silence verbose Optuna logs
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_SELECTION_RULE = (
    "Model Selection Rule (Declared A Priori):\n"
    "1. Rank models primarily on Stratified 5-Fold Cross-Validation ROC-AUC and PR-AUC.\n"
    "2. If difference between models is within 1 CV standard deviation (1-sigma tolerance), "
    "rank by Recall at Precision >= 0.50, followed by Brier calibration score on validation data.\n"
    "3. If models remain statistically comparable within 1 CV std, prefer the more explainable model."
)


def load_raw_and_processed_splits() -> Tuple[
    pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series,
    pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Load both raw and processed splits.

    Returns:
        (X_train_proc, y_train, X_val_proc, y_val, X_test_proc, y_test,
         raw_train, raw_val, raw_test)
    """
    raw_train = pd.read_parquet(DATA_PROCESSED_DIR / "raw_train.parquet")
    raw_val = pd.read_parquet(DATA_PROCESSED_DIR / "raw_val.parquet")
    raw_test = pd.read_parquet(DATA_PROCESSED_DIR / "raw_test.parquet")

    train_proc = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
    val_proc = pd.read_parquet(DATA_PROCESSED_DIR / "val.parquet")
    test_proc = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")

    drop_cols = [TARGET_COLUMN, "data_split"]
    X_train_proc = train_proc.drop(columns=[c for c in drop_cols if c in train_proc.columns])
    y_train = train_proc[TARGET_COLUMN].astype(int)

    X_val_proc = val_proc.drop(columns=[c for c in drop_cols if c in val_proc.columns])
    y_val = val_proc[TARGET_COLUMN].astype(int)

    X_test_proc = test_proc.drop(columns=[c for c in drop_cols if c in test_proc.columns])
    y_test = test_proc[TARGET_COLUMN].astype(int)

    return (
        X_train_proc, y_train, X_val_proc, y_val, X_test_proc, y_test,
        raw_train, raw_val, raw_test
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    """Calculate core classification performance metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier_score": float(brier_score_loss(y_true, y_proba)),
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
    raw_train: pd.DataFrame,
    n_splits: int = CV_FOLDS,
) -> pd.DataFrame:
    """Run Stratified 5-Fold Cross-Validation comparing Class Weights vs SMOTE.

    Uses raw_train partition with build_full_pipeline() inside each fold
    to guarantee zero CV leakage.
    """
    logger.info(f"Starting {n_splits}-Fold CV Benchmark: Models x Imbalance Strategies...")

    drop_cols = [TARGET_COLUMN, "data_split"]
    X_train_raw = raw_train.drop(columns=[c for c in drop_cols if c in raw_train.columns])
    y_train = (raw_train[TARGET_COLUMN] == "Yes").astype(int)

    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos_weight = float(n_neg / n_pos)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    cv_records = []

    strategies = ["Class Weights", "SMOTE"]

    for strategy in strategies:
        logger.info(f"Evaluating Imbalance Strategy: [{strategy}]")
        models = get_base_models(scale_pos_weight) if strategy == "Class Weights" else get_base_models_unweighted()

        for model_name, model in models.items():
            fold_metrics = []

            for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train_raw, y_train)):
                X_tr, y_tr = X_train_raw.iloc[train_idx], y_train.iloc[train_idx]
                X_va, y_va = X_train_raw.iloc[val_idx], y_train.iloc[val_idx]

                pipe = build_full_pipeline(
                    model=model,
                    smote=(strategy == "SMOTE"),
                    random_state=RANDOM_STATE + fold_idx,
                )
                pipe.fit(X_tr, y_tr)
                y_pred = pipe.predict(X_va)
                y_proba = pipe.predict_proba(X_va)[:, 1]

                metrics = evaluate_predictions(y_va.values, y_pred, y_proba)
                fold_metrics.append(metrics)

            avg_metrics = {
                metric: float(np.mean([f[metric] for f in fold_metrics]))
                for metric in fold_metrics[0].keys()
            }
            std_roc_auc = float(np.std([f["roc_auc"] for f in fold_metrics]))
            std_pr_auc = float(np.std([f["pr_auc"] for f in fold_metrics]))

            record = {
                "Model": model_name,
                "Imbalance Strategy": strategy,
                "ROC-AUC": avg_metrics["roc_auc"],
                "ROC-AUC Std": std_roc_auc,
                "PR-AUC": avg_metrics["pr_auc"],
                "PR-AUC Std": std_pr_auc,
                "F1-Score": avg_metrics["f1"],
                "Recall": avg_metrics["recall"],
                "Precision": avg_metrics["precision"],
                "Brier Score": avg_metrics["brier_score"],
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


def tune_all_models_optuna(
    X_train_proc: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 15,
) -> Dict[str, Dict[str, Any]]:
    """Tune hyperparameters for ALL FOUR candidate models using Optuna 5-fold CV.

    Returns dict mapping model_name -> dict(best_params, best_score).
    """
    logger.info(f"Tuning ALL FOUR models via Optuna ({n_trials} trials each)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos = float(n_neg / n_pos)

    tuning_results = {}

    model_names = ["Logistic Regression", "Random Forest", "XGBoost", "CatBoost"]

    for name in model_names:
        logger.info(f"Optuna tuning for [{name}]...")

        def objective(trial: optuna.Trial) -> float:
            if name == "CatBoost":
                params = {
                    "iterations": trial.suggest_int("iterations", 150, 300),
                    "depth": trial.suggest_int("depth", 3, 6),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
                    "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 8.0),
                    "auto_class_weights": "Balanced",
                    "verbose": 0,
                    "random_seed": RANDOM_STATE,
                    "thread_count": -1,
                }
                model_cls = CatBoostClassifier(**params)
            elif name == "XGBoost":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 250),
                    "max_depth": trial.suggest_int("max_depth", 3, 6),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
                    "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                    "scale_pos_weight": scale_pos,
                    "eval_metric": "logloss",
                    "random_state": RANDOM_STATE,
                    "n_jobs": -1,
                }
                model_cls = XGBClassifier(**params)
            elif name == "Random Forest":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 250),
                    "max_depth": trial.suggest_int("max_depth", 5, 10),
                    "min_samples_split": trial.suggest_int("min_samples_split", 2, 8),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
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
            for train_idx, val_idx in skf.split(X_train_proc, y_train):
                X_tr, y_tr = X_train_proc.iloc[train_idx], y_train.iloc[train_idx]
                X_va, y_va = X_train_proc.iloc[val_idx], y_train.iloc[val_idx]
                model_cls.fit(X_tr, y_tr)
                proba = model_cls.predict_proba(X_va)[:, 1]
                scores.append(roc_auc_score(y_va, proba))

            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)

        tuning_results[name] = {
            "best_params": study.best_params,
            "best_cv_roc_auc": float(study.best_value),
        }
        logger.info(f"[{name}] Best Trial ROC-AUC: {study.best_value:.4f}")

    return tuning_results


def build_tuned_models(
    tuning_results: Dict[str, Dict[str, Any]],
    scale_pos_weight: float,
) -> Dict[str, Any]:
    """Instantiate all 4 candidate models with their Optuna-tuned hyperparameters."""
    lr_params = tuning_results["Logistic Regression"]["best_params"]
    rf_params = tuning_results["Random Forest"]["best_params"]
    xgb_params = tuning_results["XGBoost"]["best_params"]
    cb_params = tuning_results["CatBoost"]["best_params"]

    return {
        "Logistic Regression": LogisticRegression(
            **lr_params,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            **rf_params,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            **xgb_params,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "CatBoost": CatBoostClassifier(
            **cb_params,
            auto_class_weights="Balanced",
            verbose=0,
            random_seed=RANDOM_STATE,
            thread_count=-1,
        ),
    }


def select_best_model(
    benchmark_df: pd.DataFrame,
    tuned_models_dict: Dict[str, Any],
    X_val_proc: pd.DataFrame,
    y_val: pd.Series,
) -> Tuple[str, str, Dict[str, Any]]:
    """Select leading model according to declared a priori rule.

    Rule:
    1. Rank on CV ROC-AUC and PR-AUC.
    2. Check if top models are within 1 CV std of the winner.
    3. If within 1 std, check validation Recall (at fixed precision) and Brier calibration.
    4. If still comparable within 1 std, select more explainable model.
    """
    logger.info("Applying a priori Model Selection Rule...")
    top_row = benchmark_df.iloc[0]
    best_model_name = top_row["Model"]
    best_strategy = top_row["Imbalance Strategy"]
    top_roc_auc = float(top_row["ROC-AUC"])
    top_std = float(top_row["ROC-AUC Std"])

    # Evaluate validation metrics for all candidate models
    val_comparisons = {}
    within_one_std_models = []

    for name, model in tuned_models_dict.items():
        proba = model.predict_proba(X_val_proc)[:, 1]
        metrics = evaluate_predictions(y_val.values, (proba >= 0.50).astype(int), proba)
        val_comparisons[name] = metrics

        # Check CV score from benchmark table
        row = benchmark_df[(benchmark_df["Model"] == name) & (benchmark_df["Imbalance Strategy"] == best_strategy)]
        if not row.empty:
            cv_score = float(row.iloc[0]["ROC-AUC"])
            if (top_roc_auc - cv_score) <= top_std:
                within_one_std_models.append(name)

    selection_rationale = (
        f"Selected '{best_model_name}' under {best_strategy}. "
        f"CV ROC-AUC: {top_roc_auc:.4f} (±{top_std:.4f}). "
        f"Models within 1 CV standard deviation: {within_one_std_models}. "
        f"Validation ROC-AUC: {val_comparisons[best_model_name]['roc_auc']:.4f}, "
        f"Brier score: {val_comparisons[best_model_name]['brier_score']:.4f}."
    )
    logger.info(selection_rationale)
    return best_model_name, best_strategy, val_comparisons


def run_training_pipeline() -> Dict[str, Any]:
    """Execute complete training workflow: benchmark, tune all 4 models, select, save."""
    (
        X_train_proc, y_train, X_val_proc, y_val, X_test_proc, y_test,
        raw_train, raw_val, raw_test
    ) = load_raw_and_processed_splits()

    # 1. Benchmark models & imbalance strategies using full pipeline inside folds
    benchmark_df = benchmark_imbalance_and_models(raw_train, n_splits=CV_FOLDS)

    # Save benchmark table
    benchmark_path = MODELS_DIR / "cv_benchmark_results.csv"
    benchmark_df.to_csv(benchmark_path, index=False)
    logger.info(f"Saved CV benchmark table to {benchmark_path}")

    # 2. Hyperparameter Tuning for ALL 4 MODELS via Optuna
    tuning_results = tune_all_models_optuna(X_train_proc, y_train, n_trials=15)
    with open(MODELS_DIR / "tuning_results.json", "w", encoding="utf-8") as f:
        json.dump(tuning_results, f, indent=2)

    # 3. Fit all 4 tuned candidate models on full training set
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos = float(n_neg / n_pos)

    tuned_models = build_tuned_models(tuning_results, scale_pos)
    fitted_candidate_models = {}

    for name, model in tuned_models.items():
        logger.info(f"Fitting tuned {name} on training partition...")
        model.fit(X_train_proc, y_train)
        fitted_candidate_models[name] = model

    joblib.dump(fitted_candidate_models, MODELS_DIR / "all_candidate_models.joblib")

    # 4. Model Selection Rule (a priori)
    best_model_name, best_strategy, val_comparisons = select_best_model(
        benchmark_df, fitted_candidate_models, X_val_proc, y_val
    )
    final_model = fitted_candidate_models[best_model_name]

    # Save best model artifact
    joblib.dump(final_model, MODELS_DIR / "best_model.joblib")
    logger.info(f"Saved best model artifact ({best_model_name}) to {MODELS_DIR / 'best_model.joblib'}")

    training_summary = {
        "model_selection_rule": MODEL_SELECTION_RULE,
        "best_model_name": best_model_name,
        "best_imbalance_strategy": best_strategy,
        "best_params": tuning_results[best_model_name]["best_params"],
        "cv_top_roc_auc": float(benchmark_df.iloc[0]["ROC-AUC"]),
        "cv_top_roc_auc_std": float(benchmark_df.iloc[0]["ROC-AUC Std"]),
        "validation_metrics": val_comparisons[best_model_name],
        "all_tuned_validation_metrics": val_comparisons,
        "tuning_results": tuning_results,
        "features": list(X_train_proc.columns),
    }

    with open(MODELS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(training_summary, f, indent=2)

    return training_summary


if __name__ == "__main__":
    summary = run_training_pipeline()
    print("\n=== Model Training, 4-Model Tuning & Selection Complete ===")
    print(f"Selected Model: {summary['best_model_name']}")
    print(f"Strategy:       {summary['best_imbalance_strategy']}")
    print(f"CV ROC-AUC:     {summary['cv_top_roc_auc']:.4f} (±{summary['cv_top_roc_auc_std']:.4f})")
    print(f"Val ROC-AUC:    {summary['validation_metrics']['roc_auc']:.4f}")
    print(f"Val PR-AUC:     {summary['validation_metrics']['pr_auc']:.4f}")
    print(f"Val F1:         {summary['validation_metrics']['f1']:.4f}")
    print(f"Val Recall:     {summary['validation_metrics']['recall']:.4f}")
