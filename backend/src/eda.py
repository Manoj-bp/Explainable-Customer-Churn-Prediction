"""Exploratory Data Analysis (EDA) module for Telco Customer Churn.

Generates statistical insights and exports publication-ready visualizations
to reports/figures/.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, TARGET_COLUMN, logger
from src.data_loader import load_raw_data

# Set styling
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update(
    {
        "figure.autolayout": True,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }
)

CHURN_PALETTE = {"No": "#2b5c8f", "Yes": "#d95f02"}


def run_eda(save_plots: bool = True) -> dict:
    """Execute complete EDA workflow and save all plots.

    Args:
        save_plots: If True, saves all generated figures to reports/figures/.

    Returns:
        Dictionary containing EDA summary statistics.
    """
    logger.info("Starting Exploratory Data Analysis...")
    df = load_raw_data()

    # 1. Inspect quirks: TotalCharges blanks & SeniorCitizen
    blank_total_charges = (
        df["TotalCharges"].astype(str).str.strip().isin(["", " "])
    ).sum()
    logger.info(
        f"Quirk check: Found {blank_total_charges} rows with blank 'TotalCharges'."
    )

    # Convert TotalCharges for numerical analysis
    df_clean = df.copy()
    df_clean["TotalCharges_num"] = pd.to_numeric(
        df_clean["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )

    # 2. Churn target distribution
    churn_counts = df_clean[TARGET_COLUMN].value_counts()
    churn_pct = df_clean[TARGET_COLUMN].value_counts(normalize=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.barplot(
        x=churn_counts.index,
        y=churn_counts.values,
        hue=churn_counts.index,
        palette=CHURN_PALETTE,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Customer Churn Count")
    axes[0].set_ylabel("Number of Customers")
    axes[0].set_xlabel("Churn Status")
    for i, v in enumerate(churn_counts.values):
        axes[0].text(i, v + 50, f"{v} ({churn_pct.values[i]:.1f}%)", ha="center")

    axes[1].pie(
        churn_counts.values,
        labels=churn_counts.index,
        autopct="%1.1f%%",
        colors=[CHURN_PALETTE["No"], CHURN_PALETTE["Yes"]],
        startangle=140,
        explode=(0, 0.08),
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    axes[1].set_title("Churn Ratio (Class Imbalance ~26.5%)")

    if save_plots:
        path = FIGURES_DIR / "01_churn_distribution.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        logger.info(f"Saved: {path.name}")
    plt.close(fig)

    # 3. Churn vs Contract Type
    fig, ax = plt.subplots(figsize=(8, 5))
    contract_churn = (
        df_clean.groupby(["Contract", TARGET_COLUMN])
        .size()
        .unstack(fill_value=0)
    )
    contract_pct = contract_churn.div(contract_churn.sum(axis=1), axis=0) * 100
    contract_pct[["No", "Yes"]].plot(
        kind="bar",
        stacked=True,
        color=[CHURN_PALETTE["No"], CHURN_PALETTE["Yes"]],
        ax=ax,
    )
    ax.set_title("Churn Rate by Contract Type (%)")
    ax.set_ylabel("Percentage")
    ax.set_xlabel("Contract Type")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title="Churn", loc="upper right")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f%%", label_type="center", color="white", weight="bold")
    if save_plots:
        path = FIGURES_DIR / "02_churn_by_contract.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        logger.info(f"Saved: {path.name}")
    plt.close(fig)

    # 4. Churn vs Tenure Distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.kdeplot(
        data=df_clean,
        x="tenure",
        hue=TARGET_COLUMN,
        palette=CHURN_PALETTE,
        common_norm=False,
        fill=True,
        alpha=0.4,
        linewidth=2,
        ax=ax,
    )
    ax.set_title("Tenure Distribution by Churn Status")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Density")
    if save_plots:
        path = FIGURES_DIR / "03_churn_by_tenure_distribution.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        logger.info(f"Saved: {path.name}")
    plt.close(fig)

    # 5. Churn vs Charges (MonthlyCharges & TotalCharges)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(
        data=df_clean,
        x=TARGET_COLUMN,
        y="MonthlyCharges",
        hue=TARGET_COLUMN,
        palette=CHURN_PALETTE,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Monthly Charges by Churn Status")
    axes[0].set_ylabel("Monthly Charges ($)")

    sns.boxplot(
        data=df_clean.dropna(subset=["TotalCharges_num"]),
        x=TARGET_COLUMN,
        y="TotalCharges_num",
        hue=TARGET_COLUMN,
        palette=CHURN_PALETTE,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Total Charges by Churn Status")
    axes[1].set_ylabel("Total Charges ($)")

    if save_plots:
        path = FIGURES_DIR / "04_churn_by_charges.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        logger.info(f"Saved: {path.name}")
    plt.close(fig)

    # 6. Churn vs Internet Service & Tech Support
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    internet_churn = (
        df_clean.groupby(["InternetService", TARGET_COLUMN])
        .size()
        .unstack(fill_value=0)
    )
    internet_pct = internet_churn.div(internet_churn.sum(axis=1), axis=0) * 100
    internet_pct[["No", "Yes"]].plot(
        kind="bar",
        stacked=True,
        color=[CHURN_PALETTE["No"], CHURN_PALETTE["Yes"]],
        ax=axes[0],
    )
    axes[0].set_title("Churn Rate by Internet Service")
    axes[0].set_ylabel("Percentage")
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)

    tech_churn = (
        df_clean.groupby(["TechSupport", TARGET_COLUMN])
        .size()
        .unstack(fill_value=0)
    )
    tech_pct = tech_churn.div(tech_churn.sum(axis=1), axis=0) * 100
    tech_pct[["No", "Yes"]].plot(
        kind="bar",
        stacked=True,
        color=[CHURN_PALETTE["No"], CHURN_PALETTE["Yes"]],
        ax=axes[1],
    )
    axes[1].set_title("Churn Rate by Tech Support")
    axes[1].set_ylabel("Percentage")
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)

    if save_plots:
        path = FIGURES_DIR / "05_churn_by_internet_techsupport.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        logger.info(f"Saved: {path.name}")
    plt.close(fig)

    # 7. Churn vs Payment Method
    fig, ax = plt.subplots(figsize=(10, 5))
    pm_churn = (
        df_clean.groupby(["PaymentMethod", TARGET_COLUMN])
        .size()
        .unstack(fill_value=0)
    )
    pm_pct = pm_churn.div(pm_churn.sum(axis=1), axis=0) * 100
    pm_pct[["No", "Yes"]].plot(
        kind="barh",
        stacked=True,
        color=[CHURN_PALETTE["No"], CHURN_PALETTE["Yes"]],
        ax=ax,
    )
    ax.set_title("Churn Rate by Payment Method (%)")
    ax.set_xlabel("Percentage")
    ax.set_ylabel("Payment Method")
    ax.legend(title="Churn", loc="lower right")
    if save_plots:
        path = FIGURES_DIR / "06_churn_by_payment_method.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        logger.info(f"Saved: {path.name}")
    plt.close(fig)

    # 8. Numerical Correlation Heatmap
    df_clean["Churn_binary"] = (df_clean[TARGET_COLUMN] == "Yes").astype(int)
    numeric_corr = df_clean[
        ["tenure", "MonthlyCharges", "TotalCharges_num", "SeniorCitizen", "Churn_binary"]
    ].corr()

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        numeric_corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=1,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numerical Features + Target)")
    if save_plots:
        path = FIGURES_DIR / "07_correlation_heatmap.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        logger.info(f"Saved: {path.name}")
    plt.close(fig)

    # 9. Missing and Blank Values Summary
    missing_summary = {
        "TotalCharges_blanks": int(blank_total_charges),
        "TotalCharges_blank_tenure_values": df_clean.loc[
            df_clean["TotalCharges_num"].isna(), "tenure"
        ].tolist(),
        "total_rows": len(df),
        "total_columns": df.shape[1],
        "churn_rate_pct": float(round(churn_pct["Yes"], 2)),
        "retention_rate_pct": float(round(churn_pct["No"], 2)),
    }

    logger.info("EDA completed successfully.")
    return missing_summary


if __name__ == "__main__":
    summary = run_eda(save_plots=True)
    print("\n=== EDA Findings & Summary ===")
    print(f"Total customers: {summary['total_rows']}")
    print(f"Churn rate: {summary['churn_rate_pct']}%")
    print(f"Retention rate: {summary['retention_rate_pct']}%")
    print(f"Blank TotalCharges records: {summary['TotalCharges_blanks']}")
    print(
        f"Tenure values for blank TotalCharges: {summary['TotalCharges_blank_tenure_values']}"
    )
    print(f"All figures generated in: {FIGURES_DIR}")

