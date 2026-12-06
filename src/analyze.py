"""Recalculate the Iris and synthetic sales analyses and save tables/figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TABLE_DIR = ROOT / "outputs" / "tables"
FIGURE_DIR = ROOT / "outputs" / "figures"

NAVY = "#17324D"
TEAL = "#168A8A"
GOLD = "#D29A2E"
PALETTE = {"setosa": NAVY, "versicolor": TEAL, "virginica": GOLD}


def configure_plots() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#B9C7D1",
            "axes.labelcolor": NAVY,
            "text.color": NAVY,
            "xtick.color": "#526676",
            "ytick.color": "#526676",
            "grid.color": "#DCE5EA",
            "savefig.facecolor": "white",
        }
    )


def ensure_output_dirs() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, filename: str) -> None:
    fig.savefig(FIGURE_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def analyze_iris() -> dict[str, pd.DataFrame | int | dict[str, int]]:
    """Summarize the committed Iris CSV and write its tables and figures."""
    iris = pd.read_csv(DATA_DIR / "iris_dataset.csv")
    numeric = iris.select_dtypes(include="number")
    feature_columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
    iris[feature_columns] = iris[feature_columns].apply(pd.to_numeric, errors="coerce")
    numeric = iris[feature_columns]

    overall = numeric.describe().T.round(3)
    missing = iris.isna().sum().rename("missing_count").to_frame()
    duplicate_rows = int(iris.duplicated().sum())
    group_summary = (
        iris.groupby("species", observed=True)
        .agg(
            n=("sepal_length", "size"),
            sepal_length_mean=("sepal_length", "mean"),
            sepal_length_sd=("sepal_length", "std"),
            sepal_width_mean=("sepal_width", "mean"),
            sepal_width_sd=("sepal_width", "std"),
            petal_length_mean=("petal_length", "mean"),
            petal_length_sd=("petal_length", "std"),
            petal_width_mean=("petal_width", "mean"),
            petal_width_sd=("petal_width", "std"),
            petal_length_min=("petal_length", "min"),
            petal_length_max=("petal_length", "max"),
        )
        .round(3)
    )
    correlation = numeric.corr(method="pearson").round(3)

    overall.to_csv(TABLE_DIR / "iris_descriptive_statistics.csv")
    missing.to_csv(TABLE_DIR / "iris_missing_values.csv")
    group_summary.to_csv(TABLE_DIR / "iris_species_summary.csv")
    correlation.to_csv(TABLE_DIR / "iris_correlation_matrix.csv")

    counts = iris["species"].value_counts().reindex(PALETTE).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette=PALETTE,
        legend=False,
        ax=ax,
    )
    ax.set(title="Iris sample counts by species", xlabel="Species", ylabel="Rows")
    ax.set_ylim(0, max(60, int(counts.max() * 1.15)))
    for bar, value in zip(ax.patches, counts.values):
        ax.annotate(
            str(value),
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            color=NAVY,
            fontweight="bold",
        )
    sns.despine(ax=ax)
    save_figure(fig, "iris_species_counts.png")

    fig, ax = plt.subplots(figsize=(8.5, 5.3))
    sns.scatterplot(
        data=iris,
        x="petal_length",
        y="petal_width",
        hue="species",
        hue_order=list(PALETTE),
        palette=PALETTE,
        s=56,
        alpha=0.88,
        edgecolor="white",
        linewidth=0.45,
        ax=ax,
    )
    ax.set(
        title="Petal measurements separate the classes",
        xlabel="Petal length (cm)",
        ylabel="Petal width (cm)",
    )
    ax.legend(title="Species", frameon=False)
    sns.despine(ax=ax)
    save_figure(fig, "iris_petal_length_vs_width.png")

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    sns.boxplot(
        data=iris,
        x="species",
        y="sepal_length",
        order=list(PALETTE),
        hue="species",
        hue_order=list(PALETTE),
        palette=PALETTE,
        legend=False,
        showfliers=True,
        ax=ax,
    )
    ax.set(
        title="Sepal length varies across species",
        xlabel="Species",
        ylabel="Sepal length (cm)",
    )
    sns.despine(ax=ax)
    save_figure(fig, "iris_sepal_length_by_species.png")

    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".3f",
        cmap=sns.diverging_palette(12, 180, s=75, l=48, as_cmap=True),
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=1,
        cbar_kws={"label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Pearson correlation across measurements", pad=14)
    save_figure(fig, "iris_measurement_correlations.png")

    return {
        "data": iris,
        "overall": overall,
        "missing": missing,
        "duplicate_rows": duplicate_rows,
        "group_summary": group_summary,
        "correlation": correlation,
        "species_counts": counts.to_frame("count"),
    }


def analyze_sales() -> dict[str, pd.DataFrame | int | float]:
    """Clean the synthetic practice file and write audited summaries."""
    sales = pd.read_csv(DATA_DIR / "synthetic_sales_sample.csv", parse_dates=["Order_Date"])
    raw_rows = len(sales)
    repeated_order_ids = int(sales.duplicated(subset=["Order_ID"]).sum())

    # The source file uses one row per order in this exercise; keep the first
    # instance of a repeated ID and label missing regions explicitly.
    clean = sales.drop_duplicates(subset=["Order_ID"], keep="first").copy()
    missing_regions = int(clean["Region"].isna().sum())
    clean["Region"] = clean["Region"].fillna("Unknown")
    clean["Quantity"] = pd.to_numeric(clean["Quantity"], errors="coerce")
    clean["Unit_Price"] = pd.to_numeric(clean["Unit_Price"], errors="coerce")
    clean = clean.dropna(subset=["Order_Date", "Quantity", "Unit_Price"])
    clean["Revenue_Calculated"] = clean["Quantity"] * clean["Unit_Price"]
    clean["Month"] = clean["Order_Date"].dt.to_period("M").astype(str)

    mismatch_count = int(
        (~np.isclose(clean["Revenue_Calculated"], clean["Revenue"], rtol=0, atol=1e-9)).sum()
    )
    revenue = clean["Revenue_Calculated"]
    q1 = float(revenue.quantile(0.25))
    median = float(revenue.quantile(0.50))
    q3 = float(revenue.quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr

    product_summary = (
        clean.groupby("Product", as_index=False)["Revenue_Calculated"]
        .sum()
        .rename(columns={"Revenue_Calculated": "revenue_units"})
        .sort_values("revenue_units", ascending=False)
    )
    region_summary = (
        clean.groupby("Region", as_index=False)["Revenue_Calculated"]
        .sum()
        .rename(columns={"Revenue_Calculated": "revenue_units"})
        .sort_values("revenue_units", ascending=False)
    )
    monthly_summary = (
        clean.groupby("Month", as_index=False)["Revenue_Calculated"]
        .sum()
        .rename(columns={"Revenue_Calculated": "revenue_units"})
        .sort_values("Month")
    )
    summary = pd.DataFrame(
        [
            ("input_rows", raw_rows),
            ("repeated_order_id_rows", repeated_order_ids),
            ("clean_rows", len(clean)),
            ("regions_filled_as_unknown", missing_regions),
            ("revenue_mismatches", mismatch_count),
            ("revenue_total_units", float(revenue.sum())),
            ("revenue_mean_units", float(revenue.mean())),
            ("revenue_median_units", median),
            ("revenue_sample_sd_units", float(revenue.std(ddof=1))),
            ("revenue_q1_units", q1),
            ("revenue_q3_units", q3),
            ("revenue_iqr_units", iqr),
            ("tukey_upper_fence_units", upper_fence),
            ("values_above_upper_fence", int((revenue > upper_fence).sum())),
        ],
        columns=["measure", "value"],
    )

    summary.to_csv(TABLE_DIR / "synthetic_sales_summary.csv", index=False)
    product_summary.to_csv(TABLE_DIR / "synthetic_sales_by_product.csv", index=False)
    region_summary.to_csv(TABLE_DIR / "synthetic_sales_by_region.csv", index=False)
    monthly_summary.to_csv(TABLE_DIR / "synthetic_sales_by_month.csv", index=False)
    clean.to_csv(TABLE_DIR / "synthetic_sales_cleaned.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    sns.barplot(
        data=product_summary.sort_values("revenue_units", ascending=True),
        x="revenue_units",
        y="Product",
        color=TEAL,
        ax=ax,
    )
    if len(ax.patches):
        ax.patches[-1].set_facecolor(NAVY)
    ax.set(
        title="Revenue by product in the practice dataset",
        xlabel="Calculated revenue units (no currency specified)",
        ylabel="Product",
    )
    sns.despine(ax=ax, left=True)
    save_figure(fig, "synthetic_sales_revenue_by_product.png")

    return {
        "raw_rows": raw_rows,
        "repeated_order_ids": repeated_order_ids,
        "clean_rows": len(clean),
        "missing_regions": missing_regions,
        "mismatch_count": mismatch_count,
        "summary": summary,
        "product_summary": product_summary,
        "region_summary": region_summary,
        "monthly_summary": monthly_summary,
        "cleaned_data": clean,
    }


def main() -> None:
    ensure_output_dirs()
    configure_plots()
    iris_result = analyze_iris()
    sales_result = analyze_sales()

    audit = {
        "iris_rows": len(iris_result["data"]),
        "iris_columns": list(iris_result["data"].columns),
        "iris_duplicate_rows": iris_result["duplicate_rows"],
        "iris_missing_values": iris_result["missing"]["missing_count"].to_dict(),
        "petal_length_width_pearson_r": float(
            iris_result["correlation"].loc["petal_length", "petal_width"]
        ),
        "sales_input_rows": sales_result["raw_rows"],
        "sales_clean_rows": sales_result["clean_rows"],
        "sales_repeated_order_ids": sales_result["repeated_order_ids"],
        "sales_revenue_mismatches": sales_result["mismatch_count"],
    }
    (TABLE_DIR / "run_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    print(f"\nTables saved to: {TABLE_DIR}")
    print(f"Figures saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
