from __future__ import annotations

from pathlib import Path
from typing import cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SUMMARY_DIR = Path("model_summary")
MODEL_DIR = Path("model")
COMPARE_DIR = Path("model_compare")
TOP_N = 20


METRIC_COLUMNS = [
    "rank_score",
    "rank_silhouette",
    "rank_davies_bouldin",
    "calinski_harabasz",
    "cluster_balance_score",
    "largest_cluster_ratio",
]


def _save_current_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
    print(f"Saved: {path}")


def _load_ranking() -> pd.DataFrame | None:
    metrics_path = COMPARE_DIR / "model_ranking.csv"
    if not metrics_path.exists():
        print("No model_ranking.csv found. Run clustering_models.py first.")
        return None

    ranking = pd.read_csv(metrics_path)
    if "rank_silhouette" not in ranking.columns:
        ranking["rank_silhouette"] = ranking["non_noise_silhouette"].fillna(
            ranking["silhouette"]
        )
    if "rank_davies_bouldin" not in ranking.columns:
        ranking["rank_davies_bouldin"] = ranking["non_noise_davies_bouldin"].fillna(
            ranking["davies_bouldin"]
        )
    if "cluster_balance_score" not in ranking.columns:
        ranking["cluster_balance_score"] = 1.0
    if "rank_score" not in ranking.columns:
        ranking["rank_score"] = (
            ranking["rank_silhouette"] * ranking["cluster_balance_score"]
        )
    if "family" not in ranking.columns:
        ranking["family"] = "unknown"

    return ranking


def combine_cluster_summaries() -> None:
    summary_frames = []
    for path in sorted(SUMMARY_DIR.glob("cluster_summary_*.csv")):
        model_name = path.stem.replace("cluster_summary_", "")
        df = pd.read_csv(path)
        df.insert(0, "model", model_name)
        summary_frames.append(df)

    if not summary_frames:
        print(f"No cluster summaries found in {SUMMARY_DIR}")
        return

    combined = pd.concat(summary_frames, ignore_index=True)
    combined.to_csv(COMPARE_DIR / "combined_cluster_summaries.csv", index=False)
    print("Saved: model_compare/combined_cluster_summaries.csv")


def compare_cluster_sizes() -> None:
    size_frames = []
    for path in sorted(MODEL_DIR.glob("clustered_*.csv")):
        model_name = path.stem.replace("clustered_", "")
        df = pd.read_csv(path)
        if "cluster" not in df.columns:
            continue

        sizes = df.groupby("cluster").size().reset_index()
        sizes.columns = ["cluster", "count"]
        sizes.insert(0, "model", model_name)
        size_frames.append(sizes)

    if not size_frames:
        print(f"No clustered model outputs found in {MODEL_DIR}")
        return

    all_sizes = pd.concat(size_frames, ignore_index=True)
    all_sizes.to_csv(COMPARE_DIR / "cluster_sizes_by_model.csv", index=False)
    print("Saved: model_compare/cluster_sizes_by_model.csv")

    pivot = (
        all_sizes.pivot(index="model", columns="cluster", values="count")
        .fillna(0)
        .sort_index()
    )
    ax = pivot.plot(kind="bar", stacked=True, figsize=(16, 7), colormap="tab20")
    ax.set_title("Cluster Sizes by Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Rows")
    ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_current_figure(COMPARE_DIR / "cluster_sizes_by_model.png")


def plot_sorted_metric_bars(ranking: pd.DataFrame) -> None:
    silhouette_rank = ranking.sort_values(
        ["rank_silhouette", "rank_davies_bouldin"],
        ascending=[False, True],
    )
    silhouette_rank.to_csv(
        COMPARE_DIR / "model_ranking_by_silhouette.csv",
        index=False,
    )

    top_silhouette = silhouette_rank.head(TOP_N)
    plt.figure(figsize=(16, 7))
    sns.barplot(
        data=top_silhouette,
        x="model",
        y="rank_silhouette",
        hue="family",
        dodge=False,
    )
    plt.xticks(rotation=80, ha="right")
    plt.ylabel("Silhouette score higher is better")
    plt.xlabel("Model")
    plt.title(f"Top {TOP_N} Models by Silhouette Score")
    plt.legend(title="Family", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_current_figure(COMPARE_DIR / "silhouette_ranking.png")

    dbi_rank = ranking.sort_values(
        ["rank_davies_bouldin", "rank_silhouette"],
        ascending=[True, False],
    )
    dbi_rank.to_csv(COMPARE_DIR / "model_ranking_by_dbi.csv", index=False)

    top_dbi = dbi_rank.head(TOP_N)
    plt.figure(figsize=(16, 7))
    sns.barplot(
        data=top_dbi,
        x="model",
        y="rank_davies_bouldin",
        hue="family",
        dodge=False,
    )
    plt.xticks(rotation=80, ha="right")
    plt.ylabel("Davies-Bouldin Index lower is better")
    plt.xlabel("Model")
    plt.title(f"Top {TOP_N} Models by Davies-Bouldin Index")
    plt.legend(title="Family", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_current_figure(COMPARE_DIR / "davies_bouldin_ranking.png")

    score_rank = ranking.sort_values(
        ["rank_score", "rank_silhouette", "rank_davies_bouldin"],
        ascending=[False, False, True],
    )
    top_score = score_rank.head(TOP_N)
    plt.figure(figsize=(16, 7))
    sns.barplot(
        data=top_score,
        x="model",
        y="rank_score",
        hue="family",
        dodge=False,
    )
    plt.xticks(rotation=80, ha="right")
    plt.ylabel("Balanced rank score silhouette × balance")
    plt.xlabel("Model")
    plt.title(f"Top {TOP_N} Models by Balanced Rank Score")
    plt.legend(title="Family", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_current_figure(COMPARE_DIR / "balanced_rank_score_top20.png")


def plot_metric_scatter(ranking: pd.DataFrame) -> None:
    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        data=ranking,
        x="rank_davies_bouldin",
        y="rank_silhouette",
        hue="family",
        size="cluster_balance_score",
        sizes=(40, 400),
        alpha=0.8,
    )
    plt.xlabel("Davies-Bouldin Index lower is better")
    plt.ylabel("Silhouette score higher is better")
    plt.title("Model Quality Tradeoff: Silhouette vs DBI")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_current_figure(COMPARE_DIR / "silhouette_vs_dbi_scatter.png")


def plot_balance_charts(ranking: pd.DataFrame) -> None:
    top_balance = ranking.sort_values(
        ["cluster_balance_score", "rank_silhouette"],
        ascending=[False, False],
    ).head(TOP_N)

    plt.figure(figsize=(16, 7))
    sns.barplot(
        data=top_balance,
        x="model",
        y="cluster_balance_score",
        hue="family",
        dodge=False,
    )
    plt.xticks(rotation=80, ha="right")
    plt.ylabel("Cluster balance score higher is better")
    plt.xlabel("Model")
    plt.title(f"Top {TOP_N} Models by Cluster Balance")
    plt.legend(title="Family", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_current_figure(COMPARE_DIR / "cluster_balance_top20.png")

    top_largest = ranking.sort_values(
        ["largest_cluster_ratio", "rank_silhouette"],
        ascending=[True, False],
    ).head(TOP_N)
    plt.figure(figsize=(16, 7))
    sns.barplot(
        data=top_largest,
        x="model",
        y="largest_cluster_ratio",
        hue="family",
        dodge=False,
    )
    plt.xticks(rotation=80, ha="right")
    plt.ylabel("Largest cluster ratio lower is better")
    plt.xlabel("Model")
    plt.title(f"Top {TOP_N} Models by Lowest Largest-Cluster Ratio")
    plt.legend(title="Family", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_current_figure(COMPARE_DIR / "largest_cluster_ratio_top20.png")


def plot_family_comparison(ranking: pd.DataFrame) -> None:
    best_by_family = (
        ranking.sort_values(
            ["rank_score", "rank_silhouette", "rank_davies_bouldin"],
            ascending=[False, False, True],
        )
        .groupby("family", as_index=False)
        .head(1)
    )
    best_by_family.to_csv(COMPARE_DIR / "best_model_by_family.csv", index=False)

    long_metrics = best_by_family.melt(
        id_vars=["model", "family"],
        value_vars=[
            "rank_score",
            "rank_silhouette",
            "cluster_balance_score",
        ],
        var_name="metric",
        value_name="value",
    )
    plt.figure(figsize=(13, 7))
    sns.barplot(data=long_metrics, x="family", y="value", hue="metric")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Score")
    plt.xlabel("Model family")
    plt.title("Best Model per Family: Score Comparison")
    plt.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_current_figure(COMPARE_DIR / "best_model_by_family_scores.png")

    plt.figure(figsize=(13, 7))
    sns.barplot(
        data=best_by_family,
        x="family",
        y="rank_davies_bouldin",
        hue="family",
        dodge=False,
    )
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("DBI lower is better")
    plt.xlabel("Model family")
    plt.title("Best Model per Family: DBI")
    plt.legend([], [], frameon=False)
    _save_current_figure(COMPARE_DIR / "best_model_by_family_dbi.png")


def plot_metric_heatmaps(ranking: pd.DataFrame) -> None:
    available_metrics = [col for col in METRIC_COLUMNS if col in ranking.columns]
    top_models = ranking.sort_values(
        ["rank_score", "rank_silhouette"],
        ascending=[False, False],
    ).head(TOP_N)

    heatmap_df = top_models.set_index("model")[available_metrics].copy()
    heatmap_std = cast(pd.Series, heatmap_df.std(ddof=0))
    heatmap_std = heatmap_std.mask(heatmap_std == 0, 1)
    heatmap_z = (heatmap_df - heatmap_df.mean()) / heatmap_std
    plt.figure(figsize=(12, 9))
    sns.heatmap(heatmap_z, cmap="vlag", center=0, linewidths=0.4)
    plt.title(f"Top {TOP_N} Models Metric Heatmap z-score normalized")
    plt.xlabel("Metric")
    plt.ylabel("Model")
    _save_current_figure(COMPARE_DIR / "top_models_metric_heatmap.png")

    corr_cols = [
        col
        for col in available_metrics
        if ranking[col].notna().sum() > 1 and ranking[col].nunique(dropna=True) > 1
    ]
    if len(corr_cols) >= 2:
        plt.figure(figsize=(9, 7))
        sns.heatmap(
            cast(pd.DataFrame, ranking[corr_cols]).corr(),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            linewidths=0.5,
        )
        plt.title("Metric Correlation Heatmap")
        _save_current_figure(COMPARE_DIR / "metric_correlation_heatmap.png")


def plot_cluster_percentage_for_top_models(ranking: pd.DataFrame) -> None:
    sizes_path = COMPARE_DIR / "cluster_sizes_by_model.csv"
    if not sizes_path.exists():
        return

    sizes = pd.read_csv(sizes_path)
    top_models = ranking.sort_values(
        ["rank_score", "rank_silhouette"],
        ascending=[False, False],
    )["model"].head(TOP_N)
    sizes = sizes[sizes["model"].isin(top_models)].copy()
    if sizes.empty:
        return

    sizes["percent"] = sizes.groupby("model")["count"].transform(lambda s: s / s.sum())
    pivot = sizes.pivot(index="model", columns="cluster", values="percent").fillna(0)
    pivot = pivot.loc[[model for model in top_models if model in pivot.index]]

    ax = pivot.plot(kind="bar", stacked=True, figsize=(16, 7), colormap="tab20")
    ax.set_title(f"Cluster Percentage Distribution for Top {TOP_N} Models")
    ax.set_xlabel("Model")
    ax.set_ylabel("Cluster percentage")
    ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save_current_figure(COMPARE_DIR / "top_models_cluster_percentage.png")


def plot_best_model_feature_heatmap(ranking: pd.DataFrame) -> None:
    combined_path = COMPARE_DIR / "combined_cluster_summaries.csv"
    if not combined_path.exists():
        return

    combined = pd.read_csv(combined_path)
    if (
        combined.empty
        or "model" not in combined.columns
        or "cluster" not in combined.columns
    ):
        return

    best_model = ranking.sort_values(
        ["rank_score", "rank_silhouette"],
        ascending=[False, False],
    ).iloc[0]["model"]
    best_summary = combined[combined["model"] == best_model].copy()
    if best_summary.empty:
        return

    excluded = {"model", "cluster", "row_count"}
    feature_cols = [
        col
        for col in best_summary.select_dtypes(include=[np.number]).columns
        if col not in excluded
    ]
    if not feature_cols:
        return

    heatmap_df = best_summary.set_index("cluster")[feature_cols]
    heatmap_std = cast(pd.Series, heatmap_df.std(ddof=0))
    heatmap_std = heatmap_std.mask(heatmap_std == 0, 1)
    heatmap_z = (heatmap_df - heatmap_df.mean()) / heatmap_std
    plt.figure(figsize=(max(14, len(feature_cols) * 0.45), 5))
    sns.heatmap(heatmap_z, cmap="vlag", center=0, linewidths=0.4)
    plt.title(f"Best Model Cluster Feature Heatmap: {best_model}")
    plt.xlabel("Feature z-score within selected model")
    plt.ylabel("Cluster")
    _save_current_figure(COMPARE_DIR / "best_model_cluster_feature_heatmap.png")


def plot_existing_metrics() -> None:
    ranking = _load_ranking()
    if ranking is None:
        return

    plot_sorted_metric_bars(ranking)
    plot_metric_scatter(ranking)
    plot_balance_charts(ranking)
    plot_family_comparison(ranking)
    plot_metric_heatmaps(ranking)
    plot_cluster_percentage_for_top_models(ranking)
    plot_best_model_feature_heatmap(ranking)


def main() -> None:
    COMPARE_DIR.mkdir(parents=True, exist_ok=True)
    combine_cluster_summaries()
    compare_cluster_sizes()
    plot_existing_metrics()


if __name__ == "__main__":
    main()
