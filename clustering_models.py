from __future__ import annotations

import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, cast

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import (
    AgglomerativeClustering,
    Birch,
    KMeans,
    MiniBatchKMeans,
    SpectralClustering,
)
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from cluster_features import FEATURES

INPUT_CSV = "processed_features.csv"
MODEL_DIR = Path("model")
SUMMARY_DIR = Path("model_summary")
COMPARE_DIR = Path("model_compare")
RANDOM_STATE = 42
N_CLUSTERS = 3
# scikit-learn accepts integers for n_init, but the local type stubs only allow str.
N_INIT_10: Any = 10
N_INIT_20: Any = 20
N_INIT_50: Any = 50


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    estimator: Any


def ensure_output_dirs() -> None:
    for path in (MODEL_DIR, SUMMARY_DIR, COMPARE_DIR):
        path.mkdir(parents=True, exist_ok=True)
        for child in path.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Use configured clustering features that exist in the input data."""
    feature_cols = [col for col in FEATURES if col in df.columns]

    if not feature_cols:
        ignored = {"session_id", "player_id", "cluster"}
        feature_cols = [
            col
            for col in df.select_dtypes(include=[np.number]).columns
            if col not in ignored
        ]

    if not feature_cols:
        raise ValueError("No usable numeric feature columns were found for clustering.")

    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        print(
            f"Skipping {len(missing)} configured features missing from input: {missing}"
        )

    return feature_cols


def prepare_matrix(df: pd.DataFrame, feature_cols: Iterable[str]):
    X = df[list(feature_cols)].replace([np.inf, -np.inf], np.nan).fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X, X_scaled, scaler


def build_model_specs(n_samples: int) -> list[ModelSpec]:
    """Build optimized clustering model variants that all produce exactly 3 clusters."""
    k = N_CLUSTERS
    specs: list[ModelSpec] = []

    for init in ["k-means++", "random"]:
        for n_init in [N_INIT_10, N_INIT_20, N_INIT_50]:
            specs.append(
                ModelSpec(
                    f"kmeans_k3_init-{init}_ninit-{n_init}",
                    "kmeans",
                    KMeans(
                        n_clusters=k,
                        init=init,
                        random_state=RANDOM_STATE,
                        n_init=n_init,
                    ),
                )
            )

    for init in ["k-means++", "random"]:
        for batch_size in [128, 256, 512, 1024]:
            specs.append(
                ModelSpec(
                    f"minibatch_kmeans_k3_init-{init}_batch-{batch_size}",
                    "minibatch_kmeans",
                    MiniBatchKMeans(
                        n_clusters=k,
                        init=init,
                        random_state=RANDOM_STATE,
                        n_init=N_INIT_10,
                        batch_size=batch_size,
                    ),
                )
            )

    specs.append(
        ModelSpec(
            "agglomerative_k3_linkage-ward_metric-euclidean",
            "agglomerative",
            AgglomerativeClustering(n_clusters=k, linkage="ward"),
        )
    )
    for linkage in ["complete", "average", "single"]:
        for metric in ["euclidean", "manhattan", "cosine"]:
            specs.append(
                ModelSpec(
                    f"agglomerative_k3_linkage-{linkage}_metric-{metric}",
                    "agglomerative",
                    AgglomerativeClustering(
                        n_clusters=k,
                        linkage=linkage,
                        metric=metric,
                    ),
                )
            )

    for threshold in [0.25, 0.5, 0.75, 1.0]:
        for branching_factor in [25, 50, 100]:
            specs.append(
                ModelSpec(
                    f"birch_k3_threshold-{threshold}_branch-{branching_factor}",
                    "birch",
                    Birch(
                        n_clusters=k,
                        threshold=threshold,
                        branching_factor=branching_factor,
                    ),
                )
            )

    for covariance_type in ["full", "tied", "diag", "spherical"]:
        for n_init in [N_INIT_10, N_INIT_20]:
            specs.append(
                ModelSpec(
                    f"gaussian_mixture_k3_cov-{covariance_type}_ninit-{n_init}",
                    "gaussian_mixture",
                    GaussianMixture(
                        n_components=k,
                        covariance_type=covariance_type,
                        n_init=n_init,
                        random_state=RANDOM_STATE,
                    ),
                )
            )

    if n_samples > k:
        max_neighbors = max(1, n_samples - 1)
        for n_neighbors in [5, 10, 20, 30]:
            for assign_labels in ["kmeans", "discretize"]:
                specs.append(
                    ModelSpec(
                        f"spectral_k3_neighbors-{n_neighbors}_assign-{assign_labels}",
                        "spectral",
                        SpectralClustering(
                            n_clusters=k,
                            random_state=RANDOM_STATE,
                            affinity="nearest_neighbors",
                            n_neighbors=min(n_neighbors, max_neighbors),
                            assign_labels=assign_labels,
                        ),
                    )
                )

    # DBSCAN/OPTICS are intentionally excluded here because they do not guarantee
    # exactly 3 clusters. They can create any number of clusters plus noise (-1).
    return specs


def fit_predict(estimator: Any, X_scaled: np.ndarray) -> np.ndarray:
    if isinstance(estimator, GaussianMixture):
        return estimator.fit_predict(X_scaled)

    if hasattr(estimator, "fit_predict"):
        return estimator.fit_predict(X_scaled)

    estimator.fit(X_scaled)
    if hasattr(estimator, "labels_"):
        return np.asarray(estimator.labels_)
    if hasattr(estimator, "predict"):
        return estimator.predict(X_scaled)

    raise TypeError(f"Estimator {type(estimator).__name__} cannot produce labels.")


def valid_metric_labels(labels: np.ndarray) -> bool:
    unique_labels = set(labels.tolist())
    return 1 < len(unique_labels) < len(labels)


def score_labels(X_scaled: np.ndarray, labels: np.ndarray, prefix: str = "") -> dict:
    if not valid_metric_labels(labels):
        return {
            f"{prefix}silhouette": np.nan,
            f"{prefix}calinski_harabasz": np.nan,
            f"{prefix}davies_bouldin": np.nan,
        }

    return {
        f"{prefix}silhouette": silhouette_score(X_scaled, labels),
        f"{prefix}calinski_harabasz": calinski_harabasz_score(X_scaled, labels),
        f"{prefix}davies_bouldin": davies_bouldin_score(X_scaled, labels),
    }


def evaluate_model(
    name: str,
    family: str,
    X_scaled: np.ndarray,
    labels: np.ndarray,
) -> dict:
    unique_labels = sorted(set(labels.tolist()))
    noise_mask = labels == -1
    non_noise_mask = ~noise_mask
    non_noise_labels = labels[non_noise_mask]

    metrics = {
        "model": name,
        "family": family,
        "n_rows": int(len(labels)),
        "n_clusters_including_noise": int(len(unique_labels)),
        "n_clusters": int(len(set(non_noise_labels.tolist()))),
        "noise_count": int(noise_mask.sum()),
        "noise_ratio": float(noise_mask.mean()),
    }

    counts = pd.Series(labels).value_counts(normalize=True)
    metrics["largest_cluster_ratio"] = (
        float(counts.max()) if not counts.empty else np.nan
    )
    if len(counts) > 1:
        entropy = float(-(counts * np.log(counts + 1e-12)).sum())
        metrics["cluster_balance_score"] = entropy / float(np.log(len(counts)))
    else:
        metrics["cluster_balance_score"] = 0.0

    metrics.update(score_labels(X_scaled, labels))

    if non_noise_mask.sum() > 1 and valid_metric_labels(non_noise_labels):
        metrics.update(
            score_labels(
                X_scaled[non_noise_mask],
                non_noise_labels,
                prefix="non_noise_",
            )
        )
    else:
        metrics.update(
            {
                "non_noise_silhouette": np.nan,
                "non_noise_calinski_harabasz": np.nan,
                "non_noise_davies_bouldin": np.nan,
            }
        )

    return metrics


def save_clustered_data(
    name: str, df: pd.DataFrame, labels: np.ndarray
) -> pd.DataFrame:
    clustered = df.copy()
    clustered["cluster"] = labels
    clustered.to_csv(MODEL_DIR / f"clustered_{name}.csv", index=False)
    return clustered


def save_cluster_summary(
    name: str,
    clustered: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    summary = cast(pd.DataFrame, clustered.groupby("cluster")[feature_cols].mean())
    summary.insert(0, "row_count", clustered.groupby("cluster").size())
    summary = summary.reset_index()
    summary.to_csv(SUMMARY_DIR / f"cluster_summary_{name}.csv", index=False)
    return summary


def save_pca_plot(name: str, X_pca: np.ndarray, labels: np.ndarray) -> None:
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=labels,
        cmap="tab20",
        alpha=0.75,
        s=18,
    )
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(f"{name} clusters projected with PCA")
    plt.colorbar(scatter, label="cluster")
    plt.tight_layout()
    plt.savefig(SUMMARY_DIR / f"pca_{name}.png", dpi=160)
    plt.close()


def save_comparison_outputs(metrics_df: pd.DataFrame) -> None:
    metrics_path = COMPARE_DIR / "model_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    ranking = metrics_df.copy()
    ranking["rank_silhouette"] = ranking["non_noise_silhouette"].fillna(
        ranking["silhouette"]
    )
    ranking["rank_davies_bouldin"] = ranking["non_noise_davies_bouldin"].fillna(
        ranking["davies_bouldin"]
    )
    ranking["rank_score"] = (
        ranking["rank_silhouette"] * ranking["cluster_balance_score"]
    )
    ranking_by_score = ranking.sort_values(
        by=["rank_score", "rank_silhouette", "rank_davies_bouldin"],
        ascending=[False, False, True],
    )
    ranking_by_score.to_csv(COMPARE_DIR / "model_ranking.csv", index=False)

    ranking_by_silhouette = ranking.sort_values(
        by=["rank_silhouette", "rank_davies_bouldin"],
        ascending=[False, True],
    )
    ranking_by_silhouette.to_csv(
        COMPARE_DIR / "model_ranking_by_silhouette.csv",
        index=False,
    )

    ranking_by_dbi = ranking.sort_values(
        by=["rank_davies_bouldin", "rank_silhouette"],
        ascending=[True, False],
    )
    ranking_by_dbi.to_csv(COMPARE_DIR / "model_ranking_by_dbi.csv", index=False)

    if "family" in ranking_by_score.columns:
        best_by_family = ranking_by_score.groupby("family", as_index=False).head(1)
        best_by_family.to_csv(COMPARE_DIR / "best_model_by_family.csv", index=False)

    plot_metrics = ranking_by_score.head(20).copy()
    plt.figure(figsize=(12, 6))
    plt.bar(plot_metrics["model"], plot_metrics["rank_silhouette"])
    plt.xticks(rotation=80, ha="right")
    plt.ylabel("Silhouette score")
    plt.title("Top clustering models by silhouette score")
    plt.tight_layout()
    plt.savefig(COMPARE_DIR / "silhouette_ranking.png", dpi=160)
    plt.close()

    plt.figure(figsize=(12, 6))
    plt.bar(plot_metrics["model"], plot_metrics["rank_davies_bouldin"])
    plt.xticks(rotation=80, ha="right")
    plt.ylabel("Davies-Bouldin score lower is better")
    plt.title("Top clustering models by Davies-Bouldin score")
    plt.tight_layout()
    plt.savefig(COMPARE_DIR / "davies_bouldin_ranking.png", dpi=160)
    plt.close()


def save_combined_summaries() -> None:
    summary_frames = []
    for path in sorted(SUMMARY_DIR.glob("cluster_summary_*.csv")):
        model_name = path.stem.replace("cluster_summary_", "")
        frame = pd.read_csv(path)
        frame.insert(0, "model", model_name)
        summary_frames.append(frame)

    if summary_frames:
        pd.concat(summary_frames, ignore_index=True).to_csv(
            COMPARE_DIR / "combined_cluster_summaries.csv",
            index=False,
        )


def run_all_clustering_models(input_csv: str = INPUT_CSV) -> pd.DataFrame:
    ensure_output_dirs()

    df = pd.read_csv(input_csv)
    feature_cols = get_feature_columns(df)
    _, X_scaled, scaler = prepare_matrix(df, feature_cols)

    pd.Series(feature_cols, name="feature").to_csv(
        MODEL_DIR / "model_features.csv",
        index=False,
    )
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    joblib.dump(pca, MODEL_DIR / "pca.joblib")

    metrics_rows: list[dict] = []

    for spec in build_model_specs(len(df)):
        print(f"Training {spec.name}...")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                labels = fit_predict(spec.estimator, X_scaled)

            labels = np.asarray(labels, dtype=int)
            clustered = save_clustered_data(spec.name, df, labels)
            save_cluster_summary(spec.name, clustered, feature_cols)
            save_pca_plot(spec.name, X_pca, labels)

            joblib.dump(
                {
                    "model_name": spec.name,
                    "family": spec.family,
                    "estimator": spec.estimator,
                    "features": feature_cols,
                    "scaler": scaler,
                },
                MODEL_DIR / f"{spec.name}.joblib",
            )

            metrics_rows.append(
                evaluate_model(spec.name, spec.family, X_scaled, labels)
            )
        except Exception as exc:
            print(f"Failed {spec.name}: {exc}")
            metrics_rows.append(
                {
                    "model": spec.name,
                    "family": spec.family,
                    "error": str(exc),
                    "n_rows": len(df),
                }
            )

    metrics_df = pd.DataFrame(metrics_rows)
    save_comparison_outputs(metrics_df)
    save_combined_summaries()

    print(f"Saved fitted model files and clustered CSVs to: {MODEL_DIR}")
    print(f"Saved per-model summaries to: {SUMMARY_DIR}")
    print(f"Saved model comparison outputs to: {COMPARE_DIR}")

    return metrics_df


def main() -> None:
    run_all_clustering_models()


if __name__ == "__main__":
    main()
