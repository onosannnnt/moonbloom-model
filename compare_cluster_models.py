import glob
import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from cluster_features import FEATURES

SUMMARY_DIR = os.path.join("clustering_outputs", "summaries")
MODEL_DIR = os.path.join("clustering_outputs", "models")
OUTPUT_DIR = os.path.join("clustering_outputs", "comparison")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    base_df = pd.read_csv("processed_post_combat.csv")
    base_X = base_df[FEATURES].fillna(0)
    scaler = StandardScaler()
    base_X_scaled = scaler.fit_transform(base_X)

    # Combine summaries
    summary_files = sorted(
        glob.glob(os.path.join(SUMMARY_DIR, "cluster_summary_*.csv"))
    )
    summary_frames = []
    for path in summary_files:
        name = os.path.splitext(os.path.basename(path))[0].replace(
            "cluster_summary_", ""
        )
        df = pd.read_csv(path)
        df.insert(0, "model", name)
        summary_frames.append(df)

    if summary_frames:
        combined = pd.concat(summary_frames, ignore_index=True)
        combined_path = os.path.join(OUTPUT_DIR, "combined_cluster_summaries.csv")
        combined.to_csv(combined_path, index=False)
        print("Saved: combined_cluster_summaries.csv")

        # Feature-mean heatmap per model (stacked)
        heatmap_df = combined.set_index(["model", "cluster"])[FEATURES]
        heatmap_path = os.path.join(OUTPUT_DIR, "feature_means_by_model.csv")
        heatmap_df.to_csv(heatmap_path)
        print("Saved: feature_means_by_model.csv")

        plt.figure(figsize=(12, 8))
        plt.imshow(heatmap_df, aspect="auto")
        plt.colorbar(label="Mean")
        plt.yticks(
            range(len(heatmap_df.index)), [f"{m}-{c}" for m, c in heatmap_df.index]
        )
        plt.xticks(range(len(FEATURES)), FEATURES, rotation=90)
        plt.title("Feature Means by Model/Cluster")
        plt.tight_layout()
        plt_path = os.path.join(OUTPUT_DIR, "feature_means_by_model.png")
        plt.savefig(plt_path)
        plt.close()
        print("Saved: feature_means_by_model.png")
    else:
        print("No summary files found.")

    # Cluster size + silhouette comparison
    model_files = sorted(glob.glob(os.path.join(MODEL_DIR, "clustered_*.csv")))
    size_frames = []
    sil_rows = []
    for path in model_files:
        name = os.path.splitext(os.path.basename(path))[0].replace("clustered_", "")
        df = pd.read_csv(path)
        size = df.groupby("cluster").size().reset_index(name="count")
        size.insert(0, "model", name)
        size_frames.append(size)

        # silhouette score
        if "cluster" in df.columns:
            labels = df["cluster"].values
            if len(set(labels)) > 1:
                score = silhouette_score(base_X_scaled, labels)
            else:
                score = 0.0
            sil_rows.append({"model": name, "silhouette": score})

    if size_frames:
        sizes = pd.concat(size_frames, ignore_index=True)
        sizes_path = os.path.join(OUTPUT_DIR, "cluster_sizes_by_model.csv")
        sizes.to_csv(sizes_path, index=False)
        print("Saved: cluster_sizes_by_model.csv")

        pivot = (
            sizes.pivot(index="model", columns="cluster", values="count")
            .fillna(0)
            .sort_index()
        )
        ax = pivot.plot(kind="bar", figsize=(10, 5))
        ax.set_title("Cluster Sizes by Model")
        ax.set_xlabel("Model")
        ax.set_ylabel("Count")
        ax.legend(title="Cluster")
        plt.tight_layout()
        plot_path = os.path.join(OUTPUT_DIR, "cluster_sizes_by_model.png")
        plt.savefig(plot_path)
        plt.close()
        print("Saved: cluster_sizes_by_model.png")
    else:
        print("No clustered model files found.")

    if sil_rows:
        sil_df = pd.DataFrame(sil_rows).sort_values("model")
        sil_path = os.path.join(OUTPUT_DIR, "silhouette_by_model.csv")
        sil_df.to_csv(sil_path, index=False)
        print("Saved: silhouette_by_model.csv")

        ax = sil_df.plot(
            x="model", y="silhouette", kind="bar", legend=False, figsize=(8, 4)
        )
        ax.set_title("Silhouette Score by Model")
        ax.set_ylabel("Silhouette")
        plt.tight_layout()
        sil_plot = os.path.join(OUTPUT_DIR, "silhouette_by_model.png")
        plt.savefig(sil_plot)
        plt.close()
        print("Saved: silhouette_by_model.png")


if __name__ == "__main__":
    main()
