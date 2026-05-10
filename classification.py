import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from cluster_features import FEATURES


def main():
    # --- 1. Load data ---
    df = pd.read_csv("processed_features.csv")

    # --- 2. เลือก feature สำคัญ ---
    # # Feature List สำหรับคัดกรอง Player Persona
    features = [
        # ====================================
        # Core DPS / Combat Identity
        # ====================================
        "damage_dealt",
        "avg_damage",
        "damage_cv",
        "max_damage_single_hit",
        "damage_spike",
        "damage_spike_ratio",
        "damage_max_min_ratio",
        "is_critical_damage",
        # ====================================
        # EL Archetype (Frenzy Gameplay)
        # ====================================
        "el_used",
        "el_skill_used",
        "avg_frenzy",
        "max_frenzy",
        "high_frenzy_turn",
        "high_frenzy_turn_ratio",
        # ====================================
        # RV Archetype (Corrupted Blood Gameplay)
        # ====================================
        "rv_used",
        "rv_skill_used",
        "avg_corrupt_blood",
        "current_corrupt_blood",
        "corrupt_blood_by_max_hp",
        "blood_risk_ratio",
        "damage_recieve",
        "heal_recieve",
        "heal_ratio",
        # ====================================
        # CE Archetype (Weather + Momentum)
        # ====================================
        "ce_used",
        "ce_skill_used",
        "ce_weather_match",
        "ce_weather_match_used",
        "ce_weather_match_ratio",
        "momentum_used",
        "momentum_efficiency",
        # ====================================
        # Skill Usage / Rotation Behavior
        # ====================================
        "unique_skills_used",
        "skill_entropy",
        "most_used_skill_ratio",
        # ====================================
        # Resource Management
        # ====================================
        "caster_current_sp",
        "sp_used_percent",
        # ====================================
        # Team / Role Identity
        # character_1 = DPS
        # character_2 = Support
        # ====================================
        "team_damage_dealt",
        "team_momentum_used",
        "team_avg_frenzy",
        "team_skill_entropy",
        "char_1_carry_ratio",
        "char_2_carry_ratio",
    ]

    X = df[FEATURES].fillna(0)

    # --- 3. Scale ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- 4. Clustering ---
    k = 3  # เริ่มที่ 3 กลุ่ม
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_scaled)

    # --- 5. ดูค่าเฉลี่ยของแต่ละ cluster ---
    cluster_summary = df.groupby("cluster")[FEATURES].mean()
    print("\n=== Cluster Summary ===")
    print(cluster_summary)

    # Export summary to file
    output_path = "cluster_summary.csv"
    cluster_summary.to_csv(output_path)
    print(f"\nSaved cluster summary to {output_path}")

    # --- 6. visualize (PCA) ---
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure()
    for cid in sorted(df["cluster"].unique()):
        mask = df["cluster"] == cid
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=f"Cluster {cid}", alpha=0.8)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Clustering Result (PCA)")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
