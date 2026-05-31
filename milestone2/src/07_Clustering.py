import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ── Paths ──────────────────────────────────────────
RESULTS_DIR = "../output/results"
PLOTS_DIR   = "../output/plots"

# ── Load ON features ───────────────────────────────
print("Loading features...")
df = pd.read_csv(os.path.join(RESULTS_DIR, "features_on.csv"), sep=";")
print(f"Loaded {len(df)} ON events")
print(f"Labels: {df['true_label'].tolist()}")

# ── Select features for clustering ────────────────
FEATURES = ["mean_p", "mean_q", "mean_pf", "mean_thd_i"]
X = df[FEATURES].values

# ── Normalize features ─────────────────────────────
# Important: P ranges 0-2000, THD ranges 0-120
# Without scaling, P dominates clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\nFeatures normalized ✅")

# ── K-Means Clustering ─────────────────────────────
N_CLUSTERS = 6  # one per appliance type
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)

print(f"\nK-Means with {N_CLUSTERS} clusters complete")
print("\n── Cluster Assignments ──────────────────────")
print(f"{'Label':<25} {'Cluster':>8}")
print("-" * 35)
for _, row in df.iterrows():
    print(f"{row['true_label']:<25} {int(row['cluster']):>8}")

# ── Save results ───────────────────────────────────
df.to_csv(os.path.join(RESULTS_DIR, "clustered.csv"), sep=";", index=False)
print("\nSaved → clustered.csv")
print("\n07_Clustering.py complete ✅")

# ── Plot clusters ──────────────────────────────────
import matplotlib.pyplot as plt

colors = ['red','blue','green','orange','purple','brown']
plt.figure(figsize=(8, 6))

for cluster_id in range(N_CLUSTERS):
    mask = df["cluster"] == cluster_id
    subset = df[mask]
    plt.scatter(
        subset["mean_p"],
        subset["mean_thd_i"],
        c=colors[cluster_id],
        label=f"Cluster {cluster_id}",
        s=100
    )
    for _, row in subset.iterrows():
        plt.annotate(
            row["true_label"],
            (row["mean_p"], row["mean_thd_i"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8
        )

plt.xlabel("Active Power P (W)")
plt.ylabel("THD-I (%)")
plt.title("K-Means Clustering — P vs THD-I Feature Space")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "clustering.png"), dpi=150)
plt.close()
print("Plot saved → clustering.png")