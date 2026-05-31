import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import pickle

# ── Paths ──────────────────────────────────────────
RESULTS_DIR = "../output/results"
PLOTS_DIR   = "../output/plots"
MODELS_DIR  = "../output/models"
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Load training data (augmented synthetic) ───────
print("Loading training data...")
df_train = pd.read_csv(
    os.path.join(RESULTS_DIR, "features_rich.csv"), sep=";"
)
print(f"Training samples : {len(df_train)}")
print(f"Classes          : {df_train['label'].unique()}")

# ── Load test data (real detected events) ──────────
print("\nLoading test data...")
df_test = pd.read_csv(
    os.path.join(RESULTS_DIR, "features_on.csv"), sep=";"
)
print(f"Test samples     : {len(df_test)}")

# ── Prepare features ───────────────────────────────
FEATURES = ["mean_p", "mean_q", "mean_pf", "mean_thd_i"]

X_train = df_train[FEATURES].values
y_train = df_train["label"].values

X_test  = df_test[FEATURES].values
y_test  = df_test["true_label"].values

# ── Normalize ──────────────────────────────────────
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── Train Random Forest ────────────────────────────
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_s, y_train)
y_pred_rf = rf.predict(X_test_s)
acc_rf    = accuracy_score(y_test, y_pred_rf)
print(f"Random Forest Accuracy: {acc_rf*100:.1f}%")

# ── Train K-NN ─────────────────────────────────────
print("\nTraining K-Nearest Neighbors...")
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_s, y_train)
y_pred_knn = knn.predict(X_test_s)
acc_knn    = accuracy_score(y_test, y_pred_knn)
print(f"K-NN Accuracy          : {acc_knn*100:.1f}%")

# ── Results Table ──────────────────────────────────
print("\n── Classification Results ───────────────────────────")
print(f"{'True Label':<25} {'RF Pred':<25} {'KNN Pred':<25}")
print("-" * 75)
for true, rf_p, knn_p in zip(y_test, y_pred_rf, y_pred_knn):
    rf_mark  = "✅" if rf_p  == true else "❌"
    knn_mark = "✅" if knn_p == true else "❌"
    print(f"{true:<25} {rf_p:<23}{rf_mark}  {knn_p:<23}{knn_mark}")

print(f"\n── Summary ──────────────────────────────────────────")
print(f"Train samples : {len(X_train)} (augmented synthetic)")
print(f"Test samples  : {len(X_test)}  (detected events from aggregate)")
print(f"Random Forest : {acc_rf*100:.1f}%")
print(f"K-NN          : {acc_knn*100:.1f}%")

# ── Confusion Matrix ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

labels = sorted(df_train["label"].unique())

cm_rf = confusion_matrix(y_test, y_pred_rf, labels=labels)
ConfusionMatrixDisplay(cm_rf, display_labels=labels).plot(
    ax=axes[0], colorbar=False)
axes[0].set_title("Random Forest")
axes[0].tick_params(axis='x', rotation=45)

cm_knn = confusion_matrix(y_test, y_pred_knn, labels=labels)
ConfusionMatrixDisplay(cm_knn, display_labels=labels).plot(
    ax=axes[1], colorbar=False)
axes[1].set_title("K-NN")
axes[1].tick_params(axis='x', rotation=45)

plt.suptitle("Confusion Matrix — Train:Synthetic, Test:Detected Events")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print("\nConfusion matrix saved → confusion_matrix.png")

# ── Save models ────────────────────────────────────
with open(os.path.join(MODELS_DIR, "random_forest.pkl"), "wb") as f:
    pickle.dump(rf, f)
with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)
print("Models saved → random_forest.pkl, scaler.pkl")
print("\n08_Classification.py complete ✅")