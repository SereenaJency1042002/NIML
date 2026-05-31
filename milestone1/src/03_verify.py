import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ── Paths ──────────────────────────────────────────
REAL_DIR      = "../data/real"
SYNTHETIC_DIR = "../data/synthetic"
OUTPUT_DIR    = "../output/plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load real hair dryer data ──────────────────────
df_real = pd.read_csv(
    os.path.join(REAL_DIR, "pac4200_foen_stufe1_200ms.csv"),
    sep=";"
)

# ── Load synthetic hair dryer data ─────────────────
df_synth = pd.read_csv(
    os.path.join(SYNTHETIC_DIR, "hairdryer.csv"),
    sep=";"
)

# ── Build time axes ────────────────────────────────
time_real  = [i * 0.2 for i in range(len(df_real))]
time_synth = [i * 0.2 for i in range(len(df_synth))]

# ── Plot side by side comparison ───────────────────
fig, axes = plt.subplots(4, 2, figsize=(14, 10))
fig.suptitle("Verification: Synthetic vs Real — Hair Dryer", fontsize=13)

features = [
    ("p_total_w",        "P (W)",      "steelblue"),
    ("q_total_var",      "Q (VAR)",    "orange"),
    ("pf_total",         "PF",         "green"),
    ("thd_i_l1_percent", "THD-I (%)",  "red"),
]

for row, (col, label, color) in enumerate(features):
    # Synthetic — left column
    axes[row, 0].plot(time_synth, df_synth[col], color=color)
    axes[row, 0].set_ylabel(label)
    if row == 0:
        axes[row, 0].set_title("Synthetic")

    # Real — right column
    axes[row, 1].plot(time_real, df_real[col], color=color)
    if row == 0:
        axes[row, 1].set_title("Real (PAC4200)")

axes[3, 0].set_xlabel("Time (s)")
axes[3, 1].set_xlabel("Time (s)")

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "verification_hairdryer.png")
plt.savefig(save_path, dpi=150)
plt.close()
print(f"Saved → {save_path}")

# ── Print comparison table ─────────────────────────
print("\n── Verification Table ──────────────────────")
print(f"{'Parameter':<15} {'Synthetic':>12} {'Real':>12} {'Match':>10}")
print("-" * 52)

for col, label, _ in features:
    synth_on = df_synth[df_synth["p_total_w"] > 50][col].mean()
    real_on  = df_real[df_real["p_total_w"]   > 50][col].mean()
    if not np.isnan(synth_on) and not np.isnan(real_on):
        diff = abs(synth_on - real_on) / abs(real_on) * 100
        print(f"{label:<15} {synth_on:>12.3f} {real_on:>12.3f} {diff:>9.1f}%")

print("────────────────────────────────────────────")