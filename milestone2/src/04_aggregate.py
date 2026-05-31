import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

SYNTHETIC_DIR = "../../milestone1/data/synthetic"
OUTPUT_DIR    = "../output"
PLOTS_DIR     = "../output/plots"
RESULTS_DIR   = "../output/results"

os.makedirs(PLOTS_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_appliance(filepath, label):
    """Load one appliance CSV and return clean P, Q series with label."""
    df = pd.read_csv(filepath, sep=";")
    df["label"] = label
    return df[["timestamp_iso", "p_total_w", "q_total_var", 
               "pf_total", "thd_i_l1_percent", "label"]]

# ── List of appliances to combine ─────────────────
APPLIANCES = [
    ("variable_resistive.csv", "variable_resistive"),
    ("hairdryer.csv",          "hairdryer"),
    ("pc_level1.csv",          "pc"),
    ("washing_heating.csv",    "washing_machine"),
    ("fridge.csv",             "fridge"),
    ("ev_mode1.csv",           "ev"),
    ("pv.csv",                 "pv"),
    ("toaster.csv",            "toaster"),
]

# ── Load all appliances ────────────────────────────
print("Loading appliances...")
frames = []
offset = 0

for filename, label in APPLIANCES:
    path = os.path.join(SYNTHETIC_DIR, filename)
    df   = load_appliance(path, label)
    n    = len(df)

    # Assign sequential time index (offset so they don't overlap)
    df["time_s"] = [round((offset + i) * 0.2, 1) for i in range(n)]
    offset += n

    frames.append(df)
    print(f"  Loaded {label}: {n} rows")

# ── Concatenate into one long signal ──────────────
aggregate = pd.concat(frames, ignore_index=True)

# Fill NaN values with 0 for P and Q
aggregate["p_total_w"]       = aggregate["p_total_w"].fillna(0)
aggregate["q_total_var"]     = aggregate["q_total_var"].fillna(0)
aggregate["thd_i_l1_percent"]= aggregate["thd_i_l1_percent"].fillna(0)
aggregate["pf_total"]        = aggregate["pf_total"].fillna(0)

print(f"\nTotal rows in aggregate: {len(aggregate)}")
print(f"Total duration: {aggregate['time_s'].max():.1f} seconds")
print(f"Labels present: {aggregate['label'].unique()}")


# ── Save aggregate to CSV ──────────────────────────
save_path = os.path.join(RESULTS_DIR, "aggregate.csv")
aggregate.to_csv(save_path, sep=";", index=False)
print(f"\nSaved → {save_path}")

# ── Plot aggregate P signal ────────────────────────
plt.figure(figsize=(14, 4))
plt.plot(aggregate["time_s"], aggregate["p_total_w"], 
         color="steelblue", linewidth=0.8)
plt.title("Aggregate Power Signal — All Appliances")
plt.xlabel("Time (s)")
plt.ylabel("P (W)")
plt.tight_layout()
plot_path = os.path.join(PLOTS_DIR, "aggregate_signal.png")
plt.savefig(plot_path, dpi=150)
plt.close()
print(f"Plot saved → {plot_path}")
print("\n04_aggregate.py complete ✅")