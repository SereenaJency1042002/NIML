import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ── Paths ──────────────────────────────────────────
DATA_DIR   = "../data/synthetic"
OUTPUT_DIR = "../output/plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Appliances to plot ─────────────────────────────
APPLIANCES = [
    ("variable_resistive.csv",  "Variable Resistive"),
    ("hairdryer.csv",           "Hair Dryer"),
    ("pc_level1.csv",           "PC Level 1"),
    ("washing_heating.csv",     "Washing Machine - Heating"),
    ("fridge.csv",              "Fridge"),
    ("ev_mode1.csv",            "EV Charging Mode 1"),
    ("pv.csv",                  "PV Input"),
    ("toaster.csv",             "Toaster"),
]

print("Visualization script ready.")
print(f"Will plot {len(APPLIANCES)} appliances.")

def plot_appliance(filename, title):
    # Load CSV
    df = pd.read_csv(os.path.join(DATA_DIR, filename), sep=";")
    
    # Build time axis in seconds
    time = [i * 0.2 for i in range(len(df))]
    
    # Create figure with 4 subplots
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(f"Time-Series: {title} [SYNTHETIC]", fontsize=13)
    
    # Plot each feature
    axes[0].plot(time, df["p_total_w"],        color="steelblue")
    axes[0].set_ylabel("P (W)")
    
    axes[1].plot(time, df["q_total_var"],       color="orange")
    axes[1].set_ylabel("Q (VAR)")
    
    axes[2].plot(time, df["pf_total"],          color="green")
    axes[2].set_ylabel("Power Factor")
    axes[2].set_ylim(0, 1.1)
    
    axes[3].plot(time, df["thd_i_l1_percent"],  color="red")
    axes[3].set_ylabel("THD-I (%)")
    axes[3].set_xlabel("Time (s)")
    
    # Add shading where device is ON
    on_mask = df["p_total_w"].abs() > 10
    for ax in axes:
        ax.fill_between(time, ax.get_ylim()[0], ax.get_ylim()[1],
                       where=on_mask, alpha=0.1, color="green",
                       label="Device ON")
    
    plt.tight_layout()
    
    # Save
    save_path = os.path.join(OUTPUT_DIR, f"{filename.replace('.csv', '')}.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved → {save_path}")
    
# ── Generate all time-series plots ─────────────────
print("Generating time-series plots...")
for filename, title in APPLIANCES:
    plot_appliance(filename, title)

print("Done!")