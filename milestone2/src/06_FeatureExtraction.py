import numpy as np
import pandas as pd
import os

# ── Paths ──────────────────────────────────────────
RESULTS_DIR = "../output/results"

# ── Load data ──────────────────────────────────────
print("Loading data...")
aggregate = pd.read_csv(os.path.join(RESULTS_DIR, "aggregate.csv"), sep=";")
events_df = pd.read_csv(os.path.join(RESULTS_DIR, "events.csv"),    sep=";")

print(f"Aggregate rows : {len(aggregate)}")
print(f"Events found   : {len(events_df)}")

# ── Feature Extraction ─────────────────────────────
WINDOW = 20  # samples after event to extract features (~4 seconds)

print("\nExtracting features...")
features = []

for _, event in events_df.iterrows():
    idx   = int(event["event_index"])
    start = idx + 1
    end   = min(start + WINDOW, len(aggregate))
    
    window = aggregate.iloc[start:end]
    
    # Extract steady state features
    mean_p    = window["p_total_w"].mean()
    mean_q    = window["q_total_var"].mean()
    mean_pf   = window["pf_total"].mean()
    mean_thd  = window["thd_i_l1_percent"].mean()
    delta_p   = event["delta_p"]
    
    features.append({
        "event_index" : idx,
        "time_s"      : event["time_s"],
        "direction"   : event["direction"],
        "true_label"  : event["true_label"],
        "mean_p"      : round(mean_p,  3),
        "mean_q"      : round(mean_q,  3),
        "mean_pf"     : round(mean_pf, 4),
        "mean_thd_i"  : round(mean_thd,3),
        "delta_p"     : round(delta_p, 2),
    })

features_df = pd.DataFrame(features)

# ── Save features ──────────────────────────────────
save_path = os.path.join(RESULTS_DIR, "features.csv")
features_df.to_csv(save_path, sep=";", index=False)
print(f"Saved → {save_path}")

# ── Print feature table ────────────────────────────
print("\n── Feature Table ───────────────────────────────────────────")
print(f"{'Label':<20} {'P(W)':>8} {'Q(VAR)':>8} {'PF':>6} {'THD-I%':>8}")
print("-" * 55)
for _, row in features_df.iterrows():
    print(f"{row['true_label']:<20} {row['mean_p']:>8.1f} "
          f"{row['mean_q']:>8.1f} {row['mean_pf']:>6.3f} "
          f"{row['mean_thd_i']:>8.1f}")

print("\n06_FeatureExtraction.py complete ✅")

# Keep only ON events for classification
features_on = features_df[features_df["direction"] == "ON"].copy()
features_on.to_csv(
    os.path.join(RESULTS_DIR, "features_on.csv"), 
    sep=";", index=False
)
print(f"\nON events only: {len(features_on)} rows")
print("Saved → features_on.csv")

# ── Build rich dataset ─────────────────────────────
print("\nBuilding rich training dataset...")

ALL_APPLIANCES = [
    ("variable_resistive.csv", "variable_resistive"),
    ("hairdryer.csv",          "hairdryer"),
    ("pc_level1.csv",          "pc"),
    ("pc_level2.csv",          "pc"),
    ("pc_level3.csv",          "pc"),
    ("washing_heating.csv",    "washing_machine"),
    ("washing_drum.csv",       "washing_machine"),
    ("washing_spin.csv",       "washing_machine"),
    ("fridge.csv",             "fridge"),
    ("ev_mode1.csv",           "ev"),
    ("ev_mode2.csv",           "ev"),
    ("ev_mode3.csv",           "ev"),
    ("pv.csv",                 "pv"),
    ("toaster.csv",            "toaster"),
]

SYNTHETIC_DIR = "../../milestone1/data/synthetic"
N_WINDOWS     = 10
rich_features = []

np.random.seed(42)

for filename, label in ALL_APPLIANCES:
    path   = os.path.join(SYNTHETIC_DIR, filename)
    df_app = pd.read_csv(path, sep=";")

    # Get ON phase only
    on_rows = df_app[df_app["p_total_w"].abs() > 10].copy()
    on_rows = on_rows.reset_index(drop=True)

    if len(on_rows) < 20:
        continue

    window_size = 20
    max_start   = len(on_rows) - window_size

    for i in range(N_WINDOWS):
        start  = np.random.randint(0, max_start)
        window = on_rows.iloc[start:start + window_size]

        rich_features.append({
            "label"      : label,
            "mean_p"     : round(window["p_total_w"].mean(),        3),
            "mean_q"     : round(window["q_total_var"].mean(),      3),
            "mean_pf"    : round(window["pf_total"].mean(),         4),
            "mean_thd_i" : round(window["thd_i_l1_percent"].mean(), 3),
        })

    print(f"  {label:<20} {filename:<30} → {N_WINDOWS} windows")

rich_df = pd.DataFrame(rich_features)
rich_df.to_csv(
    os.path.join(RESULTS_DIR, "features_rich.csv"),
    sep=";", index=False
)
print(f"\nTotal samples : {len(rich_df)}")
print(f"Classes       : {rich_df['label'].unique()}")
print("Saved → features_rich.csv")