import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# ── Paths ──────────────────────────────────────────
RESULTS_DIR = "../output/results"
PLOTS_DIR   = "../output/plots"

# ── Load aggregate signal ──────────────────────────
print("Loading aggregate signal...")
aggregate = pd.read_csv(
    os.path.join(RESULTS_DIR, "aggregate.csv"), sep=";"
)
print(f"Loaded {len(aggregate)} rows")

# ── Event Detection ────────────────────────────────
THRESHOLD = 50  # Minimum P change to count as event (Watts)

p = aggregate["p_total_w"].values
delta_p = np.diff(p)  # difference between consecutive samples

# Find where change exceeds threshold
event_indices = np.where(np.abs(delta_p) > THRESHOLD)[0]

print(f"\nThreshold : {THRESHOLD}W")
print(f"Events found : {len(event_indices)}")

# ── Try different thresholds ───────────────────────
print("\n── Threshold Analysis ──────────────────")
for threshold in [50, 100, 200, 500, 1000]:
    events = np.where(np.abs(delta_p) > threshold)[0]
    print(f"Threshold {threshold:>5}W → {len(events):>4} events")

# ── Find clean events with minimum gap between them ──
print("\n── Filtered Events (min 10 samples gap) ──")
THRESHOLD    = 100
MIN_GAP      = 10   # minimum samples between two events

raw_events = np.where(np.abs(delta_p) > THRESHOLD)[0]

# Keep only events that are far enough apart
filtered_events = [raw_events[0]]
for idx in raw_events[1:]:
    if idx - filtered_events[-1] >= MIN_GAP:
        filtered_events.append(idx)

filtered_events = np.array(filtered_events)
print(f"Raw events     : {len(raw_events)}")
print(f"Filtered events: {len(filtered_events)}")

# Print each event
print("\nEvent list:")
for i, idx in enumerate(filtered_events):
    t    = aggregate["time_s"].iloc[idx]
    dp   = delta_p[idx]
    label= aggregate["label"].iloc[idx]
    direction = "ON ↑" if dp > 0 else "OFF ↓"
    print(f"  Event {i+1:>2}: t={t:>7.1f}s  ΔP={dp:>+8.1f}W  {direction}  [{label}]")
    
# ── Save events to CSV ─────────────────────────────
events_data = []
for idx in filtered_events:
    events_data.append({
        "event_index" : idx,
        "time_s"      : aggregate["time_s"].iloc[idx],
        "delta_p"     : round(delta_p[idx], 2),
        "direction"   : "ON" if delta_p[idx] > 0 else "OFF",
        "true_label"  : aggregate["label"].iloc[idx],
    })

events_df = pd.DataFrame(events_data)
events_df.to_csv(os.path.join(RESULTS_DIR, "events.csv"), 
                 sep=";", index=False)
print(f"\nSaved → events.csv")

# ── Plot events on aggregate signal ───────────────
plt.figure(figsize=(14, 4))
plt.plot(aggregate["time_s"], aggregate["p_total_w"],
         color="steelblue", linewidth=0.8, label="Aggregate P")

for _, row in events_df.iterrows():
    color = "green" if row["direction"] == "ON" else "red"
    plt.axvline(x=row["time_s"], color=color, 
                linewidth=1.5, alpha=0.7)

plt.title("Event Detection — Green=ON, Red=OFF")
plt.xlabel("Time (s)")
plt.ylabel("P (W)")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "event_detection.png"), dpi=150)
plt.close()
print(f"Plot saved → event_detection.png")
print("\n05_EventDetection.py complete ✅")