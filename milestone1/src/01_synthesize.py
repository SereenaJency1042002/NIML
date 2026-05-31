import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

# ── Constants ──────────────────────────────────────
SAMPLE_INTERVAL_MS = 200          # PAC4200 samples every 200ms
SAMPLE_INTERVAL_S  = 0.2          # same in seconds
BASELINE_DURATION  = 20           # seconds OFF before device turns ON
V_NOMINAL          = 237.0        # typical lab voltage in Volts
V_NOISE_STD        = 0.5          # voltage fluctuation ±0.5V
FREQ_NOMINAL       = 50.0         # European grid frequency Hz
FREQ_NOISE_STD     = 0.01         # frequency fluctuation
OUTPUT_DIR         = "../data/synthetic"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_pac4200_csv(
    device_name,      # e.g. "Variable Resistive Load"
    run_id,           # e.g. "resistive_001"
    p_on,             # active power when ON (Watts)
    q_on,             # reactive power when ON (VAR)
    pf_on,            # power factor when ON
    thd_i_on,         # current THD when ON (%)
    active_duration,  # how long device is ON (seconds)
    p_noise=1.0,      # noise on P signal
    q_noise=0.5,      # noise on Q signal
):
    # ── Step 1: Build time array ───────────────────
    total_duration = BASELINE_DURATION + active_duration + BASELINE_DURATION
    n_samples = int(total_duration / SAMPLE_INTERVAL_S)
    
    # ── Step 2: Find where ON phase starts and ends ─
    n_baseline = int(BASELINE_DURATION / SAMPLE_INTERVAL_S)
    n_active   = int(active_duration   / SAMPLE_INTERVAL_S)
    
    # ── Step 3: Build P signal ─────────────────────
    p = np.zeros(n_samples)
    p[n_baseline : n_baseline + n_active] = p_on
    p[n_baseline : n_baseline + n_active] += np.random.normal(0, p_noise, n_active)

    # ── Step 4: Build Q signal ─────────────────────
    q = np.zeros(n_samples)
    q[n_baseline : n_baseline + n_active] = q_on
    q[n_baseline : n_baseline + n_active] += np.random.normal(0, q_noise, n_active)

    # ── Step 5: Build voltage signal ───────────────
    v = V_NOMINAL + np.random.normal(0, V_NOISE_STD, n_samples)

    # ── Step 6: Calculate derived columns ──────────
    # When ON: calculate current, apparent power
    # When OFF: near zero
    pf   = np.where(p > 1.0, pf_on, np.nan)
    i    = np.where(p > 1.0, p / (v * pf_on), 0.0)
    s    = np.where(p > 1.0, p / pf_on, 0.0)
    s_calc = v * i
    thd_i  = np.where(p > 1.0,
                      thd_i_on + np.random.normal(0, 0.5, n_samples),
                      np.nan)
    freq = FREQ_NOMINAL + np.random.normal(0, FREQ_NOISE_STD, n_samples)
    thd_u = 1.8 + np.random.normal(0, 0.1, n_samples)

    # ── Step 7: Build timestamps ───────────────────
    start_time = datetime(2026, 5, 19, 12, 0, 0)
    timestamps = [
        (start_time + timedelta(milliseconds=i*SAMPLE_INTERVAL_MS)).isoformat() + "Z"
        for i in range(n_samples)
    ]

    # ── Step 8: Assemble DataFrame ─────────────────
    df = pd.DataFrame({
        "timestamp_iso":           timestamps,
        "device_name":             device_name,
        "run_id":                  run_id,
        "sample_interval_ms":      SAMPLE_INTERVAL_MS,
        "u_l1_n_v":                np.round(v, 3),
        "i_l1_a":                  np.round(i, 4),
        "p_total_w":               np.round(p, 3),
        "s_total_va":              np.round(s, 3),
        "s_calc_va":               np.round(s_calc, 3),
        "q_total_var":             np.round(q, 3),
        "pf_total":                np.round(pf, 4),
        "frequency_hz":            np.round(freq, 4),
        "thd_u_l1_percent":        np.round(thd_u, 3),
        "thd_i_l1_percent":        np.round(thd_i, 3),
        "block_time_difference_ms": np.random.randint(5, 10, n_samples),
    })

    return df
def generate_fridge(active_duration=360):
    """
    Fridge is Type IV - Permanent.
    Compressor cycles: 45s ON / 90s OFF repeatedly.
    Each ON event has an inrush spike at startup.
    """
    total_duration = BASELINE_DURATION + active_duration + BASELINE_DURATION
    n_samples = int(total_duration / SAMPLE_INTERVAL_S)
    n_baseline = int(BASELINE_DURATION / SAMPLE_INTERVAL_S)
    n_active   = int(active_duration   / SAMPLE_INTERVAL_S)

    p = np.zeros(n_samples)
    q = np.zeros(n_samples)

    # Compressor cycle timing
    on_samples  = int(45 / SAMPLE_INTERVAL_S)   # 45s ON
    off_samples = int(90 / SAMPLE_INTERVAL_S)   # 90s OFF
    cycle       = on_samples + off_samples

    # Build compressor cycling within active phase
    for start in range(0, n_active, cycle):
        on_start = n_baseline + start
        on_end   = min(on_start + on_samples, n_baseline + n_active)

        # Inrush spike at startup (2x rated, lasts 1 sample)
        if on_start < n_samples:
            p[on_start] = 350.0   # inrush spike
            q[on_start] = 280.0

        # Steady state compressor running
        if on_start + 1 < n_samples:
            p[on_start+1:on_end] = 150.0
            q[on_start+1:on_end] = 140.0

    # Add noise to ON regions only
    on_mask = p > 1.0
    p[on_mask] += np.random.normal(0, 3.0, on_mask.sum())
    q[on_mask] += np.random.normal(0, 2.0, on_mask.sum())

    v      = V_NOMINAL + np.random.normal(0, V_NOISE_STD, n_samples)
    pf_arr = np.where(p > 1.0, 0.75, np.nan)
    i      = np.where(p > 1.0, p / (v * 0.75), 0.0)
    s      = np.where(p > 1.0, p / 0.75, 0.0)
    s_calc = v * i
    thd_i  = np.where(p > 1.0,
                      62.0 + np.random.normal(0, 0.5, n_samples),
                      np.nan)
    freq   = FREQ_NOMINAL + np.random.normal(0, FREQ_NOISE_STD, n_samples)
    thd_u  = 1.8 + np.random.normal(0, 0.1, n_samples)

    start_time = datetime(2026, 5, 19, 12, 0, 0)
    timestamps = [
        (start_time + timedelta(milliseconds=i*SAMPLE_INTERVAL_MS)).isoformat()+"Z"
        for i in range(n_samples)
    ]

    df = pd.DataFrame({
        "timestamp_iso":            timestamps,
        "device_name":              "Fridge",
        "run_id":                   "fridge_001",
        "sample_interval_ms":       SAMPLE_INTERVAL_MS,
        "u_l1_n_v":                 np.round(v, 3),
        "i_l1_a":                   np.round(i, 4),
        "p_total_w":                np.round(p, 3),
        "s_total_va":               np.round(s, 3),
        "s_calc_va":                np.round(s_calc, 3),
        "q_total_var":              np.round(q, 3),
        "pf_total":                 np.round(pf_arr, 4),
        "frequency_hz":             np.round(freq, 4),
        "thd_u_l1_percent":         np.round(thd_u, 3),
        "thd_i_l1_percent":         np.round(thd_i, 3),
        "block_time_difference_ms": np.random.randint(5, 10, n_samples),
    })
    return df


def generate_pv(active_duration=240):
    """
    PV is Type III - Continuous.
    Negative P (feeds grid).
    Follows a sinusoidal arc simulating solar irradiance.
    """
    total_duration = BASELINE_DURATION + active_duration + BASELINE_DURATION
    n_samples = int(total_duration / SAMPLE_INTERVAL_S)
    n_baseline = int(BASELINE_DURATION / SAMPLE_INTERVAL_S)
    n_active   = int(active_duration   / SAMPLE_INTERVAL_S)

    p = np.zeros(n_samples)
    q = np.zeros(n_samples)

    # Solar arc — sinusoidal shape peaking at midday
    arc = np.sin(np.linspace(0, np.pi, n_active))
    p[n_baseline:n_baseline + n_active] = -2500.0 * arc
    q[n_baseline:n_baseline + n_active] = -300.0  * arc

    # Add noise
    p[n_baseline:n_baseline+n_active] += np.random.normal(0, 20.0, n_active)
    q[n_baseline:n_baseline+n_active] += np.random.normal(0, 5.0,  n_active)

    v      = V_NOMINAL + np.random.normal(0, V_NOISE_STD, n_samples)
    pf_arr = np.where(p < -1.0, 0.99, np.nan)
    i      = np.where(p < -1.0, np.abs(p) / (v * 0.99), 0.0)
    s      = np.where(p < -1.0, np.abs(p) / 0.99, 0.0)
    s_calc = v * i
    thd_i  = np.where(p < -1.0,
                      3.8 + np.random.normal(0, 0.1, n_samples),
                      np.nan)
    freq   = FREQ_NOMINAL + np.random.normal(0, FREQ_NOISE_STD, n_samples)
    thd_u  = 1.8 + np.random.normal(0, 0.1, n_samples)

    start_time = datetime(2026, 5, 19, 12, 0, 0)
    timestamps = [
        (start_time + timedelta(milliseconds=i*SAMPLE_INTERVAL_MS)).isoformat()+"Z"
        for i in range(n_samples)
    ]

    df = pd.DataFrame({
        "timestamp_iso":            timestamps,
        "device_name":              "PV Input",
        "run_id":                   "pv_001",
        "sample_interval_ms":       SAMPLE_INTERVAL_MS,
        "u_l1_n_v":                 np.round(v, 3),
        "i_l1_a":                   np.round(i, 4),
        "p_total_w":                np.round(p, 3),
        "s_total_va":               np.round(s, 3),
        "s_calc_va":                np.round(s_calc, 3),
        "q_total_var":              np.round(q, 3),
        "pf_total":                 np.round(pf_arr, 4),
        "frequency_hz":             np.round(freq, 4),
        "thd_u_l1_percent":         np.round(thd_u, 3),
        "thd_i_l1_percent":         np.round(thd_i, 3),
        "block_time_difference_ms": np.random.randint(5, 10, n_samples),
    })
    return df

# ── Generate Variable Resistive Load ──────────────
print("Generating Variable Resistive Load...")

df_resistive = generate_pac4200_csv(
    device_name      = "Variable Resistive Load",
    run_id           = "resistive_001",
    p_on             = 500.0,     # Level 1: 500W
    q_on             = 0.0,       # purely ohmic, no reactive power
    pf_on            = 1.0,       # perfect power factor
    thd_i_on         = 2.5,       # near zero harmonics
    active_duration  = 60,        # 60 seconds ON
    p_noise          = 2.0,
    q_noise          = 0.001,     # almost zero noise on Q
)

# Save to CSV with semicolon separator
output_path = os.path.join(OUTPUT_DIR, "variable_resistive.csv")
df_resistive.to_csv(output_path, sep=";", index=False)

print(f"Saved → {output_path}")
print(f"Rows  : {len(df_resistive)}")
print(f"Avg P : {df_resistive['p_total_w'].mean():.2f} W")
print(f"Avg PF: {df_resistive['pf_total'].mean():.4f}")
print(f"Avg THD-I: {df_resistive['thd_i_l1_percent'].mean():.2f} %")


# ── Hair Dryer ─────────────────────────────────────
print("Generating Hair Dryer...")

df_hairdryer = generate_pac4200_csv(
    device_name     = "Hair Dryer",
    run_id          = "hairdryer_001",
    p_on            = 138.8,
    q_on            = -9.18,
    pf_on           = 0.902,
    thd_i_on        = 47.18,
    active_duration = 60,
    p_noise         = 1.0,
    q_noise         = 1.1,
)

output_path = os.path.join(OUTPUT_DIR, "hairdryer.csv")
df_hairdryer.to_csv(output_path, sep=";", index=False)

print(f"Saved → {output_path}")
print(f"Avg P  : {df_hairdryer[df_hairdryer['p_total_w']>50]['p_total_w'].mean():.2f} W")
print(f"Avg PF : {df_hairdryer[df_hairdryer['p_total_w']>50]['pf_total'].mean():.4f}")
print(f"Avg THD-I: {df_hairdryer[df_hairdryer['p_total_w']>50]['thd_i_l1_percent'].mean():.2f} %")

# ── PCs ────────────────────────────────────────────
for level, (p, q) in enumerate([(85,-12),(170,-25),(250,-35)], 1):
    print(f"Generating PC Level {level}...")
    df_pc = generate_pac4200_csv(
        device_name     = f"PC Level {level}",
        run_id          = f"pc_level{level}_001",
        p_on            = p,
        q_on            = q,
        pf_on           = 0.62,
        thd_i_on        = 118.0,
        active_duration = 60,
        p_noise         = 2.0,
        q_noise         = 1.0,
    )
    output_path = os.path.join(OUTPUT_DIR, f"pc_level{level}.csv")
    df_pc.to_csv(output_path, sep=";", index=False)
    print(f"Saved → {output_path}")
    print(f"Avg P: {df_pc[df_pc['p_total_w']>50]['p_total_w'].mean():.2f} W")
    print(f"Avg THD-I: {df_pc[df_pc['p_total_w']>50]['thd_i_l1_percent'].mean():.2f} %")
    
# ── Washing Machine ────────────────────────────────
washing_states = [
    ("Heating", "washing_heating_001", 2000, 100,  0.99, 3.0),
    ("Drum",    "washing_drum_001",    150,  200,  0.60, 35.0),
    ("Spin",    "washing_spin_001",    400,  350,  0.75, 48.0),
]

for state, run_id, p, q, pf, thd in washing_states:
    print(f"Generating Washing Machine - {state}...")
    df_wash = generate_pac4200_csv(
        device_name     = f"Washing Machine - {state}",
        run_id          = run_id,
        p_on            = p,
        q_on            = q,
        pf_on           = pf,
        thd_i_on        = thd,
        active_duration = 60,
        p_noise         = 5.0,
        q_noise         = 2.0,
    )
    output_path = os.path.join(OUTPUT_DIR, f"washing_{state.lower()}.csv")
    df_wash.to_csv(output_path, sep=";", index=False)
    print(f"Saved → {output_path}")
    print(f"Avg P: {df_wash[df_wash['p_total_w']>50]['p_total_w'].mean():.2f} W")
    print(f"Avg Q: {df_wash[df_wash['p_total_w']>50]['q_total_var'].mean():.2f} VAR")
    
# ── EV Charging ────────────────────────────────────
ev_modes = [
    ("Mode1", "ev_mode1_001", 1400,  200, 0.97, 8.5),
    ("Mode2", "ev_mode2_001", 7400,  310, 0.98, 5.0),
    ("Mode3", "ev_mode3_001", 11000, 420, 0.99, 4.0),
]

for mode, run_id, p, q, pf, thd in ev_modes:
    print(f"Generating EV Charging - {mode}...")
    df_ev = generate_pac4200_csv(
        device_name     = f"EV Charging - {mode}",
        run_id          = run_id,
        p_on            = p,
        q_on            = q,
        pf_on           = pf,
        thd_i_on        = thd,
        active_duration = 60,
        p_noise         = 10.0,
        q_noise         = 3.0,
    )
    output_path = os.path.join(OUTPUT_DIR, f"ev_{mode.lower()}.csv")
    df_ev.to_csv(output_path, sep=";", index=False)
    print(f"Saved → {output_path}")
    print(f"Avg P: {df_ev[df_ev['p_total_w']>50]['p_total_w'].mean():.2f} W")

# ── Toaster ────────────────────────────────────────
print("Generating Toaster...")
df_toaster = generate_pac4200_csv(
    device_name     = "Toaster",
    run_id          = "toaster_001",
    p_on            = 1393.0,
    q_on            = 2.82,
    pf_on           = 0.993,
    thd_i_on        = 2.73,
    active_duration = 60,
    p_noise         = 5.0,
    q_noise         = 0.5,
)
output_path = os.path.join(OUTPUT_DIR, "toaster.csv")
df_toaster.to_csv(output_path, sep=";", index=False)
print(f"Saved → {output_path}")
print(f"Avg P: {df_toaster[df_toaster['p_total_w']>50]['p_total_w'].mean():.2f} W")
print(f"Avg PF: {df_toaster[df_toaster['p_total_w']>50]['pf_total'].mean():.4f}")


# ── Fridge ─────────────────────────────────────────
print("Generating Fridge...")
df_fridge = generate_fridge(active_duration=360)
output_path = os.path.join(OUTPUT_DIR, "fridge.csv")
df_fridge.to_csv(output_path, sep=";", index=False)
on_rows = df_fridge[df_fridge['p_total_w'] > 50]
print(f"Saved → {output_path}")
print(f"Rows total : {len(df_fridge)}")
print(f"Rows ON    : {len(on_rows)}")
print(f"Avg P (ON) : {on_rows['p_total_w'].mean():.2f} W")

# ── PV Input ───────────────────────────────────────
print("Generating PV Input...")
df_pv = generate_pv(active_duration=240)
output_path = os.path.join(OUTPUT_DIR, "pv.csv")
df_pv.to_csv(output_path, sep=";", index=False)
pv_rows = df_pv[df_pv['p_total_w'] < -50]
print(f"Saved → {output_path}")
print(f"Rows total  : {len(df_pv)}")
print(f"Rows active : {len(pv_rows)}")
print(f"Avg P (gen) : {pv_rows['p_total_w'].mean():.2f} W")