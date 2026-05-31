# NILM Project — Concepts, Definitions & Key Questions
**Purpose:** Personal reference document for understanding 
concepts covered during project development.

---

## What Is NILM?

Non-Intrusive Load Monitoring. A method to identify which 
electrical devices are running using only ONE meter that 
measures total power consumption. No individual sensors 
needed per device.

**Simple analogy:** Like identifying which instruments are 
playing in an orchestra by listening to the combined sound 
from one microphone.

---

## Key Electrical Concepts

### Active Power (P) — Watts
The real power actually consumed by a device.
This is what you pay for on your electricity bill.
Example: Hair dryer uses 138W of active power.

### Reactive Power (Q) — VAR
Power that oscillates between the source and device 
without being consumed. Motors and capacitors cause this.
- Positive Q → inductive (motors, transformers)
- Negative Q → capacitive (LED drivers, some electronics)

### Apparent Power (S) — VA
The total power the grid must supply.
S = P / PF
Always greater than or equal to P.

### Power Factor (PF)
Ratio of active to apparent power. Range: 0 to 1.
- PF = 1.0 → purely resistive (toaster, resistive heater)
- PF < 1.0 → reactive component exists (motors, electronics)
Formula: i = P / (V × PF)

### THD-I (Total Harmonic Distortion of Current)
Measures how distorted the current waveform is.
- Low THD (2-5%) → clean resistive loads (toaster, resistive)
- High THD (47%+) → non-linear electronics (hairdryer, PCs, LED)
Key fingerprint feature for identifying device type.

---

## PAC4200 Format

Siemens SENTRON PAC4200 power meter used in the lab.
Samples every 200ms via Modbus TCP.

### CSV Columns
| Column | Unit | Description |
|---|---|---|
| timestamp_iso | datetime | Sample timestamp |
| p_total_w | W | Active power |
| q_total_var | VAR | Reactive power |
| s_total_va | VA | Apparent power (measured) |
| s_calc_va | VA | Apparent power (calculated) |
| pf_total | — | Power factor |
| thd_i_l1_percent | % | Current THD |
| i_l1_a | A | RMS current |
| u_l1_n_v | V | RMS voltage |
| frequency_hz | Hz | Grid frequency |

**Why two apparent power columns?**
s_total_va → measured directly by hardware
s_calc_va → calculated as V × I
They should match — used as sanity check.

---

## Power Signatures / Types

| Type | Description | Example |
|---|---|---|
| Type I | One-state ON/OFF | Hair dryer |
| Type II | Multi-state | Washing machine |
| Type III | Continuous varying | PV solar |
| Type IV | Permanent | Fridge |

---

## NILM Pipeline
Raw Signal → Event Detection → Feature Extraction → Classification → Appliance ID

### Step 1: Event Detection
Find moments where power changes significantly.
Method: Calculate ΔP = P(t) - P(t-1)
If |ΔP| > threshold → event detected
Threshold used: 100W

### Step 2: Feature Extraction
After each ON event, extract steady-state features:
- mean_p: average active power
- mean_q: average reactive power  
- mean_pf: average power factor
- mean_thd_i: average current THD
Window size: 20 samples (4 seconds)

### Step 3: Clustering (Unsupervised)
K-Means groups similar fingerprints without labels.
Algorithm finds natural groupings in feature space.
Points close together → same cluster.

### Step 4: Classification (Supervised)
Random Forest trained on labeled fingerprints.
Given unknown event → predicts which appliance.

---

## Machine Learning Concepts

### Supervised vs Unsupervised
- Supervised: model learns from labeled data (classification)
- Unsupervised: model finds patterns without labels (clustering)

### Overfitting
When a model memorises training data instead of learning patterns.
Signs: very high training accuracy, low test accuracy.

### Data Leakage
When test data is too similar to training data.
Makes accuracy unrealistically high.
Our case: synthetic data has no variation → 100% expected.

### Leave-One-Out Cross Validation (LOO)
With N samples: train on N-1, test on 1, repeat N times.
Most strict evaluation method.
Used when dataset is very small.

### Data Augmentation
Creating more training samples from existing data.
Our method: extract 10 random windows from each appliance CSV.
Increases 14 samples → 140 samples.

### Standard Scaler
Normalizes features to same scale.
Without it: P (0-11000W) dominates over THD (0-120%).
After scaling: all features contribute equally.

---

## Why 42.9% vs 100% Accuracy

| Experiment | Samples | Method | Accuracy |
|---|---|---|---|
| LOO on 14 samples | 14 | Leave-One-Out | 42.9% |
| Train/test split | 140/8 | Separate sets | 100% |

42.9% → too few training samples → model didn't learn enough
100% → enough samples + clean synthetic data → perfect learning

Real lab data expectation: 70-90% (real variation reduces accuracy)

---

## Key Decisions & Reasoning

### Why grouped labels (pc, washing_machine, ev)?
Each appliance state needs multiple training samples.
pc_level1 + pc_level2 + pc_level3 all labeled "pc"
→ gives model 30 examples to learn from
→ improves accuracy significantly

### Why 100W threshold for event detection?
Below 100W → too much noise from fridge cycling
Above 100W → misses small devices like PC (85W)
Compromise chosen at 100W for best balance

### Why Random Forest over Neural Networks?
Small dataset (140 samples)
Neural networks need thousands of samples
Random Forest works well with small datasets
Interpretable — can explain feature importance

### Why synthetic data has 100% accuracy?
Synthetic fingerprints are perfectly consistent
No real-world variation (temperature, aging, voltage)
Any classifier will achieve 100% on clean synthetic data
Real accuracy tested in Milestone 3

---

## Appliance Fingerprints

| Appliance | P(W) | Q(VAR) | PF | THD-I% | Key identifier |
|---|---|---|---|---|---|
| Variable Resistive | 500 | 0 | 1.00 | 2.5 | Only device with PF=1.0 |
| Hair Dryer | 138 | -9 | 0.90 | 47 | Verified from real data |
| PC | 85-250 | negative | 0.62 | 118 | Highest THD-I |
| Washing Machine | varies | varies | varies | varies | Multi-state |
| Fridge | 150 | 140 | 0.75 | 62 | Cycling pattern |
| EV Charging | 1400-11000 | positive | 0.97-0.99 | 4-9 | Highest P |
| PV Input | negative | negative | 0.99 | 3.8 | Negative P |
| Toaster | 1393 | 3 | 0.99 | 2.6 | High P, low THD |

---

## Electrical Fingerprints — Why Each Device Is Unique

### Variable Resistive Load
Pure resistor. Current follows voltage perfectly.
PF=1.0, Q=0, THD≈0. Simplest possible fingerprint.

### Hair Dryer
Heating element + motor + electronic control.
High THD from electronics. Capacitive Q from motor control.

### PC
Switch-mode power supply → very high THD (~118%).
Most distinctive THD fingerprint of all appliances.

### Fridge
Compressor motor → inductive → high Q.
Cycling pattern: 45s ON, 90s OFF.
Inrush spike at each startup.

### EV Charging
AC/DC converter → very clean current (low THD).
Three discrete power levels from IEC 61851 standard.

### PV Input
Inverter feeds grid → negative P.
Very clean inverter → low THD, PF≈1.

### Toaster
Pure resistive heating element.
Similar to variable resistive but fixed higher power.

## What Is A Window?
A small slice of time (20 rows = 4 seconds) extracted 
from the ON phase of an appliance.

Instead of taking 1 snapshot, we take 10 random snapshots
from different parts of the ON phase:

Why 10 windows?
1 sample  → model sees fridge once  → learns poorly
10 samples → model sees fridge 10x  → learns pattern better

This is called data augmentation.
14 samples → 140 samples using windows.