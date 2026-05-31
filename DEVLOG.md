# NILM Project — Development Log
**Course:** Modeling, Simulation and Automation of Electrical Energy Systems  
**Professor:** Prof. Dr.-Ing. M. Freiburg  
**Institution:** TH Köln  
**Student:** Sereena Jency  

---

## Milestone 1 — Signal Acquisition & Data Synthesis
**Date:** May 27, 2026  
**Status:** ✅ Complete

### What Was Built
- `01_synthesize.py` → Generated 14 synthetic CSVs in PAC4200 format
- `02_visualize.py`  → Time-series plots for 8 appliances
- `03_verify.py`     → Verified synthetic vs real hair dryer data

### Appliances Synthesized
| Appliance | P (W) | PF | THD-I% |
|---|---|---|---|
| Variable Resistive | 500-1500 | 1.00 | 2.5 |
| Hair Dryer | 138.8 | 0.902 | 47.18 |
| PC (3 levels) | 85/170/250 | 0.62 | 118 |
| Washing Machine (3 states) | 2000/150/400 | varies | varies |
| Fridge | 150 (cycling) | 0.75 | 62 |
| EV Charging (3 modes) | 1400/7400/11000 | 0.97-0.99 | 4-9 |
| PV Input | -2500 (solar arc) | 0.99 | 3.8 |
| Toaster | 1393 | 0.993 | 2.73 |

### Key Results
- Hair dryer verification: <0.2% difference from real PAC4200 data
- All 14 CSVs match exact PAC4200 column format
- Sampling rate: 200ms (5Hz)

### Decisions Made
- Used semicolon separator to match real PAC4200 format
- Used Gaussian noise to simulate real measurement variation
- Fridge uses compressor cycling: 45s ON / 90s OFF
- PV uses sinusoidal arc to simulate solar irradiance

---

## Milestone 2 — Event Detection, Feature Extraction, Classification
**Date:** May 31, 2026  
**Status:** ✅ Complete

### What Was Built
- `04_aggregate.py`          → Combined 8 appliance CSVs into one signal
- `05_event_detection.py`    → Detected ON/OFF events using threshold method
- `06_feature_extraction.py` → Extracted P, Q, PF, THD-I features per event
- `07_clustering.py`         → K-Means clustering of appliance fingerprints
- `08_classification.py`     → Random Forest + K-NN classification

### Key Results
| Method | Samples | Accuracy |
|---|---|---|
| RF - LOO (14 samples) | 14 | 42.9% |
| RF - Train/Test Split | 140 train / 8 test | 100% |
| K-NN - Train/Test Split | 140 train / 8 test | 100% |

### Event Detection
- Threshold: 100W
- Minimum gap: 10 samples
- Events detected: 16 (8 ON + 8 OFF)
- Missed: PC (85W below threshold), PV (gradual curve)

### Clustering
- Algorithm: K-Means, k=6
- Result: Perfect separation — each appliance in unique cluster
- Features used: P, Q, PF, THD-I

### Classification
- Training: 140 augmented synthetic samples (10 windows per appliance)
- Testing: 8 independently detected events from aggregate signal
- Result: 100% RF, 100% K-NN on synthetic data

### Known Limitations
- PC not detected (P=85W below 100W threshold)
- PV not detected (gradual curve, no sharp event)
- Synchronous machine not yet included
- 100% accuracy reflects clean synthetic data
- Real lab data expected to yield 70-90% accuracy

### Decisions Made
- Used grouped labels (pc, washing_machine, ev) for better model learning
- Used data augmentation (10 windows per CSV) to increase training samples
- Used train/test split instead of LOO for final evaluation

---

