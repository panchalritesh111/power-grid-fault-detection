# Real-Data Options for Power-Grid Fault Detection (Paper 2 route)

Prepared 2026-11-29. The starter in this folder runs on **synthetic**
three-phase waveforms only (54/60 on synthetic hold-out; no real-grid
accuracy claimed). This note shortlists real/simulated data so the next
experiment can plug in without redoing the search. Nothing here has been
downloaded or run yet — results will be reported only from runs actually
performed.

Expected input for `fault_detector.py --csv` (long form):
`window_id,sample,label,Va,Vb,Vc,Ia,Ib,Ic` with labels
`normal`, `slg`, `ll`, `three_phase`. Every option below needs a small
converter into that format (or a feature-level adapter) — noted per row.

## 1. IEEE 123-bus test feeder — recommended first (simulation)
- What: standard IEEE PES distribution test feeder (4.16 kV, unbalanced
  loads, regulators, capacitor banks). Not measured fault data — you
  *simulate* SLG / LL / three-phase faults at chosen buses with OpenDSS
  and record Va/Vb/Vc/Ia/Ib/Ic windows.
- Why first: fully open, reproducible, and matches the roadmap plan
  (XGBoost baseline vs 1D-CNN/LSTM + SHAP). Fault labels are exact by
  construction, so the 4-class setup carries over directly.
- Access: IEEE PES Test Feeder resources page (data files + docs):
  https://cmte.ieee.org/pes-testfeeders/resources/
- Effort: medium — install OpenDSS, script fault cases, export windows
  to the CSV format above. No licence application needed.

## 2. Kaggle "Voltage Signal" — real-waveform sanity check
- What: synchronized three-phase voltage waveforms, healthy vs
  arcing-ground fault, distances 10–290 km; 512 samples per file,
  174 files (29 distances × 2 conditions × 3 phases). MIT licence.
- Fit: real voltages, but binary (normal vs ground fault) and
  voltage-only (no currents) — use as a second dataset to show the
  pipeline works on measured signals, not as a drop-in for the
  4-class problem. Converter must map files → windows and pad/derive
  current channels or run a voltage-only feature variant.
- Access: https://www.kaggle.com/datasets/neuralsorcerer/voltage-signal-dataset/data
  (Kaggle account + dataset terms apply.)

## 3. VSB Power Line Fault Detection — stretch (partial discharge)
- What: real partial-discharge signals from ENET Centre (VSB Technical
  University of Ostrava), released via Kaggle competition; each signal
  is 800,000 voltage samples over 20 ms. Widely used in published
  fault-detection papers (XGBoost on peak features won the competition).
- Fit: real and credible, but the fault type is partial discharge in
  covered conductors — different physics from SLG/LL/three-phase.
  Treat as a related-task benchmark, not the main Paper 2 dataset.
- Access: Kaggle competition data (account + competition rules):
  https://www.kaggle.com/c/vsb-power-line-fault-detection
  Background: https://pmc.ncbi.nlm.nih.gov/articles/PMC8003486/

## 4. Pecan Street Dataport — load context only (not faults)
- What: disaggregated residential electricity data (circuit-level,
  1-minute). Free for university-sponsored researchers (ID/bio
  verification, ~3 business days); commercial use is licensed.
  A free Kaggle sample (10 homes, 1-minute) exists for exploration.
- Fit: **does not contain fault waveforms** — useful only if Paper 2
  later needs realistic load profiles to drive the 123-bus simulation.
  Do not spend time on this for fault classification itself.
- Access: https://dataport.pecanstreet.org/ and
  https://www.pecanstreet.org/2025/07/public-data/

## Suggested order
1. IEEE 123-bus simulation → 4-class real-experiment table (Paper 2 core).
2. Kaggle Voltage Signal → measured-data check (binary, voltage-only).
3. VSB → optional related-task comparison if time allows.
4. Pecan Street → only for load shapes, if needed.

Author: Ritesh Panchal — BE Electrical Engineering, MBA in Information,
PhD candidate in AI & Leadership. Starter code: `fault_detector.py`.
