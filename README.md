# Power-Grid Fault Detection (starter)

AI-driven fault detection for electric power grids — starter baseline,
built as the second GitHub project after Lead Finder Bot.

**Honest status:** this starter runs end-to-end on **synthetic** three-phase
waveforms only. No real grid data is included and no real-world accuracy is
claimed. It proves the pipeline (generate/load → features → classify →
evaluate) so real experiments can plug in next.

## What it does

- Generates synthetic voltage/current windows for 4 conditions:
  `normal`, `slg` (single-line-to-ground), `ll` (line-to-line),
  `three_phase` fault. A fault is modelled as voltage sag + current rise
  on the faulted phase(s), with randomized severity.
- Extracts explainable features per window: per-phase voltage/current RMS,
  voltage spread, current peak, voltage unbalance ratio, and a
  zero-sequence proxy.
- Classifies with a transparent nearest-centroid baseline (numpy only —
  no scikit-learn/XGBoost needed) and reports hold-out accuracy **on the
  synthetic set**, per class.

## Run it

```bash
pip install -r requirements.txt
python3 fault_detector.py
python3 fault_detector.py --out examples/sample_waveforms.csv
```

## Use real data later (Paper 2 route)

Real experiments need a real, licensed open dataset — candidates noted in
the project plan: Pecan Street Dataport, NYISO, IEEE test feeders
(e.g. 123-bus). Access/licensing is a separate step; no dataset is bundled.

Expected CSV format (long form, one row per sample):

```csv
window_id,sample,label,Va,Vb,Vc,Ia,Ib,Ic
0,0,normal,0.12,-0.55,0.43,0.10,-0.40,0.31
```

Then:

```bash
python3 fault_detector.py --csv my_data.csv
```

Planned real-experiment upgrades (not in this starter, not yet run):
XGBoost baseline vs 1D-CNN/LSTM, SHAP explainability, proper train/test
protocol on the real dataset. Results will be reported only from runs
actually performed on that data.

## Author

Ritesh Panchal — BE Electrical Engineering, MBA in Information,
PhD candidate in AI & Leadership. Built as part of an AI-for-energy
project line (Paper 2 in the roadmap).
