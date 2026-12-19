#!/usr/bin/env python3
"""
Power-Grid Fault Detection — starter baseline.

What this is
------------
A runnable starter that:
1. Generates SYNTHETIC three-phase voltage/current windows for four
   conditions: normal, single-line-to-ground (SLG), line-to-line (LL),
   and three-phase fault.
2. Extracts simple, explainable features per window (per-phase RMS,
   spread, peak, voltage unbalance, zero-sequence proxy).
3. Trains a transparent nearest-centroid classifier (numpy only —
   no scikit-learn / XGBoost needed) and reports accuracy on a
   held-out SYNTHETIC test set.

What this is NOT
----------------
- No real grid data is included, and no accuracy on real data is
  claimed. Synthetic accuracy only proves the pipeline runs.
- Real experiments for a paper need a real, licensed open dataset
  (e.g. Pecan Street Dataport, NYISO, IEEE test feeders) in the CSV
  format documented in README.md, plus a proper baseline comparison
  (e.g. XGBoost vs 1D-CNN/LSTM with SHAP) — that is the Paper 2 work,
  not this starter.

Usage
-----
    pip install -r requirements.txt
    python3 fault_detector.py                 # synthetic demo + evaluation
    python3 fault_detector.py --out sample.csv  # also save a small sample
    python3 fault_detector.py --csv my_data.csv # classify a real CSV
                                                # (columns: Va,Vb,Vc,Ia,Ib,Ic,label)
"""

from __future__ import annotations

import argparse
import csv
import math
import sys

import numpy as np
import pandas as pd

LABELS = ["normal", "slg", "ll", "three_phase"]
FS = 1000          # samples per second (synthetic)
F0 = 60.0          # grid frequency, Hz (US)
WINDOW = 200       # samples per window (~3.3 cycles at 60 Hz / 1 kHz)


# --------------------------------------------------------------------------
# Synthetic waveform generation (demo only — clearly not real grid data)
# --------------------------------------------------------------------------

def _phase_wave(rng: np.random.Generator, phase_shift: float,
                v_amp: float, i_amp: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(WINDOW) / FS
    noise_v = rng.normal(0, 0.01, WINDOW)
    noise_i = rng.normal(0, 0.01, WINDOW)
    v = v_amp * np.sin(2 * math.pi * F0 * t + phase_shift) + noise_v
    i = i_amp * np.sin(2 * math.pi * F0 * t + phase_shift - 0.3) + noise_i
    return v, i


def generate_window(rng: np.random.Generator, label: str) -> dict[str, np.ndarray]:
    """One synthetic window. Fault = voltage sag + current rise on faulted phases."""
    shifts = [0.0, -2 * math.pi / 3, 2 * math.pi / 3]
    v_amps = [1.0, 1.0, 1.0]
    i_amps = [1.0, 1.0, 1.0]

    if label == "slg":                       # one phase faulted
        p = int(rng.integers(0, 3))
        v_amps[p] = float(rng.uniform(0.2, 0.6))
        i_amps[p] = float(rng.uniform(2.0, 4.0))
    elif label == "ll":                      # two phases faulted
        phases = rng.choice(3, size=2, replace=False)
        for p in phases:
            v_amps[int(p)] = float(rng.uniform(0.3, 0.7))
            i_amps[int(p)] = float(rng.uniform(1.8, 3.5))
    elif label == "three_phase":             # all phases faulted
        for p in range(3):
            v_amps[p] = float(rng.uniform(0.1, 0.5))
            i_amps[p] = float(rng.uniform(2.5, 5.0))
    elif label != "normal":
        raise ValueError(f"unknown label: {label}")

    out: dict[str, np.ndarray] = {}
    for idx, name in enumerate(["a", "b", "c"]):
        v, i = _phase_wave(rng, shifts[idx], v_amps[idx], i_amps[idx])
        out[f"V{name}"] = v
        out[f"I{name}"] = i
    return out


def generate_dataset(n_per_label: int = 60, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for label in LABELS:
        for _ in range(n_per_label):
            w = generate_window(rng, label)
            rows.append((w, label))
    # Flatten windows into a long-form frame (one row per sample) for CSV export,
    # and keep window-level features separately via extract_features().
    records = []
    for wid, (w, label) in enumerate(rows):
        for s in range(WINDOW):
            records.append({
                "window_id": wid, "sample": s, "label": label,
                "Va": w["Va"][s], "Vb": w["Vb"][s], "Vc": w["Vc"][s],
                "Ia": w["Ia"][s], "Ib": w["Ib"][s], "Ic": w["Ic"][s],
            })
    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------------------
# Feature extraction (works on synthetic windows AND on a real CSV in the
# same long format: window_id, Va, Vb, Vc, Ia, Ib, Ic, label)
# --------------------------------------------------------------------------

def extract_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    feature_names: list[str] = []
    X, y = [], []
    for _, grp in df.groupby("window_id", sort=True):
        feats: dict[str, float] = {}
        v_rms = []
        for ph in ["a", "b", "c"]:
            v = grp[f"V{ph}"].to_numpy(dtype=float)
            i = grp[f"I{ph}"].to_numpy(dtype=float)
            feats[f"V{ph}_rms"] = float(np.sqrt(np.mean(v ** 2)))
            feats[f"I{ph}_rms"] = float(np.sqrt(np.mean(i ** 2)))
            feats[f"V{ph}_std"] = float(np.std(v))
            feats[f"I{ph}_maxabs"] = float(np.max(np.abs(i)))
            v_rms.append(feats[f"V{ph}_rms"])
        v_rms_arr = np.array(v_rms)
        feats["voltage_unbalance"] = float(
            np.max(np.abs(v_rms_arr - v_rms_arr.mean())) / (v_rms_arr.mean() + 1e-9)
        )
        zero_seq = (grp["Va"] + grp["Vb"] + grp["Vc"]).to_numpy(dtype=float) / 3.0
        feats["zero_seq_rms"] = float(np.sqrt(np.mean(zero_seq ** 2)))
        if not feature_names:
            feature_names = list(feats.keys())
        X.append([feats[k] for k in feature_names])
        y.append(str(grp["label"].iloc[0]))
    return np.array(X), np.array(y), feature_names


# --------------------------------------------------------------------------
# Transparent baseline: nearest centroid on standardized features
# --------------------------------------------------------------------------

class NearestCentroid:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "NearestCentroid":
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0) + 1e-9
        Xs = (X - self.mu_) / self.sd_
        self.classes_ = sorted(set(y.tolist()))
        self.centroids_ = np.array([Xs[y == c].mean(axis=0) for c in self.classes_])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mu_) / self.sd_
        dists = np.linalg.norm(Xs[:, None, :] - self.centroids_[None, :, :], axis=2)
        return np.array([self.classes_[i] for i in np.argmin(dists, axis=1)])


def evaluate(X: np.ndarray, y: np.ndarray, seed: int = 7) -> float:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    split = int(0.75 * len(y))
    tr, te = idx[:split], idx[split:]
    clf = NearestCentroid().fit(X[tr], y[tr])
    pred = clf.predict(X[te])
    acc = float(np.mean(pred == y[te]))
    print(f"Synthetic hold-out accuracy: {acc:.3f}  "
          f"({int(np.sum(pred == y[te]))}/{len(te)} windows correct)")
    print("NOTE: synthetic data only — this does NOT claim accuracy on real grid data.")
    for label in LABELS:
        mask = y[te] == label
        if mask.sum():
            print(f"  {label:12s} {int(np.sum(pred[mask] == label))}/{int(mask.sum())} correct")
    return acc


def main() -> int:
    ap = argparse.ArgumentParser(description="Power-grid fault detection starter")
    ap.add_argument("--csv", help="real CSV in long format (window_id,Va,Vb,Vc,Ia,Ib,Ic,label)")
    ap.add_argument("--out", help="save a small synthetic sample CSV to this path")
    ap.add_argument("--n-per-label", type=int, default=60)
    args = ap.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
        needed = {"window_id", "Va", "Vb", "Vc", "Ia", "Ib", "Ic", "label"}
        missing = needed - set(df.columns)
        if missing:
            print(f"CSV is missing columns: {sorted(missing)}", file=sys.stderr)
            return 1
        print(f"Loaded {args.csv}: {df['window_id'].nunique()} windows")
    else:
        df = generate_dataset(n_per_label=args.n_per_label)
        print(f"Generated synthetic dataset: {df['window_id'].nunique()} windows "
              f"({args.n_per_label} per label x {len(LABELS)} labels)")

    X, y, names = extract_features(df)
    print(f"Features ({len(names)}): {', '.join(names)}")
    evaluate(X, y)

    if args.out:
        sample = df[df["window_id"] < 4]  # one window per label, small file
        sample.to_csv(args.out, index=False, quoting=csv.QUOTE_MINIMAL)
        print(f"Saved small sample ({len(sample)} rows) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
