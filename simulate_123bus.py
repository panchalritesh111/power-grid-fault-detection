#!/usr/bin/env python3
"""
IEEE 123-bus fault simulation skeleton for Power-Grid Fault Detection (Paper 2).

STATUS: DRAFT — prepared 2026-12-02, NOT yet run on the real feeder.
- OpenDSS is not installed in the environment where this was drafted, and the
  IEEE 123-bus feeder files have not been downloaded yet (see DATASETS.md).
- No accuracy on simulated or real data is claimed here. The starter
  `fault_detector.py` remains synthetic-only (54/60 on synthetic hold-out).
- What IS tested: `--dry-run` (writes the OpenDSS command script + case
  manifest without OpenDSS) and `--self-test` (monitor-CSV -> window-CSV
  converter round-trip through `fault_detector.extract_features`).

Purpose
-------
Generate labelled three-phase windows (normal / slg / ll / three_phase) by
simulating faults on the IEEE 123-bus test feeder with OpenDSS, then export
them in the exact long-form CSV that `fault_detector.py --csv` expects:
    window_id,sample,label,Va,Vb,Vc,Ia,Ib,Ic

Planned flow (after Ritesh confirms the 123-bus-first route in DATASETS.md):
1. Download the 123-bus feeder files from IEEE PES Test Feeders:
   https://cmte.ieee.org/pes-testfeeders/resources/
2. Install an OpenDSS Python binding (e.g. `pip install opendssdirect.py`
   or `dss-python`) — only needed for `--run`, not for `--dry-run`.
3. Verify the bus names in FAULT_BUSES below against the actual feeder file
   (the defaults are placeholders from the published 123-bus topology and
   MUST be checked before any run is reported).
4. Run fault cases, export monitor CSVs, convert to windows, and only then
   report results from runs actually performed.

Usage
-----
    python3 simulate_123bus.py --dry-run --out-dir /tmp/pg123
    python3 simulate_123bus.py --self-test
    python3 simulate_123bus.py --run --feeder path/to/IEEE123Master.dss \
        --out-dir /tmp/pg123          # needs OpenDSS binding + feeder files
    python3 simulate_123bus.py --convert monitor_export.csv \
        --label slg --out windows.csv # monitor CSV -> fault_detector format
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["normal", "slg", "ll", "three_phase"]
WINDOW = 200  # samples per window; matches fault_detector.py

# TODO-verify: representative buses from the published IEEE 123-bus topology.
# Confirm every name against the downloaded feeder .dss before a real run;
# a wrong bus name must fail loudly in OpenDSS, never silently relabel data.
FAULT_BUSES = ["150", "160", "250", "300", "450"]

# Fault resistance sweep (ohms) — one case per (bus, type, resistance).
FAULT_RESISTANCES = [0.1, 1.0, 10.0]

# Monitor export column names this converter expects by default.
# OpenDSS monitor CSVs vary by mode; override with --columns if needed.
DEFAULT_COLUMNS = {"Va": "Va", "Vb": "Vb", "Vc": "Vc",
                   "Ia": "Ia", "Ib": "Ib", "Ic": "Ic"}


@dataclass
class FaultCase:
    case_id: int
    label: str          # normal | slg | ll | three_phase
    bus: str
    resistance: float   # ohms; ignored for normal


def build_cases(buses: list[str] | None = None) -> list[FaultCase]:
    """One normal case per bus + SLG/LL/three-phase x resistance sweep."""
    buses = buses or FAULT_BUSES
    cases: list[FaultCase] = []
    cid = 0
    for bus in buses:
        cases.append(FaultCase(cid, "normal", bus, 0.0)); cid += 1
        for label in ("slg", "ll", "three_phase"):
            for r in FAULT_RESISTANCES:
                cases.append(FaultCase(cid, label, bus, r)); cid += 1
    return cases


def opendss_commands(case: FaultCase, feeder_dss: str) -> str:
    """
    OpenDSS command script for one case (text only; --dry-run writes these).

    Fault element syntax follows the OpenDSS Fault object: phases + bus
    connections select SLG (1 phase to ground), LL (2 phases), or
    three-phase. Waveform capture uses a Monitor on the faulted bus line;
    the exact monitor mode must be confirmed on the first real run.
    """
    lines = [
        f"Compile {feeder_dss}",
        "Set VoltageBases=[115, 4.16, 0.48]",
        "CalcVoltageBases",
        f"New Monitor.mon_case{case.case_id} Element=Line.L{case.bus} Terminal=1 Mode=0",
    ]
    if case.label == "slg":
        lines.append(
            f"New Fault.f{case.case_id} Phases=1 Bus1={case.bus}.1 Bus2={case.bus}.0 "
            f"R={case.resistance} BaseFreq=60")
    elif case.label == "ll":
        lines.append(
            f"New Fault.f{case.case_id} Phases=2 Bus1={case.bus}.1.2 Bus2={case.bus}.2.1 "
            f"R={case.resistance} BaseFreq=60")
    elif case.label == "three_phase":
        lines.append(
            f"New Fault.f{case.case_id} Phases=3 Bus1={case.bus}.1.2.3 Bus2={case.bus}.1.2.3 "
            f"R={case.resistance} BaseFreq=60")
    lines += [
        "Set Mode=Snapshot",
        "Solve",
        f"Export Monitor mon_case{case.case_id}",
    ]
    return "\n".join(lines) + "\n"


def monitor_csv_to_windows(monitor_csv: str | Path, label: str,
                           columns: dict[str, str] | None = None,
                           window: int = WINDOW,
                           start_window_id: int = 0) -> pd.DataFrame:
    """
    Convert one monitor export (time-ordered Va..Ic samples) into the
    long-form window CSV fault_detector.py expects. Trailing partial
    windows are dropped, never padded — padding would invent samples.
    """
    if label not in LABELS:
        raise ValueError(f"unknown label: {label}")
    cols = columns or DEFAULT_COLUMNS
    df = pd.read_csv(monitor_csv)
    missing = [src for src in cols.values() if src not in df.columns]
    if missing:
        raise ValueError(f"monitor CSV missing columns: {missing} "
                         f"(has: {list(df.columns)})")
    n_windows = len(df) // window
    if n_windows == 0:
        raise ValueError(f"only {len(df)} samples; need >= {window} for one window")
    records = []
    for w in range(n_windows):
        chunk = df.iloc[w * window:(w + 1) * window]
        for s, (_, row) in enumerate(chunk.iterrows()):
            rec = {"window_id": start_window_id + w, "sample": s, "label": label}
            for target, source in cols.items():
                rec[target] = float(row[source])
            records.append(rec)
    return pd.DataFrame.from_records(records)


def self_test(tmp_dir: Path) -> int:
    """
    Round-trip test without OpenDSS: build a fake monitor CSV from
    fault_detector's synthetic generator, convert it back to windows, and
    verify extract_features sees the right windows/labels. Proves the
    converter + format only — NOT any real-data accuracy.
    """
    sys.path.insert(0, str(Path(__file__).parent))
    import fault_detector as fd  # local starter module

    rng = np.random.default_rng(123)
    frames = []
    wid = 0
    for label in LABELS:
        w = fd.generate_window(rng, label)
        mon = pd.DataFrame({k: w[k] for k in ["Va", "Vb", "Vc", "Ia", "Ib", "Ic"]})
        mon_path = tmp_dir / f"monitor_{label}.csv"
        mon.to_csv(mon_path, index=False)
        frames.append(monitor_csv_to_windows(mon_path, label, start_window_id=wid))
        wid += 1
    windows = pd.concat(frames, ignore_index=True)
    X, y, names = fd.extract_features(windows)
    assert X.shape[0] == len(LABELS), f"expected {len(LABELS)} windows, got {X.shape[0]}"
    assert sorted(set(y.tolist())) == sorted(LABELS), f"labels mismatch: {y}"
    print(f"self-test OK: {X.shape[0]} windows, {len(names)} features, "
          f"labels {sorted(set(y.tolist()))}")
    print("NOTE: synthetic round-trip only — no real-data claim.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="IEEE 123-bus fault simulation skeleton (draft)")
    ap.add_argument("--dry-run", action="store_true",
                    help="write OpenDSS command scripts + case manifest, no OpenDSS needed")
    ap.add_argument("--self-test", action="store_true",
                    help="converter round-trip test on synthetic data")
    ap.add_argument("--run", action="store_true",
                    help="actually run OpenDSS (needs binding + feeder files)")
    ap.add_argument("--convert", metavar="MONITOR_CSV",
                    help="convert one monitor export to window CSV")
    ap.add_argument("--label", default="normal", choices=LABELS)
    ap.add_argument("--out", help="output CSV for --convert")
    ap.add_argument("--feeder", default="IEEE123Master.dss",
                    help="path to the 123-bus master .dss (for --run/--dry-run text)")
    ap.add_argument("--out-dir", default="/tmp/pg123")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)

    if args.self_test:
        out_dir.mkdir(parents=True, exist_ok=True)
        return self_test(out_dir)

    if args.convert:
        if not args.out:
            print("--convert needs --out", file=sys.stderr)
            return 2
        windows = monitor_csv_to_windows(args.convert, args.label)
        windows.to_csv(args.out, index=False, quoting=csv.QUOTE_MINIMAL)
        print(f"Wrote {windows['window_id'].nunique()} windows "
              f"({len(windows)} rows, label={args.label}) to {args.out}")
        return 0

    cases = build_cases()

    if args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = pd.DataFrame([vars(c) for c in cases])
        manifest.to_csv(out_dir / "case_manifest.csv", index=False)
        for case in cases:
            (out_dir / f"case_{case.case_id:03d}_{case.label}_bus{case.bus}.dss").write_text(
                opendss_commands(case, args.feeder))
        print(f"dry-run: {len(cases)} cases "
              f"({len(FAULT_BUSES)} buses x (1 normal + 3 fault types x "
              f"{len(FAULT_RESISTANCES)} resistances)) -> {out_dir}")
        print("Bus names are TODO-verify placeholders; confirm against the "
              "downloaded feeder before any real run.")
        return 0

    if args.run:
        try:
            import opendssdirect as dss  # noqa: F401
        except ImportError:
            print("OpenDSS Python binding not installed. Install e.g. "
                  "`pip install opendssdirect.py`, download the IEEE 123-bus "
                  "feeder files (see DATASETS.md), verify FAULT_BUSES, then "
                  "re-run. Nothing was simulated.", file=sys.stderr)
            return 1
        print("OpenDSS binding found, but the run loop is intentionally not "
              "enabled in this draft: verify bus names + monitor mode on the "
              "first supervised run before batching cases.", file=sys.stderr)
        return 1

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
