"""
eval_2026.py -- final validation on 2026-11 (an independent, cross-year test).

The models were trained on 2025-10..11 and NOT retrained. We clean 2026-11 with clean_data.py into
data/processed_2026 (so the 2025 results are not overwritten), load the saved models and evaluate.
Evaluation starts on 2026-11-08 because the last-week feature needs the previous 7 days.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import FEATURE_COLS, build_features


def metrics(y, p) -> dict:
    err = np.asarray(p) - np.asarray(y)
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err**2))), "n": int(len(y))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed_2026/segments_5min.csv")
    ap.add_argument("--segments", nargs="+", required=True)
    ap.add_argument("--from-date", default="2026-11-08")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    order = [s.replace("-", "->") for s in args.segments]
    raw = pd.read_csv(args.input, parse_dates=["time"])
    data = build_features(raw, order)
    data = data[data["target_time"].ge(pd.Timestamp(args.from_date))]

    results = []
    for target in ["speed", "traffic"]:
        y_col = f"{target}_target"
        ok = np.logical_and(data[y_col].notna(), data["target_imputed"].fillna(0).eq(0))
        te = data[ok]
        p_persist = te[f"{target}_lag0"]
        p_week = te[f"{target}_lastweek"].fillna(p_persist)
        rows = p_persist.notna()
        te, p_persist, p_week = te[rows], p_persist[rows], p_week[rows]

        ridge = joblib.load(Path(args.models) / f"{target}_ridge.joblib")
        gbm = joblib.load(Path(args.models) / f"{target}_lgbm.joblib")
        x = te[FEATURE_COLS + ["segment"]].copy()
        p_ridge = ridge.predict(x)
        x["segment"] = pd.Categorical(x["segment"], categories=order)
        p_gbm = gbm.predict(x)

        peak = np.logical_and(te["dow"].lt(5), te["target_hour"].isin([7, 8, 17, 18])).to_numpy()
        for name, p in [("baseline_persistence", p_persist), ("baseline_last_week", p_week),
                        ("ridge", p_ridge), ("lightgbm", p_gbm)]:
            p = np.asarray(p)
            for scope, mask in [("all", np.ones(len(te), bool)), ("weekday_peak", peak)]:
                results.append({"target": target, "model": name, "scope": scope,
                                **metrics(te[y_col].to_numpy()[mask], p[mask])})

    res = pd.DataFrame(results).round(3)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    res.to_csv(out / "metrics_2026-11.csv", index=False)
    pd.set_option("display.width", 160)
    print(res.to_string(index=False))

    old = out / "metrics.csv"
    if old.exists():
        m25 = pd.read_csv(old)
        cmp = res.merge(m25, on=["target", "model", "scope"], suffixes=("_2026-11", "_2025-12"))
        cmp = cmp[cmp["model"].isin(["baseline_persistence", "lightgbm"])]
        print("2025-12 test period vs 2026-11 (MAE):")
        print(cmp[["target", "model", "scope", "MAE_2025-12", "MAE_2026-11"]].to_string(index=False))


if __name__ == "__main__":
    main()
