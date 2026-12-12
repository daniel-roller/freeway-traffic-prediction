"""
train_models.py -- stage 4: train and evaluate forecasting models (30 min ahead speed and traffic).

Time-based split (never shuffle): train / valid / test.
Defaults (2025 full year): train = data start ~ 2025-11-30, valid = 12-01 ~ 12-14, test = 12-15 ~ 12-31.
Compared: baseline persistence, baseline same-time-last-week, Ridge, LightGBM.
Metrics: MAE, RMSE, overall and weekday peak hours (7-8, 17-18 target hour).
Outputs: outputs/metrics.csv, outputs/predictions_test.csv, outputs/figures/5_*.png 6_*.png, models/*.joblib
Run: python src/train_models.py --segments <same order as clean_data.py>
"""

import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import FEATURE_COLS, build_features


def metrics(y, p) -> dict:
    err = np.asarray(p) - np.asarray(y)
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err**2))), "n": int(len(y))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/segments_5min.csv")
    ap.add_argument("--segments", nargs="+", required=True)
    ap.add_argument("--train-end", default="2025-11-30")
    ap.add_argument("--valid-end", default="2025-12-14")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--models", default="models")
    args = ap.parse_args()

    out, fig_dir, model_dir = Path(args.out), Path(args.out) / "figures", Path(args.models)
    for d in (out, fig_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    order = [s.replace("-", "->") for s in args.segments]
    raw = pd.read_csv(args.input, parse_dates=["time"])
    data = build_features(raw, order)

    t = data["target_time"]
    train_end = pd.Timestamp(args.train_end) + pd.Timedelta(days=1)
    valid_end = pd.Timestamp(args.valid_end) + pd.Timedelta(days=1)
    data["split"] = np.where(t < train_end, "train", np.where(t < valid_end, "valid", "test"))

    results, preds = [], None
    for target in ["speed", "traffic"]:
        y_col = f"{target}_target"
        ok = data[y_col].notna() & (data["target_imputed"].fillna(0) == 0)
        d = data[ok]
        tr, va, te = (d[d["split"] == s] for s in ["train", "valid", "test"])
        print(f"[{target}] train={len(tr)} valid={len(va)} test={len(te)}")

        p_persist = te[f"{target}_lag0"]
        p_week = te[f"{target}_lastweek"].fillna(p_persist)
        valid_rows = p_persist.notna()
        te = te[valid_rows]
        p_persist, p_week = p_persist[valid_rows], p_week[valid_rows]

        num_cols = FEATURE_COLS
        ridge = Pipeline([
            ("prep", ColumnTransformer([
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("seg", OneHotEncoder(handle_unknown="ignore"), ["segment"]),
            ])),
            ("model", Ridge(alpha=1.0)),
        ])
        ridge.fit(tr[num_cols + ["segment"]], tr[y_col])
        p_ridge = ridge.predict(te[num_cols + ["segment"]])

        def prep(df):
            x = df[FEATURE_COLS + ["segment"]].copy()
            x["segment"] = pd.Categorical(x["segment"], categories=order)
            return x

        gbm = lgb.LGBMRegressor(
            n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1,
        )
        gbm.fit(prep(tr), tr[y_col], eval_set=[(prep(va), va[y_col])], eval_metric="l1",
                callbacks=[lgb.early_stopping(50, verbose=False)])
        p_gbm = gbm.predict(prep(te))
        print(f"[{target}] LightGBM trees used: {gbm.best_iteration_}")

        joblib.dump(ridge, model_dir / f"{target}_ridge.joblib")
        joblib.dump(gbm, model_dir / f"{target}_lgbm.joblib")

        peak = (te["dow"] < 5) & te["target_hour"].isin([7, 8, 17, 18])
        for name, p in [("baseline_persistence", p_persist), ("baseline_last_week", p_week),
                        ("ridge", p_ridge), ("lightgbm", p_gbm)]:
            p = np.asarray(p)
            for scope, mask in [("all", np.ones(len(te), bool)), ("weekday_peak", peak.to_numpy())]:
                results.append({"target": target, "model": name, "scope": scope,
                                **metrics(te[y_col].to_numpy()[mask], p[mask])})

        p_df = te[["origin_time", "target_time", "segment", y_col]].rename(columns={y_col: "y_true"}).copy()
        p_df["target"] = target
        p_df["pred_persistence"], p_df["pred_last_week"] = p_persist.to_numpy(), p_week.to_numpy()
        p_df["pred_ridge"], p_df["pred_lightgbm"] = p_ridge, p_gbm
        preds = p_df if preds is None else pd.concat([preds, p_df], ignore_index=True)

        imp = pd.Series(gbm.feature_importances_, index=FEATURE_COLS + ["segment"]).sort_values()
        fig, ax = plt.subplots(figsize=(7, 7))
        imp.plot.barh(ax=ax)
        ax.set_title(f"LightGBM feature importance ({target})")
        fig.tight_layout()
        fig.savefig(fig_dir / f"5_feature_importance_{target}.png", dpi=130)
        plt.close(fig)

    res = pd.DataFrame(results).round(3)
    res.to_csv(out / "metrics.csv", index=False)
    preds.to_csv(out / "predictions_test.csv", index=False)
    pd.set_option("display.width", 160)
    print(res.to_string(index=False))

    s0 = order[len(order) // 2]
    sub = preds[(preds["target"] == "speed") & (preds["segment"] == s0)].sort_values("target_time").tail(288 * 3)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sub["target_time"], sub["y_true"], label="actual", lw=1.5)
    ax.plot(sub["target_time"], sub["pred_lightgbm"], label="LightGBM", lw=1)
    ax.plot(sub["target_time"], sub["pred_persistence"], label="persistence", lw=1, alpha=0.6)
    ax.set_ylabel("Speed (km/h)")
    ax.set_title(f"30-min-ahead speed, {s0}, last 3 test days")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "6_pred_vs_actual.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
