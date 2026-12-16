"""
experiments.py ── 加強版評估（計畫 B）：讓結果「有根據、站得住」

五個實驗，各回答一個問題：
  1. 模型比較  ：8 種方法中誰最好？（用「驗證期」挑，用「測試期」報告，避免偷看考卷）
  2. 學習曲線  ：資料夠不夠？（訓練資料 2 週 ~ 11 個月，誤差是否還在下降）
  3. 滾動驗證  ：結果是不是運氣好？（時間序列交叉驗證，春夏秋冬各切 1 次，看平均與波動）
  4. 預測距離  ：預測越遠誤差多大？（15 / 30 / 60 分鐘）
  5. 消融實驗  ：每類特徵真的有用嗎？（拿掉一類特徵，看誤差增加多少）

指標（每個回答不同問題）：
  MAE   平均差多少（km/h 或 輛/5分鐘），最直觀
  RMSE  對大錯誤懲罰較重；RMSE 遠大於 MAE 代表偶爾會錯很多
  R2    模型解釋了實際值多少比例的變化，1 = 完美，0 = 跟猜平均值一樣
  WAPE  總誤差占總實際值的百分比；比 MAPE 穩定（MAPE 在半夜車很少時會爆大）
  Bias  平均（預測 - 實際）；正值 = 習慣性高估，負值 = 習慣性低估
  塞車預警（只用於車速）：把「車速低於 60 km/h」當作塞車
     Precision 模型說會塞時，真的塞的比例（誤報少不少）
     Recall    真的塞車時，模型有事先抓到的比例（漏報少不少）
     F1        兩者的綜合分數

輸出：outputs/experiments/*.csv 與 *.png，最後印出摘要
執行：python src/experiments.py --segments （與 clean_data.py 相同的 8 段，順序相同）
      只跑部分實驗：加上 --only compare learning cv horizon ablation 其中幾個
"""

import argparse
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from features import FEATURE_COLS, build_features

CONGESTION_KMH = 60

# 時間切分（2025 全年資料）：訓練 1/1~11/30、驗證 12/1~12/14、測試 12/15~12/31（測試期與舊版相同，方便比較）
# 都是「start 含、end 不含」。可用 --data-start / --valid-start / --test-start / --test-end 覆寫。
SPLIT = {"data_start": "2025-01-01", "valid_start": "2025-12-01", "test_start": "2025-12-15",
         "test_end": "2026-01-01"}
# 學習曲線：訓練期都結束在 valid_start，往回取這麼多天（超過資料範圍的會自動略過）
LEARNING_DAYS = [14, 30, 61, 91, 182, 334]
# 滾動驗證（擴展視窗）：(驗證開始, 測試開始, 測試結束)；訓練期 = data_start ~ 驗證開始，驗證 7 天
CV_FOLDS = [("2025-03-25", "2025-04-01", "2025-04-15"),
            ("2025-06-24", "2025-07-01", "2025-07-15"),
            ("2025-09-24", "2025-10-01", "2025-10-15"),
            ("2025-12-09", "2025-12-16", "2026-01-01")]
TARGETS = ["speed", "traffic"]
SVR_SAMPLE = 10000  # SVM 訓練時間隨資料量平方成長，只抽 1 萬筆訓練（報告需註明）

# 消融實驗的特徵分組
GROUPS = {
    "neighbors (up/downstream)": ["speed_up", "traffic_up", "speed_down", "traffic_down"],
    "last week same time": ["speed_lastweek", "traffic_lastweek"],
    "calendar (hour, weekday)": ["hour_sin", "hour_cos", "dow", "is_weekend"],
    "recent history (lag1-5, 1h mean)": [f"{v}_lag{k}" for v in ("speed", "traffic") for k in range(1, 6)]
    + ["speed_mean12", "traffic_mean12"],
}


# ---------------- 指標 ----------------

def full_metrics(y, p, target: str) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    sst = float(np.sum((y - y.mean()) ** 2))
    out = {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e**2))),
        "R2": float(1 - np.sum(e**2) / sst) if sst else float("nan"),
        "WAPE_%": float(np.sum(np.abs(e)) / np.sum(np.abs(y)) * 100),
        "Bias": float(np.mean(e)),
        "n": int(len(y)),
    }
    if target == "speed":
        actual, pred = np.less(y, CONGESTION_KMH), np.less(p, CONGESTION_KMH)
        tp = int(np.sum(np.logical_and(actual, pred)))
        prec = tp / pred.sum() if pred.sum() else float("nan")
        rec = tp / actual.sum() if actual.sum() else float("nan")
        out.update({"jam_precision": prec, "jam_recall": rec,
                    "jam_F1": 2 * prec * rec / (prec + rec) if (prec + rec) else float("nan"),
                    "jam_share_%": float(actual.mean() * 100)})
    return out


# ---------------- 資料切分 ----------------

def between(t: pd.Series, start: str, end: str) -> np.ndarray:
    """start 含、end 不含"""
    return np.logical_and(t.ge(pd.Timestamp(start)), t.lt(pd.Timestamp(end))).to_numpy()


def main_split(d: pd.DataFrame):
    """依 SPLIT 切成 (訓練, 驗證, 測試)"""
    sp = SPLIT
    return tuple(d[between(d["target_time"], a, b)] for a, b in
                 [(sp["data_start"], sp["valid_start"]), (sp["valid_start"], sp["test_start"]),
                  (sp["test_start"], sp["test_end"])])


def usable(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """答案存在、不是補出來的、且「現在」有值（讓所有方法比同一批資料）"""
    ok = np.logical_and(df[f"{target}_target"].notna(), df["target_imputed"].fillna(0).eq(0))
    ok = np.logical_and(ok, df[f"{target}_lag0"].notna())
    return df[ok]


# ---------------- 模型 ----------------

def sk_prep(cols):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), cols),
        ("seg", OneHotEncoder(handle_unknown="ignore"), ["segment"]),
    ])


def tree_x(df, cols, order):
    x = df[cols + ["segment"]].copy()
    x["segment"] = pd.Categorical(x["segment"], categories=order)
    return x


def fit_predict(name, tr, va, tests, target, cols, order):
    """訓練一個模型，回傳 (對 tests 中每個資料表的預測, 訓練秒數)。"""
    y_col = f"{target}_target"
    t0 = time.time()
    if name == "baseline_persistence":
        return [d[f"{target}_lag0"].to_numpy() for d in tests], 0.0
    if name == "baseline_last_week":
        return [d[f"{target}_lastweek"].fillna(d[f"{target}_lag0"]).to_numpy() for d in tests], 0.0
    if name in ("ridge", "decision_tree", "random_forest", "svm"):
        est = {
            "ridge": Ridge(alpha=1.0),
            "decision_tree": DecisionTreeRegressor(max_depth=12, min_samples_leaf=50, random_state=42),
            "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=20, max_features=0.5,
                                                   max_samples=0.5, n_jobs=-1, random_state=42),
            "svm": SVR(kernel="rbf", C=10.0, epsilon=1.0, cache_size=1000),
        }[name]
        model = Pipeline([("prep", sk_prep(cols)), ("model", est)])
        fit_df = tr.sample(min(SVR_SAMPLE, len(tr)), random_state=42) if name == "svm" else tr
        model.fit(fit_df[cols + ["segment"]], fit_df[y_col])
        secs = time.time() - t0
        return [model.predict(d[cols + ["segment"]]) for d in tests], secs
    if name == "lightgbm":
        model = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42,
                                  n_jobs=-1, verbose=-1)
        model.fit(tree_x(tr, cols, order), tr[y_col], eval_set=[(tree_x(va, cols, order), va[y_col])],
                  eval_metric="l1", callbacks=[lgb.early_stopping(50, verbose=False)])
        secs = time.time() - t0
        return [model.predict(tree_x(d, cols, order)) for d in tests], secs
    if name == "xgboost":
        model = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=8, min_child_weight=50,
                                 subsample=0.8, colsample_bytree=0.8, tree_method="hist", enable_categorical=True,
                                 early_stopping_rounds=50, eval_metric="mae", random_state=42, n_jobs=-1)
        model.fit(tree_x(tr, cols, order), tr[y_col], eval_set=[(tree_x(va, cols, order), va[y_col])],
                  verbose=False)
        secs = time.time() - t0
        return [model.predict(tree_x(d, cols, order)) for d in tests], secs
    raise ValueError(name)


MODELS = ["baseline_persistence", "baseline_last_week", "ridge", "decision_tree", "random_forest", "svm",
          "xgboost", "lightgbm"]


# ---------------- 實驗 ----------------

def exp_compare(data, order, out, log):
    rows, err_rows = [], []
    for target in TARGETS:
        d = usable(data, target)
        tr, va, te = main_split(d)
        for name in MODELS:
            (pv, pt), secs = fit_predict(name, tr, va, [va, te], target, FEATURE_COLS, order)
            for split, df, p in [("valid", va, pv), ("test", te, pt)]:
                rows.append({"target": target, "model": name, "split": split, "train_sec": round(secs, 1),
                             **full_metrics(df[f"{target}_target"], p, target)})
            if name == "lightgbm":
                e = te[["target_hour", "dow", "segment"]].copy()
                e["abs_err"] = np.abs(pt - te[f"{target}_target"].to_numpy())
                e["target"] = target
                err_rows.append(e)
            log.append(f"[compare] {target:7s} {name:22s} done ({secs:.1f}s)")
    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "1_model_comparison.csv", index=False)

    # 依「驗證期 MAE」挑模型（不看測試期）
    summary = []
    for target in TARGETS:
        v = res[np.logical_and(res["target"].eq(target), res["split"].eq("valid"))].sort_values("MAE")
        best = v.iloc[0]["model"]
        tmae = res[np.logical_and.reduce([res["target"].eq(target), res["split"].eq("test"), res["model"].eq(best)])]["MAE"].iloc[0]
        summary.append(f"{target}: best on VALID = {best}; its TEST MAE = {tmae:.3f}")

        piv = res[res["target"] == target].pivot(index="model", columns="split", values="MAE").loc[MODELS]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        piv[["valid", "test"]].plot.barh(ax=ax)
        ax.set_xlabel("MAE (km/h)" if target == "speed" else "MAE (vehicles / 5 min)")
        ax.set_title(f"Model comparison, {target}, 30 min ahead (selected on VALID)")
        fig.tight_layout()
        fig.savefig(out / f"1_model_comparison_{target}.png", dpi=130)
        plt.close(fig)

    # 誤差分析（LightGBM，測試期）
    err = pd.concat(err_rows)
    for key in ["target_hour", "segment", "dow"]:
        g = err.groupby(["target", key])["abs_err"].mean().unstack(0).round(3)
        g.to_csv(out / f"1_error_by_{key}.csv")
    g = err.groupby(["target", "target_hour"])["abs_err"].mean().unstack(0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, t in zip(axes, TARGETS):
        ax.bar(g.index, g[t])
        ax.set_title(f"LightGBM test MAE by hour ({t})")
        ax.set_xlabel("Hour of target time")
    fig.tight_layout()
    fig.savefig(out / "1_error_by_hour.png", dpi=130)
    plt.close(fig)
    return summary


def exp_learning(data, order, out, log):
    rows = []
    for target in TARGETS:
        d = usable(data, target)
        _, va, te = main_split(d)
        v0, d0 = pd.Timestamp(SPLIT["valid_start"]), pd.Timestamp(SPLIT["data_start"])
        max_days = (v0 - d0).days
        for days in sorted({x for x in LEARNING_DAYS if x < max_days} | {max_days}):
            start = str((v0 - pd.Timedelta(days=days)).date())
            tr = d[between(d["target_time"], start, SPLIT["valid_start"])]
            (pt,), _ = fit_predict("lightgbm", tr, va, [te], target, FEATURE_COLS, order)
            rows.append({"target": target, "train_days": days, "train_rows": len(tr),
                         **full_metrics(te[f"{target}_target"], pt, target)})
            log.append(f"[learning] {target} {days} days done")
    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "2_learning_curve.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, t in zip(axes, TARGETS):
        r = res[res["target"] == t]
        ax.plot(r["train_days"], r["MAE"], marker="o")
        ax.set_xscale("log")
        ax.set_xticks(r["train_days"], [str(x) for x in r["train_days"]])
        ax.set_title(f"Learning curve ({t})")
        ax.set_xlabel("Training days (log scale)")
        ax.set_ylabel("Test MAE")
    fig.tight_layout()
    fig.savefig(out / "2_learning_curve.png", dpi=130)
    plt.close(fig)
    return [f"{r.target}: {r.train_days} days -> test MAE {r.MAE:.3f}" for r in res.itertuples()]


def exp_cv(data, order, out, log):
    # 擴展視窗：每一折都只用「過去」訓練，預測緊接著的下一段；訓練期最後 7 天當驗證（early stopping）
    # 只保留完全落在資料範圍內的折
    folds = [f for f in CV_FOLDS if f[0] > SPLIT["data_start"] and f[2] <= SPLIT["test_end"]]
    rows = []
    for target in TARGETS:
        d = usable(data, target)
        for i, (va_start, te_start, te_end) in enumerate(folds, 1):
            tr = d[between(d["target_time"], SPLIT["data_start"], va_start)]
            va = d[between(d["target_time"], va_start, te_start)]
            te = d[between(d["target_time"], te_start, te_end)]
            for name in ["baseline_persistence", "lightgbm"]:
                (pt,), _ = fit_predict(name, tr, va, [te], target, FEATURE_COLS, order)
                rows.append({"target": target, "fold": i, "test_period": f"{te_start}~{te_end}", "model": name,
                             **full_metrics(te[f"{target}_target"], pt, target)})
            log.append(f"[cv] {target} fold {i} done")
    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "3_rolling_cv.csv", index=False)
    agg = res.groupby(["target", "model"])["MAE"].agg(["mean", "std"]).round(3)
    agg.to_csv(out / "3_rolling_cv_summary.csv")
    return [f"{t} {m}: MAE mean {r['mean']:.3f} +/- {r['std']:.3f} over {len(folds)} folds" for (t, m), r in agg.iterrows()]


def exp_horizon(raw, order, out, log):
    rows = []
    for steps in [3, 6, 12]:
        data = build_features(raw, order, horizon=steps)
        for target in TARGETS:
            d = usable(data, target)
            tr, va, te = main_split(d)
            for name in ["baseline_persistence", "lightgbm"]:
                (pt,), _ = fit_predict(name, tr, va, [te], target, FEATURE_COLS, order)
                rows.append({"target": target, "minutes_ahead": steps * 5, "model": name,
                             **full_metrics(te[f"{target}_target"], pt, target)})
            log.append(f"[horizon] {steps * 5} min {target} done")
    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "4_horizon.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, t in zip(axes, TARGETS):
        for m in ["baseline_persistence", "lightgbm"]:
            r = res[np.logical_and(res["target"].eq(t), res["model"].eq(m))]
            ax.plot(r["minutes_ahead"], r["MAE"], marker="o", label=m)
        ax.set_title(f"Error vs forecast horizon ({t})")
        ax.set_xlabel("Minutes ahead")
        ax.set_ylabel("Test MAE")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "4_horizon.png", dpi=130)
    plt.close(fig)
    return [f"{r.target} {r.minutes_ahead} min {r.model}: MAE {r.MAE:.3f}" for r in res.itertuples()]


def exp_ablation(data, order, out, log):
    rows = []
    for target in TARGETS:
        d = usable(data, target)
        tr, va, te = main_split(d)
        for group, drop in [("(none: all features)", [])] + list(GROUPS.items()):
            cols = [c for c in FEATURE_COLS if c not in drop]
            (pt,), _ = fit_predict("lightgbm", tr, va, [te], target, cols, order)
            rows.append({"target": target, "removed": group, **full_metrics(te[f"{target}_target"], pt, target)})
            log.append(f"[ablation] {target} without {group} done")
    res = pd.DataFrame(rows)
    full = res[res["removed"] == "(none: all features)"].set_index("target")["MAE"]
    res["MAE_increase_%"] = [(m / full[t] - 1) * 100 for t, m in zip(res["target"], res["MAE"])]
    res.round(4).to_csv(out / "5_ablation.csv", index=False)
    return [f"{t} without {g}: MAE {m:.3f} (change {c:+.1f}%)"
            for t, g, m, c in zip(res["target"], res["removed"], res["MAE"], res["MAE_increase_%"])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/segments_5min.csv")
    ap.add_argument("--segments", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/experiments")
    ap.add_argument("--only", nargs="*", default=["compare", "learning", "cv", "horizon", "ablation"])
    for k, v in SPLIT.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v, help=f"預設 {v}（不含 end）")
    args = ap.parse_args()
    for k in SPLIT:
        SPLIT[k] = getattr(args, k)
    print(f"split: train {SPLIT['data_start']}~{SPLIT['valid_start']}, valid ~{SPLIT['test_start']}, "
          f"test ~{SPLIT['test_end']} (end exclusive)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    order = [s.replace("-", "->") for s in args.segments]
    raw = pd.read_csv(args.input, parse_dates=["time"])
    data = build_features(raw, order)
    log, summary = [], []
    steps = {"compare": lambda: exp_compare(data, order, out, log),
             "learning": lambda: exp_learning(data, order, out, log),
             "cv": lambda: exp_cv(data, order, out, log),
             "horizon": lambda: exp_horizon(raw, order, out, log),
             "ablation": lambda: exp_ablation(data, order, out, log)}
    for key in args.only:
        t0 = time.time()
        summary.append(f"== {key} ==")
        summary += steps[key]()
        summary.append(f"({time.time() - t0:.0f} s)")
        print("\n".join(log))
        log.clear()
    (out / "summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
