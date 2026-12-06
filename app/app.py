"""
app.py ── 第五、六階段：Flask 後端（網頁伺服器 + API）

架構：
    瀏覽器 (static/index.html + Chart.js)  --HTTP/JSON-->  Flask API (本檔)
                                                             ├─ SQLite (data/traffic.db)：歷史資料與評估指標
                                                             └─ 已訓練的 LightGBM 模型 (models/*.joblib)：即時預測

【整合重點】/api/forecast 不是去讀「事先算好的預測表」，而是：
    從資料庫取出歷史資料 → 用 features.py 產生特徵 → 載入模型即時預測。
    這樣前端、資料庫、機器學習模型才是真正串在一起。

API 清單：
    GET /api/info                    資料日期範圍、訓練/驗證/測試期界線
    GET /api/segments                路段清單
    GET /api/segment_summary         各路段平均車速與車流
    GET /api/profile?segment=        一天的平均變化（平日/週末）
    GET /api/heatmap?segment=        星期 × 小時 平均車速
    GET /api/day?segment=&date=      某天實際車流/車速
    GET /api/forecast?segment=&date= 某天「30 分鐘前預測」vs 實際（即時用模型算）
    GET /api/metrics                 模型評估指標

執行（專案根目錄下）：
    python app/app.py        然後用瀏覽器開 http://localhost:5000
"""

import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import FEATURE_COLS, build_features  # noqa: E402

DB_PATH = ROOT / "data" / "traffic.db"
MODEL_DIR = ROOT / "models"
VALID_START, TEST_START = "2025-12-01", "2025-12-15"  # 與 train_models.py 的切分一致

app = Flask(__name__, static_folder=str(ROOT / "app" / "static"))


def load_all():
    con = sqlite3.connect(DB_PATH)
    segs = pd.read_sql("SELECT * FROM segments ORDER BY seq", con)
    obs = pd.read_sql("SELECT * FROM observations", con, parse_dates=["time"])
    metrics = pd.read_sql("SELECT * FROM metrics", con)
    con.close()
    order = segs["segment"].tolist()
    feats = build_features(obs, order)
    feats["date"] = feats["target_time"].dt.strftime("%Y-%m-%d")
    obs["date"] = obs["time"].dt.strftime("%Y-%m-%d")
    obs["hour"] = obs["time"].dt.hour
    obs["dow"] = obs["time"].dt.day_of_week
    models = {t: joblib.load(MODEL_DIR / f"{t}_lgbm.joblib") for t in ["speed", "traffic"]}
    return segs, obs, metrics, order, feats, models


SEGS, OBS, METRICS, ORDER, FEATS, MODELS = load_all()


def clean(values):
    """NaN 不能轉成 JSON，換成 None（前端會顯示成斷線）。"""
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else v for v in values]


def pick(df, segment):
    return df if segment in (None, "", "all") else df[df["segment"] == segment]


def split_of(date: str) -> str:
    return "test" if date >= TEST_START else ("valid" if date >= VALID_START else "train")


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/info")
def info():
    return jsonify(min_date=OBS["date"].min(), max_date=OBS["date"].max(),
                   valid_start=VALID_START, test_start=TEST_START)


@app.get("/api/segments")
def segments():
    return jsonify(SEGS.replace({np.nan: None}).to_dict(orient="records"))


@app.get("/api/segment_summary")
def segment_summary():
    d = OBS.dropna(subset=["speed", "traffic"])
    rows = []
    for s in ORDER:
        x = d[d["segment"] == s]
        rows.append({"segment": s, "speed": float((x["speed"] * x["traffic"]).sum() / x["traffic"].sum()),
                     "traffic": float(OBS.loc[OBS["segment"] == s, "traffic"].mean())})
    return jsonify(rows)


@app.get("/api/profile")
def profile():
    d = pick(OBS, request.args.get("segment")).copy()
    d["hour_f"] = d["time"].dt.hour + d["time"].dt.minute // 15 * 0.25  # 每 15 分鐘一格，曲線較平滑
    d["daytype"] = np.where(d["dow"] >= 5, "weekend", "weekday")
    g = d.groupby(["daytype", "hour_f"]).agg(speed=("speed", "mean"), traffic=("traffic", "mean")).reset_index()
    out = {}
    for t, sub in g.groupby("daytype"):
        out[t] = {"hour": sub["hour_f"].tolist(), "speed": clean(sub["speed"].round(2).tolist()),
                  "traffic": clean(sub["traffic"].round(2).tolist())}
    return jsonify(out)


@app.get("/api/heatmap")
def heatmap():
    d = pick(OBS, request.args.get("segment"))
    m = d.pivot_table(index="dow", columns="hour", values="speed", aggfunc="mean").reindex(
        index=range(7), columns=range(24))
    return jsonify(z=[clean(r) for r in m.round(1).values.tolist()])


@app.get("/api/day")
def day():
    d = pick(OBS, request.args.get("segment"))
    d = d[d["date"] == request.args.get("date")].groupby("time").agg(
        speed=("speed", "mean"), traffic=("traffic", "mean")).reset_index()
    return jsonify(time=d["time"].dt.strftime("%H:%M").tolist(), speed=clean(d["speed"].round(1).tolist()),
                   traffic=clean(d["traffic"].round(1).tolist()))


@app.get("/api/forecast")
def forecast():
    segment, date = request.args.get("segment"), request.args.get("date")
    if segment not in ORDER:
        return jsonify(error="unknown segment"), 400
    f = FEATS[(FEATS["segment"] == segment) & (FEATS["date"] == date)].sort_values("target_time")
    if f.empty:
        return jsonify(error="no data for this date"), 404
    x = f[FEATURE_COLS + ["segment"]].copy()
    x["segment"] = pd.Categorical(x["segment"], categories=ORDER)
    out = {"target_time": f["target_time"].dt.strftime("%H:%M").tolist(), "split": split_of(date)}
    for t in ["speed", "traffic"]:
        out[t] = {
            "actual": clean(f[f"{t}_target"].round(1).tolist()),
            "model": clean(np.round(MODELS[t].predict(x), 1).tolist()),    # 即時用 LightGBM 預測
            "persistence": clean(f[f"{t}_lag0"].round(1).tolist()),         # 基準：沿用現況
        }
        a, p = f[f"{t}_target"].to_numpy(), MODELS[t].predict(x)
        ok = ~np.isnan(a) & (f["target_imputed"].fillna(0).to_numpy() == 0)
        out[t]["mae_model"] = float(np.mean(np.abs(a[ok] - p[ok]))) if ok.any() else None
        base = f[f"{t}_lag0"].to_numpy()
        ok2 = ok & ~np.isnan(base)
        out[t]["mae_persistence"] = float(np.mean(np.abs(a[ok2] - base[ok2]))) if ok2.any() else None
    return jsonify(out)


@app.get("/api/metrics")
def metrics():
    return jsonify(METRICS.to_dict(orient="records"))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
