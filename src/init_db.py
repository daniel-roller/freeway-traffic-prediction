"""
init_db.py ── 第五階段 步驟 1：建立 SQLite 資料庫

為什麼用 SQLite？
    它是「一個檔案就是一個資料庫」，不用安裝伺服器，Python 內建支援，
    很適合學生專題。SQL 語法與 MySQL/PostgreSQL 大致相同，之後要換也容易。

資料表設計：
    segments      路段基本資料：路段編號、起訖門架、里程、順序
    observations  每個路段每 5 分鐘的實際車流量與車速（清理後）
    predictions   測試期的模型預測結果（LightGBM、Ridge、兩個基準）
    metrics       各模型的評估指標（MAE、RMSE）

執行：
    python src/init_db.py --segments <與 clean_data.py 相同順序的路段>
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd


def mile(g: str):
    """門架編號里程：01F0339N -> 33.9（單位 km，每 0.1 公里一位）。格式不符時回傳 None。"""
    try:
        return int(g[3:7]) / 10
    except (ValueError, IndexError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", nargs="+", required=True)
    ap.add_argument("--obs", default="data/processed/segments_5min.csv")
    ap.add_argument("--pred", default="outputs/predictions_test.csv")
    ap.add_argument("--metrics", default="outputs/metrics.csv")
    ap.add_argument("--db", default="data/traffic.db")
    args = ap.parse_args()

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    if Path(args.db).exists():
        Path(args.db).unlink()  # 每次重建，確保資料與檔案一致
    con = sqlite3.connect(args.db)

    seg_rows = []
    for i, s in enumerate(args.segments):
        a, b = s.split("-")
        seg_rows.append({"segment": f"{a}->{b}", "seq": i, "gantry_from": a, "gantry_to": b,
                         "mile_from": mile(a), "mile_to": mile(b)})
    pd.DataFrame(seg_rows).to_sql("segments", con, index=False)

    obs = pd.read_csv(args.obs, parse_dates=["time"])
    obs["segment"] = obs["gantry_from"] + "->" + obs["gantry_to"]
    obs["time"] = obs["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    obs.to_sql("observations", con, index=False)
    con.execute("CREATE INDEX idx_obs ON observations(segment, time)")

    pred = pd.read_csv(args.pred)
    pred.to_sql("predictions", con, index=False)
    con.execute("CREATE INDEX idx_pred ON predictions(segment, target, target_time)")

    pd.read_csv(args.metrics).to_sql("metrics", con, index=False)
    con.commit()
    for t in ["segments", "observations", "predictions", "metrics"]:
        print(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0], "rows")
    con.close()
    print(f"資料庫已建立：{args.db}")


if __name__ == "__main__":
    main()
