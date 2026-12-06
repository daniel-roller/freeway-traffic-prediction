"""
explore_gantries.py ── 第三階段 步驟 1：看看有哪些「路段」，好挑選要分析的區間

為什麼需要這一步？
    全台有幾百個門架，我們只分析其中一小段（見規劃書）。要先看實際資料，
    才知道門架編號、哪些路段相鄰，不能憑空假設。

M05A 的一列代表「上游門架 → 下游門架」這一段路的車速，
所以「路段」就是 (gantry_from, gantry_to) 這一組。

門架編號格式（如 01F0339N）：國道編號 01 ＋ F ＋ 4 位數里程 ＋ 方向。
里程單位推測為 0.1 公里（0339 ≈ 33.9K）。這一點請對照輸出結果自行檢查是否合理。

執行：
    python src/explore_gantries.py --file data/raw/M05A/M05A_20251001.csv --freeway 01
"""

import argparse
from pathlib import Path

import pandas as pd

from common import M05A_COLS, read_daily_csv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="任一天的 M05A 每日檔")
    ap.add_argument("--freeway", default="01", help="國道編號，例如 01 代表國道1號")
    ap.add_argument("--top", type=int, default=400, help="最多印幾列")
    args = ap.parse_args()

    df = read_daily_csv(Path(args.file), M05A_COLS)
    df = df[df["gantry_from"].str.startswith(args.freeway + "F")]

    # 只看小客車(31)，且有車通過的紀錄，避免被 0 值干擾
    car = df[(df["vehicle_type"] == 31) & (df["traffic"] > 0) & (df["speed"] > 0)]
    seg = (
        car.groupby(["gantry_from", "gantry_to"])
        .agg(slots=("time", "nunique"), avg_speed=("speed", "mean"), avg_traffic=("traffic", "mean"))
        .reset_index()
    )
    seg["direction"] = seg["gantry_from"].str[-1]
    seg["mile_from"] = seg["gantry_from"].str[3:7].astype(int) / 10
    seg["mile_to"] = seg["gantry_to"].str[3:7].astype(int) / 10
    seg["length_km"] = (seg["mile_to"] - seg["mile_from"]).abs()
    seg = seg.sort_values(["direction", "mile_from"]).round(1)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", args.top)
    print(f"國道 {args.freeway} 共 {len(seg)} 個路段（slots = 該天有資料的 5 分鐘數，最多 288）")
    print(seg.head(args.top).to_string(index=False))


if __name__ == "__main__":
    main()
