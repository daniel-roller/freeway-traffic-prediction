"""
common.py ── 各程式共用的設定

TDCS 的 CSV「沒有表頭」，所以要自己指定欄位名稱（這是實際下載後確認過的格式）：
    M05A 例：2026/11/01 00:00,01F0017N,01F0005N,31,94,47
    M03A 例：2026-11-01 00:00,01F0005N,N,31,52
"""

from pathlib import Path

import pandas as pd

M05A_COLS = ["time", "gantry_from", "gantry_to", "vehicle_type", "speed", "traffic"]
M03A_COLS = ["time", "gantry", "direction", "vehicle_type", "traffic"]

# 車種代碼：31 小客車、32 小貨車、41 大客車、42 大貨車、5 聯結車
VEHICLE_TYPES = [31, 32, 41, 42, 5]


def read_daily_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    """讀一個「每日合併檔」。兩種日期格式（斜線/橫線）pandas 都能解析。"""
    df = pd.read_csv(path, header=None, names=columns)
    df["time"] = pd.to_datetime(df["time"], format="mixed", errors="coerce")
    return df


def daily_files(raw_dir: Path, dataset: str, start: str, end: str) -> list[Path]:
    """列出 raw_dir/dataset 底下、日期在 start~end（含）之間的每日檔，依日期排序。"""
    s, e = start.replace("-", ""), end.replace("-", "")
    files = sorted((raw_dir / dataset).glob(f"{dataset}_*.csv"))
    return [f for f in files if s <= f.stem.split("_")[1] <= e]
