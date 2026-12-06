"""
features.py ── 把「路段 × 5 分鐘」的清理資料，轉成機器學習用的「特徵表」

機器學習的基本概念（給初學者）：
    - 特徵 (feature)：模型的「輸入」，也就是預測時手上已經有的資訊
    - 目標 (target)：模型要預測的「答案」，這裡是「30 分鐘後」的車速與車流量
    - 一列資料 = 「在時間 t，預測 t+30 分鐘」的一個例子

【資料洩漏 (data leakage) 的防範】
    所有特徵只能使用「時間 t 以前（含 t）」已經發生的資料。
    實作上，往過去看用 shift(正數)，答案才用 shift(負數)。
    唯一看起來像「未來」的是「上週同一時段」：t+30 分鐘的上週同時刻，
    其實是 7 天前，在時間 t 時早已發生，所以不算洩漏。

特徵清單：
    speed_lag0..5 / traffic_lag0..5   現在與過去 25 分鐘（共 6 筆）的車速、車流
    speed_mean12 / traffic_mean12     過去 1 小時（12 筆）的平均
    speed_up / speed_down ...         相鄰上游、下游路段「現在」的車速與車流（壅塞會往上游傳）
    speed_lastweek / traffic_lastweek 上週「目標時刻」的車速與車流
    hour_sin, hour_cos                目標時刻是一天中的幾點（用 sin/cos 讓 23:55 與 00:00 相近）
    dow, is_weekend                   目標時刻是星期幾、是否週末
"""

import numpy as np
import pandas as pd

HORIZON = 6          # 預測 6 個 5 分鐘 = 30 分鐘後
N_LAGS = 6           # 往回看 6 筆（含現在）
WEEK = 7 * 24 * 12   # 一週有 2016 個 5 分鐘


def build_features(seg_df: pd.DataFrame, order: list[str], horizon: int = HORIZON) -> pd.DataFrame:
    """seg_df：clean_data.py 的輸出；order：路段依「行車方向、上游到下游」排列；
    horizon：預測幾個 5 分鐘之後（預設 6 = 30 分鐘）。"""
    seg_df = seg_df.copy()
    seg_df["segment"] = seg_df["gantry_from"] + "->" + seg_df["gantry_to"]
    speed = seg_df.pivot(index="time", columns="segment", values="speed")[order]
    traffic = seg_df.pivot(index="time", columns="segment", values="traffic")[order]
    imputed = seg_df.pivot(index="time", columns="segment", values="speed_imputed")[order]

    parts = []
    for i, s in enumerate(order):
        f = pd.DataFrame(index=speed.index)
        for k in range(N_LAGS):
            f[f"speed_lag{k}"] = speed[s].shift(k)
            f[f"traffic_lag{k}"] = traffic[s].shift(k)
        f["speed_mean12"] = speed[s].rolling(12, min_periods=6).mean()
        f["traffic_mean12"] = traffic[s].rolling(12, min_periods=6).mean()
        up = order[i - 1] if i > 0 else None
        down = order[i + 1] if i < len(order) - 1 else None
        f["speed_up"] = speed[up] if up else np.nan
        f["traffic_up"] = traffic[up] if up else np.nan
        f["speed_down"] = speed[down] if down else np.nan
        f["traffic_down"] = traffic[down] if down else np.nan
        # 上週「目標時刻」：目標在 t+6，上週同一時刻在 t+6-2016 = 往回 2010 筆
        f["speed_lastweek"] = speed[s].shift(WEEK - horizon)
        f["traffic_lastweek"] = traffic[s].shift(WEEK - horizon)

        target_time = f.index + pd.Timedelta(minutes=5 * horizon)
        hour = target_time.hour + target_time.minute / 60
        f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        f["dow"] = target_time.day_of_week
        f["is_weekend"] = (target_time.day_of_week >= 5).astype(int)
        f["target_hour"] = target_time.hour
        f["target_time"] = target_time

        # 答案（往未來看 shift(-6)）。target_imputed：答案若是內插補出來的，評估時要排除。
        f["speed_target"] = speed[s].shift(-horizon)
        f["traffic_target"] = traffic[s].shift(-horizon)
        f["target_imputed"] = imputed[s].shift(-horizon)
        f["segment"] = s
        f.index.name = "origin_time"
        parts.append(f.reset_index())
    return pd.concat(parts, ignore_index=True)


FEATURE_COLS = (
    [f"speed_lag{k}" for k in range(N_LAGS)]
    + [f"traffic_lag{k}" for k in range(N_LAGS)]
    + ["speed_mean12", "traffic_mean12", "speed_up", "traffic_up", "speed_down", "traffic_down",
       "speed_lastweek", "traffic_lastweek", "hour_sin", "hour_cos", "dow", "is_weekend"]
)
