"""
features.py -- turn the cleaned (segment x 5 min) table into a machine-learning feature table.

Target: at origin time t, predict speed and traffic at t+30 min (HORIZON=6 steps of 5 min).
Leakage rule: features only use data at or before t (shift(+k) = look back, shift(-6) = the answer).
"Same time last week" at the target time is t+6-2016 steps = shift(2010): already happened at t, so no leakage.
"""

import numpy as np
import pandas as pd

HORIZON = 6
N_LAGS = 6
WEEK = 7 * 24 * 12


def build_features(seg_df: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """seg_df: output of clean_data.py; order: segments listed in driving direction (upstream first)."""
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
        f["speed_lastweek"] = speed[s].shift(WEEK - HORIZON)
        f["traffic_lastweek"] = traffic[s].shift(WEEK - HORIZON)

        target_time = f.index + pd.Timedelta(minutes=5 * HORIZON)
        hour = target_time.hour + target_time.minute / 60
        f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        f["dow"] = target_time.day_of_week
        f["is_weekend"] = (target_time.day_of_week >= 5).astype(int)
        f["target_hour"] = target_time.hour
        f["target_time"] = target_time

        f["speed_target"] = speed[s].shift(-HORIZON)
        f["traffic_target"] = traffic[s].shift(-HORIZON)
        f["target_imputed"] = imputed[s].shift(-HORIZON)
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
