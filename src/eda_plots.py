"""
eda_plots.py -- stage 3 step 3: exploratory data analysis (EDA)

Input : data/processed/segments_5min.csv (output of clean_data.py)
Output: outputs/figures/*.png and outputs/eda_summary.txt
Run   : python src/eda_plots.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def weighted_speed(df: pd.DataFrame) -> float:
    d = df.dropna(subset=["speed", "traffic"])
    return float((d["speed"] * d["traffic"]).sum() / d["traffic"].sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/segments_5min.csv")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    out = Path(args.out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, parse_dates=["time"])
    df["segment"] = df["gantry_from"] + "->" + df["gantry_to"]
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour + df["time"].dt.minute / 60
    df["dow"] = df["time"].dt.day_of_week
    df["is_weekend"] = df["dow"] >= 5

    lines = [f"rows={len(df)}, segments={df['segment'].nunique()}, "
             f"dates={df['date'].min()}~{df['date'].max()}",
             f"traffic missing={df['traffic'].isna().mean():.2%}, speed missing={df['speed'].isna().mean():.2%}"]

    prof = (
        df.groupby(["is_weekend", "hour"])
        .agg(traffic=("traffic", "mean"), speed=("speed", "mean"))
        .reset_index()
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for weekend, label in [(False, "Weekday"), (True, "Weekend")]:
        p = prof[prof["is_weekend"] == weekend]
        axes[0].plot(p["hour"], p["traffic"], label=label)
        axes[1].plot(p["hour"], p["speed"], label=label)
    axes[0].set_ylabel("Vehicles per 5 min (per segment)")
    axes[1].set_ylabel("Speed (km/h)")
    axes[1].set_xlabel("Hour of day")
    axes[0].legend()
    axes[0].set_title("Daily profile: weekday vs weekend")
    fig.tight_layout()
    fig.savefig(fig_dir / "1_daily_profile.png", dpi=130)
    plt.close(fig)

    df["hour_int"] = df["time"].dt.hour
    heat = df.pivot_table(index="dow", columns="hour_int", values="speed", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(heat.values, aspect="auto", cmap="viridis")
    ax.set_yticks(range(7), DAY_NAMES)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day")
    ax.set_title("Mean speed (km/h) by weekday and hour")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "2_speed_heatmap.png", dpi=130)
    plt.close(fig)

    seg = df.groupby("segment").agg(traffic=("traffic", "mean")).reset_index()
    seg["speed"] = [weighted_speed(df[df["segment"] == s]) for s in seg["segment"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].barh(seg["segment"], seg["traffic"])
    axes[0].set_title("Mean vehicles per 5 min")
    axes[1].barh(seg["segment"], seg["speed"])
    axes[1].set_title("Traffic-weighted mean speed (km/h)")
    fig.tight_layout()
    fig.savefig(fig_dir / "3_segments.png", dpi=130)
    plt.close(fig)
    lines.append("per-segment:\n" + seg.round(1).to_string(index=False))

    daily = df.groupby("date").agg(traffic=("traffic", "sum"), n=("traffic", "count")).reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily["date"], daily["traffic"], marker=".")
    for d in daily["date"][daily["date"].dt.day_of_week >= 5]:
        ax.axvspan(d, d + pd.Timedelta(days=1), color="grey", alpha=0.15)
    ax.set_title("Daily total vehicles (all selected segments); grey = weekend")
    fig.tight_layout()
    fig.savefig(fig_dir / "4_daily_total.png", dpi=130)
    plt.close(fig)
    low = daily.nsmallest(5, "traffic")[["date", "traffic"]]
    high = daily.nlargest(5, "traffic")[["date", "traffic"]]
    lines.append("lowest 5 days:\n" + low.to_string(index=False))
    lines.append("highest 5 days:\n" + high.to_string(index=False))

    wk = prof[~prof["is_weekend"]]
    lines.append(f"weekday peak traffic hour={wk.loc[wk['traffic'].idxmax(), 'hour']:.2f}, "
                 f"slowest hour={wk.loc[wk['speed'].idxmin(), 'hour']:.2f}, "
                 f"min mean speed={wk['speed'].min():.1f}")
    lines.append(f"speed quantiles: {df['speed'].quantile([.01, .05, .5, .95, .99]).round(1).to_dict()}")

    (out / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"figures saved in {fig_dir}")


if __name__ == "__main__":
    main()
