"""
clean_data.py ── 第三階段 步驟 2：清理資料，產生模型可用的整齊資料表

輸入：data/raw/M05A、data/raw/M03A 的每日檔
輸出：data/processed/segments_5min.csv   每個「路段」每 5 分鐘一列：車流量、車速
      data/processed/clean_report.txt    清理過程的統計（寫報告時可直接引用）

清理規則（每一條都是有理由的，報告裡要能解釋）：
 1. 只保留指定的路段（--segments 指定，例如 01F0339N-01F0311N,...）
 2. 五種車種合併成「全車種」：
      流量 = 各車種流量相加
      車速 = 以流量加權平均（流量大的車種對平均影響較大）
    【重點】原始資料「車速=0 且 流量=0」代表「沒有車通過、沒有資料」，不是塞車！
    如果直接拿 0 去算平均，會把車速拉低而誤判成壅塞，所以全車種流量為 0 時車速設為「缺值」。
 3. 車速不合理（<5 或 >150 km/h）視為偵測錯誤，改成缺值。
 4. 補齊完整的 5 分鐘時間軸（沒有紀錄的時段也要有一列，標記為缺值），
    這樣之後做「前 N 筆」的 lag 特徵，時間才不會錯位。
 5. 車速缺值：連續 3 筆（15 分鐘）以內用線性內插補值，並加旗標 speed_imputed=1；
    更長的缺口維持缺值，不亂補（亂補等於捏造資料）。
 6. 流量缺值（該時段整列不存在）維持缺值。
 7. 「流量 0 且補完後仍無車速」的時段（疑似封閉施工或偵測器故障），流量也改成缺值，不讓模型把它當成真實的「沒車」。

執行：
    python src/clean_data.py --start 2025-10-01 --end 2025-12-31 \
        --segments 01F0339N-01F0311N 01F0311N-01F0293N
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import M05A_COLS, daily_files, read_daily_csv

MIN_SPEED, MAX_SPEED = 5, 150
MAX_INTERP_GAP = 3  # 最多補 3 個 5 分鐘（15 分鐘）


def load_segments(files: list[Path], seg_pairs: set[tuple[str, str]], log: list[str]) -> pd.DataFrame:
    """逐日讀取，只留需要的路段並先聚合成「全車種」，避免一次讀爆記憶體。"""
    parts = []
    for f in files:
        df = read_daily_csv(f, M05A_COLS)
        bad_time = int(df["time"].isna().sum())
        if bad_time:
            log.append(f"{f.name}: 時間無法解析 {bad_time} 列，已刪除")
            df = df.dropna(subset=["time"])
        df = df[[(a, b) in seg_pairs for a, b in zip(df["gantry_from"], df["gantry_to"])]]
        dups = int(df.duplicated(["time", "gantry_from", "gantry_to", "vehicle_type"]).sum())
        if dups:
            log.append(f"{f.name}: 重複列 {dups}，已刪除")
            df = df.drop_duplicates(["time", "gantry_from", "gantry_to", "vehicle_type"])
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def aggregate_all_vehicles(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["speed_x_traffic"] = df["speed"] * df["traffic"]
    g = df.groupby(["time", "gantry_from", "gantry_to"], as_index=False).agg(
        traffic=("traffic", "sum"), speed_x_traffic=("speed_x_traffic", "sum")
    )
    g["speed"] = np.where(g["traffic"] > 0, g["speed_x_traffic"] / g["traffic"].where(g["traffic"] > 0), np.nan)
    return g.drop(columns="speed_x_traffic")


def fill_timeline(g: pd.DataFrame, start: str, end: str, log: list[str]) -> pd.DataFrame:
    full_index = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(days=1), freq="5min", inclusive="left")
    out = []
    for (a, b), sub in g.groupby(["gantry_from", "gantry_to"]):
        sub = sub.set_index("time").reindex(full_index)
        missing_rows = int(sub["traffic"].isna().sum())
        sub["gantry_from"], sub["gantry_to"] = a, b

        bad = (sub["speed"] < MIN_SPEED) | (sub["speed"] > MAX_SPEED)
        n_bad = int(bad.sum())
        sub.loc[bad, "speed"] = np.nan

        before = sub["speed"].isna()
        sub["speed"] = sub["speed"].interpolate(limit=MAX_INTERP_GAP, limit_area="inside")
        sub["speed_imputed"] = (before & sub["speed"].notna()).astype(int)

        # 流量為 0 且車速缺值：疑似封閉施工或偵測器故障，流量改成缺值，避免模型把它當成「真的沒車」
        closed = sub["speed"].isna() & (sub["traffic"] == 0)
        n_closed = int(closed.sum())
        sub.loc[closed, "traffic"] = np.nan

        log.append(
            f"{a}->{b}: 疑似封閉/故障（流量0且無車速）改為缺值 {n_closed}；時間軸 {len(sub)} 筆；整列缺失 {missing_rows}；不合理車速 {n_bad}；"
            f"內插補值 {int(sub['speed_imputed'].sum())}；補完後仍缺車速 {int(sub['speed'].isna().sum())}"
        )
        sub.index.name = "time"
        out.append(sub.reset_index())
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--segments", nargs="+", required=True, help="格式 上游-下游，例如 01F0339N-01F0311N")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()

    seg_pairs = {tuple(s.split("-")) for s in args.segments}
    files = daily_files(Path(args.raw), "M05A", args.start, args.end)
    if not files:
        raise SystemExit("找不到符合日期的 M05A 檔案")

    log = [f"讀取 {len(files)} 個每日檔：{files[0].name} ~ {files[-1].name}"]
    raw = load_segments(files, seg_pairs, log)
    found = {(a, b) for a, b in zip(raw["gantry_from"], raw["gantry_to"])}
    if found != seg_pairs:
        raise SystemExit(f"這些路段在資料中不存在：{seg_pairs - found}（請用 explore_gantries.py 確認編號）")

    clean = fill_timeline(aggregate_all_vehicles(raw), args.start, args.end, log)
    clean = clean[["time", "gantry_from", "gantry_to", "traffic", "speed", "speed_imputed"]]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out_dir / "segments_5min.csv", index=False)
    (out_dir / "clean_report.txt").write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))
    print(f"\n輸出 {len(clean)} 列 → {out_dir / 'segments_5min.csv'}")


if __name__ == "__main__":
    main()
