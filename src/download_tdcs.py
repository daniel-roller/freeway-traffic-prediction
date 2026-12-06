"""
download_tdcs.py ── 第二階段 步驟 2：下載高公局 TDCS 歷史資料

做什麼：
    依指定日期範圍，下載 M03A（門架車流量）與 M05A（區間車速），
    每一天合併成一個 CSV，存到 data/raw/<資料代號>/<資料代號>_<日期>.csv

為什麼每天合併成一個檔？
    原始資料每 5 分鐘一個 CSV，一天 288 個、兩個月就是好幾萬個小檔，
    之後讀取會很慢。合併成「一天一檔」比較好管理。

網站的兩種存放方式（程式會自動判斷，不寫死檔名）：
    1. 較舊的日期：整天打包成一個 .tar.gz 壓縮檔
    2. 較新的日期：一個日期資料夾，裡面再分 00~23 小時資料夾，每個放 5 分鐘 CSV

執行方式（在專案根目錄下）：
    python src/download_tdcs.py --start 2026-10-01 --end 2026-11-30
    python src/download_tdcs.py --start 2026-11-01 --end 2026-11-02 --datasets M05A   # 小量測試

中斷後重新執行同一行指令即可續傳：已下載完成的日期會自動跳過。
"""

import argparse
import io
import re
import tarfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

BASE_URL = "https://tisvcloud.freeway.gov.tw/history/TDCS"
HEADERS = {"User-Agent": "Mozilla/5.0 (student-project data downloader)"}
REQUEST_DELAY = 0.2  # 每次請求間隔秒數：避免對政府網站造成負擔
MAX_RETRIES = 3

session = requests.Session()
session.headers.update(HEADERS)


# ---------- 網路工具 ----------

def fetch(url: str) -> requests.Response | None:
    """下載一個網址，失敗會重試；如果是 404（檔案不存在）就回傳 None。"""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            time.sleep(REQUEST_DELAY)
            resp = session.get(url, timeout=60)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp
        except requests.RequestException as err:
            print(f"    第 {attempt} 次失敗：{err}")
            time.sleep(2 * attempt)  # 等久一點再試（退避）
    raise RuntimeError(f"重試 {MAX_RETRIES} 次仍失敗：{url}")


def list_links(url: str) -> list[str]:
    """讀取目錄頁，回傳其中的檔案/資料夾名稱。"""
    resp = fetch(url)
    if resp is None:
        return []
    links = re.findall(r'href="([^"?]+)"', resp.text)
    # 只保留真正的資料項目：日期資料夾、小時資料夾、.csv、.tar.gz
    # （網站頁面上還有說明文件 PDF、javascript 返回鍵等連結，要排除）
    valid = re.compile(r"(\d{8}/|\d{2}/|[\w.-]+\.csv|[\w.-]+\.tar\.gz)")
    # 網站每個連結都出現兩次，用 dict.fromkeys 去除重複並保留原本順序
    return list(dict.fromkeys(link for link in links if valid.fullmatch(link)))


# ---------- 合併 CSV ----------

def merge_csv_texts(texts: list[str]) -> str:
    """把多個 CSV 文字接成一個。若檔案有表頭，只保留第一個檔的表頭。"""
    out_lines: list[str] = []
    header_kept = False
    for text in texts:
        lines = [line for line in text.splitlines() if line.strip()]
        # 資料列的第一個欄位是時間（數字開頭）；不是數字開頭就視為表頭
        if lines and not lines[0][0].isdigit():
            if not header_kept:
                out_lines.append(lines[0])
                header_kept = True
            lines = lines[1:]
        out_lines.extend(lines)
    return "\n".join(out_lines) + "\n"


# ---------- 兩種下載方式 ----------

def download_from_tar(url: str) -> list[str]:
    """下載整天的 .tar.gz，直接在記憶體中讀出所有 CSV（不解壓到硬碟）。"""
    resp = fetch(url)
    if resp is None:
        return []
    texts = []
    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tar:
        members = sorted((m for m in tar.getmembers() if m.name.endswith(".csv")), key=lambda m: m.name)
        for member in members:
            f = tar.extractfile(member)
            if f is not None:
                texts.append(f.read().decode("utf-8", errors="replace"))
    return texts


def download_from_folder(day_url: str) -> list[str]:
    """逐小時、逐檔下載每日資料夾內的 5 分鐘 CSV。"""
    texts = []
    for hour in sorted(list_links(day_url)):
        hour_url = f"{day_url}{hour.rstrip('/')}/"
        for name in sorted(n for n in list_links(hour_url) if n.endswith(".csv")):
            resp = fetch(hour_url + name)
            if resp is not None:
                texts.append(resp.text)
    return texts


# ---------- 主流程 ----------

def download_day(base_url: str, dataset: str, day: date, listing: list[str], out_dir: Path) -> None:
    day_str = day.strftime("%Y%m%d")
    out_file = out_dir / f"{dataset}_{day_str}.csv"
    if out_file.exists():
        print(f"  {day_str} 已存在，跳過")
        return

    ds_url = f"{base_url}/{dataset}/"
    tar_name = next((n for n in listing if day_str in n and n.endswith(".tar.gz")), None)
    has_folder = any(n.rstrip("/") == day_str for n in listing)

    if tar_name:
        print(f"  {day_str} 從壓縮檔下載：{tar_name}")
        texts = download_from_tar(ds_url + tar_name)
    elif has_folder:
        print(f"  {day_str} 從每日資料夾逐檔下載（較慢）")
        texts = download_from_folder(f"{ds_url}{day_str}/")
    else:
        print(f"  {day_str} 網站上找不到這天的資料，跳過")
        return

    if not texts:
        print(f"  {day_str} 沒有讀到任何 CSV，跳過")
        return

    # 先寫到暫存檔再改名：避免中斷時留下「只寫一半」的檔案被誤認為完成
    tmp_file = out_file.with_suffix(".tmp")
    tmp_file.write_text(merge_csv_texts(texts), encoding="utf-8")
    tmp_file.replace(out_file)
    print(f"  {day_str} 完成：{len(texts)} 個 5 分鐘檔 → {out_file}")


def parse_date(text: str) -> date:
    return datetime.strptime(text, "%Y-%m-%d").date()


def main() -> None:
    parser = argparse.ArgumentParser(description="下載高公局 TDCS 歷史資料")
    parser.add_argument("--start", required=True, type=parse_date, help="開始日期，例如 2026-10-01")
    parser.add_argument("--end", required=True, type=parse_date, help="結束日期（含），例如 2026-11-30")
    parser.add_argument("--datasets", nargs="+", default=["M03A", "M05A"], help="要下載的資料代號")
    parser.add_argument("--out", default="data/raw", help="輸出資料夾")
    parser.add_argument("--base-url", default=BASE_URL, help="資料根網址（測試用）")
    args = parser.parse_args()

    if args.start > args.end:
        parser.error("--start 不能晚於 --end")

    for dataset in args.datasets:
        print(f"== {dataset}")
        out_dir = Path(args.out) / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        listing = list_links(f"{args.base_url}/{dataset}/")  # 目錄只讀一次
        day = args.start
        while day <= args.end:
            download_day(args.base_url, dataset, day, listing, out_dir)
            day += timedelta(days=1)
    print("全部完成")


if __name__ == "__main__":
    main()
