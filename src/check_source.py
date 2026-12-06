"""
check_source.py ── 第二階段 步驟 1：查證高公局資料來源

目的：
    下載大量資料之前，先「親眼確認」網站上的實際情況，不憑印象假設：
      1. 資料夾裡有哪些檔案（每日壓縮檔？還是每日資料夾？）
      2. 單一 CSV 長什麼樣子（有沒有表頭？欄位順序？）

執行方式（在專案根目錄 freeway-traffic-prediction/ 下）：
    python src/check_source.py
    python src/check_source.py --dataset M03A
"""

import argparse
import re

import requests

BASE_URL = "https://tisvcloud.freeway.gov.tw/history/TDCS"
HEADERS = {"User-Agent": "Mozilla/5.0 (student-project data downloader)"}


def list_links(url: str) -> list[str]:
    """抓取一個目錄頁面，取出裡面所有的連結名稱（<a href="...">）。"""
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()  # 若 HTTP 狀態不是 200，直接丟出錯誤
    links = re.findall(r'href="([^"?]+)"', resp.text)
    # 只保留真正的資料項目：日期資料夾、小時資料夾、.csv、.tar.gz
    # （網站頁面上還有說明文件 PDF、javascript 返回鍵等連結，要排除）
    valid = re.compile(r"(\d{8}/|\d{2}/|[\w.-]+\.csv|[\w.-]+\.tar\.gz)")
    # 網站每個連結都出現兩次，用 dict.fromkeys 去除重複並保留原本順序
    return list(dict.fromkeys(link for link in links if valid.fullmatch(link)))


def main() -> None:
    parser = argparse.ArgumentParser(description="查證高公局 TDCS 資料格式")
    parser.add_argument("--dataset", default="M05A", help="資料代號，例如 M03A 或 M05A")
    parser.add_argument("--base-url", default=BASE_URL, help="資料根網址（測試用）")
    args = parser.parse_args()

    ds_url = f"{args.base_url}/{args.dataset}/"
    print(f"== 1. 讀取目錄：{ds_url}")
    links = list_links(ds_url)
    print(f"共 {len(links)} 個項目，前 5 個：{links[:5]}")
    print(f"最後 5 個：{links[-5:]}")

    tar_files = [link for link in links if link.endswith(".tar.gz")]
    day_dirs = [link for link in links if re.fullmatch(r"\d{8}/?", link)]
    print(f"每日壓縮檔 (.tar.gz)：{len(tar_files)} 個，例如 {tar_files[-1:] or '無'}")
    print(f"每日資料夾：{len(day_dirs)} 個，例如 {day_dirs[-1:] or '無'}")

    if not day_dirs:
        print("沒有每日資料夾，無法抽樣 CSV。請把以上輸出貼給 Claude。")
        return

    # 從最新一天的資料夾抽一個 CSV 來看內容
    day = day_dirs[-1].rstrip("/")
    hour_links = list_links(f"{ds_url}{day}/")
    print(f"\n== 2. {day} 資料夾內容（前 5 個）：{hour_links[:5]}")
    hour = hour_links[0].rstrip("/")
    csv_links = [link for link in list_links(f"{ds_url}{day}/{hour}/") if link.endswith(".csv")]
    print(f"{day}/{hour} 內 CSV 數量：{len(csv_links)}，例如 {csv_links[:2]}")

    sample_url = f"{ds_url}{day}/{hour}/{csv_links[0]}"
    print(f"\n== 3. 抽樣檔案：{sample_url}")
    text = requests.get(sample_url, headers=HEADERS, timeout=30).text
    lines = text.splitlines()
    print(f"總行數：{len(lines)}，前 5 行：")
    for line in lines[:5]:
        print("   ", line)
    print("\n請把這整段輸出貼回給 Claude，用來確認檔名規則與欄位。")


if __name__ == "__main__":
    main()
