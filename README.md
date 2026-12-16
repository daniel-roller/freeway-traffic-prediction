# 高公局高速公路車流量與車速分析預測系統

大學資工系畢業專題。資料來源：交通部高速公路局「交通資料庫」TDCS（ETC 門架資料），政府資料開放授權第 1 版。

目標：預測國道 1 號北向 8 個路段「30 分鐘後」的車速與車流量，並用網頁呈現。

## 成果畫面

**資料分析**：平日早晚尖峰車速明顯下降、週末型態不同；熱圖顯示週一至週五 7～9 點最壅塞。
![資料分析](docs/images/1_analysis.png)

**預測展示**：用「30 分鐘前」已知的資料預測（藍線），對照實際（黑線）與「沿用現況」基準（灰虛線）。
![預測展示](docs/images/2_forecast.png)

**模型評估**（測試期 2025/12/15～12/31，模型未看過）：LightGBM 在車速與車流上都優於基準與 Ridge。
![模型評估](docs/images/3_model_eval.png)

## 專案結構

```
freeway-traffic-prediction/
├─ README.md
├─ requirements.txt         需要安裝的 Python 套件
├─ .gitignore               不放進 Git 的檔案（資料、虛擬環境、模型檔）
├─ src/
│  ├─ check_source.py       1. 查證網站檔案格式
│  ├─ download_tdcs.py      2. 下載並合併每日資料（M03A、M05A）
│  ├─ explore_gantries.py   3. 列出門架與路段，挑選研究區間
│  ├─ clean_data.py         4. 清理成「路段 × 5 分鐘」資料表（只用 M05A）
│  ├─ eda_plots.py          5. 探索式分析圖表
│  ├─ features.py           特徵工程（train / eval / app 共用）
│  ├─ train_models.py       6. 訓練與評估（基準、Ridge、LightGBM）
│  ├─ eval_2026.py          7. 用 2026-11 做跨年度驗證
│  ├─ experiments.py        計畫 B：五個加強實驗（模型比較、學習曲線、交叉驗證…）
│  ├─ init_db.py            8. 建立 SQLite 資料庫給網頁使用
│  └─ common.py             共用設定（欄位名稱、讀檔函式）
├─ app/
│  ├─ app.py                Flask 後端 API
│  └─ static/index.html     前端網頁（Chart.js）
├─ outputs/                 評估指標與圖表（有放進 Git，方便手機查看）
├─ models/                  訓練好的模型（*.joblib 不進 Git，重跑 train 會產生）
└─ data/                    原始與清理後資料（約 11 GB，不進 Git，用程式重新下載）
```

## 研究路段（國道 1 號北向，由上游到下游）

所有指令的 `--segments` 都用這一串，順序不能亂：

```
01F0532N-01F0511N 01F0511N-01F0492N 01F0492N-01F0467N 01F0467N-01F0413N 01F0413N-01F0376N 01F0376N-01F0340N 01F0340N-01F0293N 01F0293N-01F0256N
```

## 資料放在哪裡（雲端直接就能跑完整訓練）

| 資料 | 位置 | 進 Git？ |
|---|---|---|
| 原始每日檔（2025 全年約 10 GB） | `data/raw/` | 否，用 `download_tdcs.py` 重新下載 |
| **清理後資料（8 路段 × 5 分鐘，約 50 MB）** | `data/processed/segments_5min.csv`（2025-01~12）、`data/processed_2026/segments_5min.csv`（2026-11） | **是** |

所以 clone 之後**不用下載原始資料**，直接從 `train_models.py` 或 `experiments.py` 開始即可。

## 計畫 B：加強實驗（`src/experiments.py`）

回答「結果站不站得住」的五個實驗，輸出到 `outputs/experiments/`：

1. **compare**：8 種方法比較（基準 2 種、Ridge、決策樹、隨機森林、SVM、XGBoost、LightGBM），用驗證期挑模型、測試期報告
2. **learning**：學習曲線（訓練 2 週 / 1、2、3、6、11 個月），看資料夠不夠
3. **cv**：滾動式時間序列交叉驗證（4 折，測試期分別在 4 月、7 月、10 月、12 月），看結果是不是運氣好

時間切分（2025 全年）：訓練 2025-01-01 ~ 11-30、驗證 12-01 ~ 12-14、測試 12-15 ~ 12-31。
只有部分資料時可用 `--data-start 2025-10-01` 等參數覆寫。
4. **horizon**：預測 15 / 30 / 60 分鐘，誤差如何變化
5. **ablation**：消融實驗，拿掉一類特徵看誤差增加多少

指標：MAE、RMSE、R²、WAPE、Bias，車速另外算「塞車預警」（低於 60 km/h）的 Precision / Recall / F1。

```bash
python src/experiments.py --segments $SEG                      # 全跑，全年資料約 30 分鐘
python src/experiments.py --segments $SEG --only compare ablation   # 只跑部分
```

## 環境建立（Ubuntu / WSL / 雲端 Linux，只做一次）

> 筆電上的 Windows「智慧型應用程式控制」會擋 `.venv` 裡的 pip.exe / python.exe，所以請在 WSL Ubuntu 裡執行。

```bash
cd freeway-traffic-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 小量資料測試（雲端或新電腦先跑這個）

只下載 3 週的 M05A，確認整條流程能跑通。資料少，模型分數不代表正式結果。

```bash
SEG="01F0532N-01F0511N 01F0511N-01F0492N 01F0492N-01F0467N 01F0467N-01F0413N 01F0413N-01F0376N 01F0376N-01F0340N 01F0340N-01F0293N 01F0293N-01F0256N"

python src/download_tdcs.py --start 2025-10-01 --end 2025-10-21 --datasets M05A
python src/clean_data.py --start 2025-10-01 --end 2025-10-21 --segments $SEG
python src/eda_plots.py
python src/train_models.py --segments $SEG --train-end 2025-10-14 --valid-end 2025-10-17
python src/init_db.py --segments $SEG
python app/app.py            # 瀏覽器開 http://localhost:5000
```

注意：小量測試會覆寫 `outputs/` 裡的正式結果，測完不要 commit 它，用 `git restore outputs/` 還原。

## 正式執行（筆電，完整資料）

```bash
SEG="01F0532N-01F0511N 01F0511N-01F0492N 01F0492N-01F0467N 01F0467N-01F0413N 01F0413N-01F0376N 01F0376N-01F0340N 01F0340N-01F0293N 01F0293N-01F0256N"

# 1. 下載：2025 全年訓練用、2026-11 驗證用（中斷後重跑同一行會續傳）
python src/download_tdcs.py --start 2025-01-01 --end 2025-12-31 --datasets M05A
python src/download_tdcs.py --start 2026-11-01 --end 2026-11-30

# 2. 清理
python src/clean_data.py --start 2025-01-01 --end 2025-12-31 --segments $SEG
python src/clean_data.py --start 2026-11-01 --end 2026-11-30 --segments $SEG --out data/processed_2026

# 3. 分析、訓練、驗證
python src/eda_plots.py
python src/train_models.py --segments $SEG     # 訓練 1/1~11/30、驗證 ~12/14、測試 12/15~12/31
python src/eval_2026.py --segments $SEG

# 4. 建資料庫、開網頁
python src/init_db.py --segments $SEG
python app/app.py
```

## 目前結果（2025 全年訓練；測試期 2025-12-15 ~ 12-31，預測 30 分鐘後，MAE）

| 目標 | 基準（維持現值） | Ridge | LightGBM | XGBoost |
|---|---|---|---|---|
| 車速 (km/h) | 5.16 | 4.76 | **3.43** | **3.42** |
| 車流量 (輛/5分) | 28.99 | 21.72 | **16.22** | 16.23 |

- 依驗證期挑選，最佳模型為 XGBoost，與 LightGBM 幾乎相同（`outputs/experiments/1_model_comparison.csv`）。
- 只用 2025-10~11 訓練時，LightGBM 為車速 3.53、車流 16.70；改用全年後兩者都下降。
- 跨年度驗證（2026-11，模型未重新訓練）：LightGBM 車速 3.43、車流 16.48，與測試期相當。
- 學習曲線：車速在訓練約半年（182 天）後持平（3.438 → 3.438）；車流到 334 天仍小幅下降（16.43 → 16.25）。
- 4 折滾動驗證（4、7、10、12 月）：LightGBM 車速 3.37 ± 0.19、車流 16.65 ± 0.45。

完整數字見 `outputs/metrics.csv`、`outputs/metrics_2026-11.csv`、`outputs/experiments/summary.txt`。
