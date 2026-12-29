# ML_FinalProject

國立臺灣大學機器學習 2026 秋季期末專題中的兩個模型：**神經網路**與**雙層集成模型**。
任務：每個交易日開盤前，預測 50 檔台股當天收盤是否高於開盤（1 或 0）。

## 課程資料（不在這個 repo）

課程規定不得把資料集提供給未修課的人，所以這裡不放課程資料。修課同學請自行放到以下位置（已列入 `.gitignore`，不會被上傳）：

```text
ML_FinalProject/
├── data_base/data/           課程訓練檔 fin_pred_data.zip 解壓後的 data/（info.json、global/、market/）
└── data_final/data/          競賽網站最後一次的更新檔（global/、market/）
```

放好後可用 `sha256sum -c COURSE_DATA_SHA256SUMS` 檢查是否和我們使用的檔案相同。

## 快速開始

環境：Python 3.10.12。執行時不需要網路，也不需要 GPU。`run.py` 需要 Linux、macOS 或 WSL。

```bash
pip install -r requirements.txt
```

```bash
python3 evaluate.py
```

```bash
python3 run.py nn --quick
```

```bash
python3 run.py two_layer --quick
```

- `evaluate.py` 用已存的預測算出報告的成績表；沒有課程資料時，會改印已存的成績。
- `run.py` 需要課程資料。加上 `--quick` 時只重新訓練 Validation 的模型，並回報和已存預測有幾格不同，應為 0。
- 去掉 `--quick` 會重跑 Train、Validation、Test 全部期間；Test 每天重新訓練，需要數分鐘。
- 重跑的結果寫到 `out/`，可用 `python3 evaluate.py out` 計分（兩個模型都要先跑完）。

## 兩個模型

| | 神經網路 | 雙層集成模型 |
|---|---|---|
| 程式 | `nn.py` 的 `BaggedNN` | `evalkit.py` 的 `GB2v5` |
| 做法 | 10 個多層感知器（64、32）取平均，每個用隨機 70% 的交易日訓練 | 大盤層（ridge）預測 50 檔平均，個股層（梯度提升樹、Extra Trees、小型神經網路的平均）預測個股與平均的差，兩者相加 |
| 輸入 | 54 個特徵 | 大盤層 35 個、個股層 41 個 |

兩者都是預測值大於 0 就輸出 1。

## 成績

每日分數 = 50 檔 (2 × 預測 − 1) × r 的平均，r = 收盤 / 開盤 − 1。下表是每日平均與正確率（平盤算成「猜 0 正確」）。

| | Train | Validation（6–9 月，84 天） | Test（11/16–12/24，29 天） |
|---|---|---|---|
| 神經網路 | +0.001447 / 54.18% | −0.000200 / 50.50% | +0.004306 / 55.52% |
| 雙層集成模型 | +0.001888 / 53.66% | +0.001574 / 52.29% | +0.002205 / 50.69% |
| 全猜 0 | +0.000388 / 55.24% | −0.000204 / 52.83% | +0.006461 / 61.79% |
| 全猜 1 | −0.000388 / 44.76% | +0.000204 / 47.17% | −0.006461 / 38.21% |
| 完美預測 | +0.012409 / 100% | +0.019818 / 100% | +0.025120 / 100% |

Train 與 Validation 使用只訓練一次的模型（2026-06-01 以前的資料）。Test 是事後重跑的結果，每天只用該日以前的資料重新訓練，不是當時上傳的檔案。

## 檔案

| 路徑 | 內容 |
|---|---|
| `run.py`、`evaluate.py` | 訓練與預測、計分 |
| `nn.py`、`evalkit.py` | 兩個模型 |
| `lr.py`、`gb2.py`、`mkt2.py`、`stock_eval.py`、`mkt_layer.py`、`vixfix.py` | 特徵、個股層模型、大盤層、VIX 修正 |
| `gb2v3.py`、`mkt1.py`、`mkt_eval.py` | 上述檔案匯入的輔助程式 |
| `nam.py` | 只有 `analysis/nn_selection.py` 會用到 |
| `analysis/` | 特徵重要性、訓練時間、神經網路的逐年驗證 |
| `predictions/` | 報告使用的預測與成績（只有 0/1，不含股價或報酬） |
| `data_vix/`、`data_peer/` | 2026-12-29 存檔的 VIX 收盤與美股同業報酬（來自 Yahoo Finance），以及證交所產業分類 |

分析程式：

```bash
python3 analysis/nn_importance_scaling.py data_base data_final - out imp
```

```bash
python3 analysis/two_layer_importance_scaling.py data_base data_final - out main
```

第一個的最後一個字可換成 `scale`，第二個可換成 `scale` 或 `seeds`。

請不要重新下載 Yahoo 資料：還原股價會有約百萬分之一的差異，會改變少數預測。可用 `sha256sum -c SHA256SUMS` 檢查這些檔案。
