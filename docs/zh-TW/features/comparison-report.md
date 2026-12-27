# 比較報告

把實驗、外部模型與已發表模型並列，並說明哪些地方讓它們難以相比。

## 用途與範圍

- 佇列中任何工作的準確率、大小、速度與錯誤類型，加上 `benchmarks/paper.yaml` 的已發表模型。
- 只有指標與資料都相同的模型才會排名。你自己資料上的分數絕不會和論文的數字排名。
- 其他差異（輸入大小、訓練、測速方式）都會列出。報告不判斷哪一項重要。
- 終端、介面與匯出檔的內容、進位與用詞都來自同一個函式。

## 快速開始

- 介面／桌面 APP：「實驗」→ 勾選數列 → 「比較已選」。「加入論文模型」會加入論文的數字；「匯出 Markdown」與「匯出 CSV」儲存報告。
- 終端介面：用 `Space` 標記工作再按 `c`，或

```text
/compare 12 13 yolox_s_coco
/compare 12 13 yolox_s_coco --export report.md
```

- 單行指令：

```bash
cvlib compare 12 13 yolox_s_coco                      # 在終端以 Markdown 顯示
cvlib compare 12 13 yolox_s_coco --export report.csv --lang zh-TW
```

- Python：

```python
from cvlib.compare import Results
from cvlib.fairness import report, write
from cvlib.scheduler import Scheduler

rep = report(Results(Scheduler()), [12, 13], ["yolox_s_coco"])
write(rep, "report.csv")
```

## 運作方式

| 檔案 | 職責 |
|---|---|
| [`cvlib/compare.py`](../../../cvlib/compare.py) | `Results`：每個工作量到了什麼；`data_id`：評估資料的識別；`clean_record` |
| [`cvlib/fairness.py`](../../../cvlib/fairness.py) | `report`、各項檢查、Markdown 與 CSV |
| [`CompareReport.tsx`](../../../web/src/components/CompareReport.tsx) | 「比較」頁上的卡片 |

### 分組

指標（[自己的指標](own-training.md#比較)則還要程式碼相同）與資料都相同的模型得到同一個字母；★ 標出該字母中最好的。在自己的訓練資料上（檔案內容相同）計分的模型會被標示，且永遠不會得到 ★：那個分數偏高。

| 資料 | 何時算相同 |
|---|---|
| 標註檔（JSON） | 內容相同（SHA-256；超過 200 MB 時比對名稱與大小），不論檔案在哪裡 |
| 檔案清單（文字） | 內容與資料夾相同 |
| 資料夾（類別、遮罩、影片） | 同一個資料夾，且清單或切分相同；之後在裡面的變動不會被察覺 |
| [場景](scenes.md) | 同一個快照（相機、切分與照片） |
| 表面 | 參考檔的內容相同 |
| 部分圖片（`--limit`） | 圖片數量也要相同 |
| 論文的資料 | 以論文的評估方式跑完整個資料，與跑分表相同 |

論文在 COCO 上的分數與你自己資料上的分數絕不會在同一組。所以對於在某個資料集上的訓練，頁面會提供「用相同的檔案訓練已發表的模型」：epoch 數相同，從官方權重開始；其他設定沿用 recipe。

沒有字母就沒有排名：資料已不在這台機器上，或標註檔在執行之後改過。

### 檢查項目

| 檢查 | 不同時的等級 | 來源 |
|---|---|---|
| 指標與計算方式（SSIM 變體、LPIPS 網路；表面的點數、門檻、單位與對齊） | 不能相比 | 任務、紀錄 |
| 評估資料 | 不能相比 | 見上 |
| 輸入大小 | 不同 | 紀錄，否則為 recipe |
| 訓練 | 不同 | 該次執行或被評估檢查點的資料夾中的 `recipe.yaml` 與 `run_info.json`：epoch、批次大小、優化器、增強、起始權重、LoRA、教師模型、訓練資料。外部模型：使用者自己填寫的內容 |
| 測速 | 不能相比 | 測量時的裝置、精度、執行環境與輸入大小；不到兩個延遲數字時不顯示 |

不知道的項目會顯示為未知，絕不當作相同。

## 介面規格

- `report(results, ids, papers=None, lang="en") -> dict`：`rows`、`checks`（`key`、`title`、`level` = `ok`／`note`／`bad`、`text`、`groups`）、`lang`、`created`、`version`。不認得的工作或模型會產生 `KeyError`。`lang`：`en` 或 `zh-TW`。
- `markdown(rep)`、`csv_text(rep)`、`write(rep, path)`（檔名以 `.csv` 結尾時為 CSV，否則為 Markdown）。
- `GET /api/compare?jobs=12,13&papers=yolox_s_coco&lang=en`：相同的字典；最多 50 個模型。
- `GET /api/compare/export?…&format=md|csv`：檔案。

`value` 與 `paper` 是原始指標值（0.405）；`score` 與 `paper_score` 是顯示的文字（`40.5`）。CSV 每個模型一行，包含原始值、條件、錯誤類型與警告。

## 限制

- 只有偵測與實例分割的工作有錯誤類型。
- 已發表模型沒有錯誤類型，其訓練只標示為「依論文」。
- 速度取自 recipe 與設定都相同的已完成測速。

## 測試

`tests/test_fairness.py`, `web/src/components/CompareReport.test.tsx`.

## 相關文件

[評估與基準](evaluation-and-benchmarks.md) · [外部模型](external-models.md) · [終端介面](terminal-interface.md) · 決策 [D37](../design/decisions.md)
