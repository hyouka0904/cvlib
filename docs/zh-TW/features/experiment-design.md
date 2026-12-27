# 實驗設計

多個隨機種子、消融、提前停止、顯著性，以及論文用的表格。適用於所有 recipe：內建任務與[你自己的實驗](own-training.md)。

## 用途與範圍

一次訓練就像抽一次籤。實驗組會以多個種子訓練一個 recipe 與它的變體，並告訴你差異有多大、有多確定，以及每個變體少了什麼。

- 一個「實驗組」是一個 recipe（基準）、若干種子與任意數量的變體。每個變體都以每個種子訓練。
- 排入任何工作之前會先檢查：不能拿掉的部分會指出來，並附上理由。
- 限制：每個實驗組最多 500 次訓練。來自其他 recipe 的變體必須是相同的任務。匯出（`cvlib export`）與評估單次訓練的方式和其他訓練相同。

## 使用方式

```bash
cvlib study parts yolox_s_coco                 # 可以拿掉哪些部分
cvlib study add yolox_s_coco --seeds 3 --without node:C3_p4 aug:mixup_prob --vary optim.lr=0.005,0.02 --stop
cvlib study ls
cvlib study show 1                             # 表格；執行中也可以看
cvlib study table 1 ablation.tex               # 或 .md、.csv
```

用 `check` 代替 `add` 時不排入任何工作，只說明會訓練什麼；有問題時結束代碼為 1。`--try` 會先讓每個變體跑過一批資料。

在圖形介面中：「新實驗」→「多種子與消融」。實驗組列在實驗清單上方；它的頁面有表格、每個種子的數值、各次訓練與匯出。在終端介面中：`/study …`，用詞相同。

### 實驗組檔案

```yaml
recipe: yolox_s_coco            # 名稱或路徑
name: neck ablation             # 選填
seeds: 3                        # 或清單：[0, 1, 2]
baseline: full model            # 第一列的名稱；預設：baseline
set: [schedule.epochs=50]       # 套用到全部
variants:
  no C3_p4: {without: node:C3_p4}
  no mixup: {without: aug:mixup_prob}
  my activation: {nodes: {act: {type: my_file.ReLU, args: {slope: 0.1}}}}
  lr 0.02: {set: [optim.lr=0.02]}
  RTMDet: {recipe: rtmdet_s_coco}
stop: true                      # 或 {after: 0.3, margin: 0.1, others: 3}
```

```bash
cvlib study add ablation.yaml
```

| `without` | 作用 |
|---|---|
| `node:<id>` | 拿掉該節點；它後面的節點改接它的輸入。有多個輸入時用 `node:<id>=<input>` 指定。只通往它的節點也一併拿掉 |
| `loss:<name>` | recipe 的 [`losses`](own-training.md#loss-與指標) 中該項的權重設為 0；它的曲線仍保留 |
| `aug:<key>` | 關閉 `augment.<key>`：0、`false`，或不造成任何改變的範圍 |
| `<key>` | recipe 中任何有「關閉」狀態的數字或開關，例如 `train.ema` 或 `optim.weight_decay` |

- 拿掉節點之後，模型圖會照一般方式檢查：stride、通道、不存在的輸入。剩下的部分接不起來時，用 `nodes` 在那個位置放一個簡單的元件。拿掉節點會改變後續解析度時會有提示，因為這時變體的差異不只是少了那個部分。
- 其他一切（權重、資料）維持 recipe 的設定。被拿掉的節點不會載入預訓練權重。
- `train.seed` 由實驗組管理，不能在變體中設定。

## 表格

| 欄位 | 意義 |
|---|---|
| 部分 | ✓／✗ 表示變體有沒有該部分，或它的值 |
| 指標 | 已完成種子的平均 ± 標準差（n − 1），取自每次訓練的最佳檢查點。會標出最佳與次佳，全部相同時不標 |
| 計入 | 已完成的訓練／全部。失敗、執行中與提前停止的絕不計入平均；會有註記指出它們 |
| 對種子 | 與基準的平均差異，以及 95 % 區間 |
| 對測試樣本 | 相同樣本的分數差異 |

這是兩個不同的問題：

- **對種子**：重新訓練時，這個改動還會有幫助嗎？使用 Welch t 檢定，允許兩組的離散程度不同。每個變體至少要有 3 個完成的種子；不足時表格寫明種子太少、無法判斷。
- **對測試樣本**：這些訓練好的模型真的不同，還是剛好選到這些測試圖片？對每個樣本的分數（先對種子取平均）做成對 t 檢定。至少需要 20 個樣本。它不說明重新訓練的情形。

結論以 5 % 為顯著水準，並依變體數做 Holm 校正。區間本身沒有校正。「沒有明顯差異」不代表「相同」：區間說明差異仍可能有多大。

### 各樣本的分數

每次訓練與評估都會在報告旁寫出 `scores.json`：每張圖片、每個視窗或每部影片一個數字。

- 準確率、PSNR、深度與光流誤差本來就是樣本的平均；這時數字就是指標本身。
- mAP、mIoU 與 AUROC 不是。偵測使用該圖片的 AP，分割使用該圖片的 mIoU，依此類推；欄位以它命名。沒有標註物件的圖片沒有 AP，不列入。
- 自訂實驗：從 `validation_step` 為每個樣本回傳一個值，或從 `evaluate` 回傳 `scores`（[自己的訓練](own-training.md#各樣本的分數)）。沒有它們時只能對種子比較。

### 檔案

| 檔案 | 內容 |
|---|---|
| `.tex` | 帶標題的 `booktabs` 表格；需要 `\usepackage{booktabs,amssymb}`；名稱會跳脫特殊字元。中文名稱需要 XeLaTeX 或 LuaLaTeX |
| `.md` | 相同內容的 Markdown 表格，附註記 |
| `.csv` | 未四捨五入的純數字：平均、標準差、區間、差異、p 值、工作編號 |

[排程器](scheduler.md#參數掃描)的每個參數掃描也能以同樣方式閱讀：它的組合就是變體，`train.seed` 的值算作種子。它沒有基準，所以不做檢定。

## 提前停止

除非要求，否則不啟用。從訓練進度達到 `after`（30 %）起，每次評估時把該訓練目前的最佳值，和同組其他訓練「在相同進度時」所達最佳值的中位數比較。比它差超過 `margin`（該中位數的 10 %），且至少有 `others`（3）個其他訓練已到達相同進度時，就會結束。

- 基準一定跑到最後。
- 理由會保存在工作中，它的那一列寫明提前結束、不予評判：只平均運氣好的種子會高估結果。
- 「繼續」可以讓這樣的訓練跑下去；它不會再被停止。
- 佇列依種子執行（先是所有變體的第一個種子，再來是第二個），所以很早就有比較對象。
- 開始較慢、後來勝出的方法可能會被誤停。請提高 `after`，或在製作最後的表格時不啟用這條規則。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/study.py`](../../../cvlib/study.py) | 實驗組檔案、計畫與檢查、拿掉部分、排入 |
| [`cvlib/study_report.py`](../../../cvlib/study_report.py) | 表格與檔案 |
| [`cvlib/stats.py`](../../../cvlib/stats.py) | 區間、檢定、Holm 校正 |
| [`cvlib/engine/scores.py`](../../../cvlib/engine/scores.py) | `scores.json` |
| [`cvlib/scheduler/stopping.py`](../../../cvlib/scheduler/stopping.py) | 提前停止的規則 |
| [`cvlib/cli/study.py`](../../../cvlib/cli/study.py) | `cvlib study`, `/study` |
| [`StudyForm.tsx`](../../../web/src/components/StudyForm.tsx)、[`Study.tsx`](../../../web/src/pages/Study.tsx) | 表單與頁面 |

修改過的模型圖保存在 `$CVLIB_HOME/studies/<name>-<id>/`，每個變體一個檔案。

| API | |
|---|---|
| `GET /api/studies` | 實驗組與參數掃描，新的在前，附各狀態的工作數 |
| `GET /api/studies/parts?recipe=…&set=…` | `{nodes, losses, augment, settings}`：可以拿掉什麼（`without`），或為什麼不行（`problem`） |
| `POST /api/studies/check` `{study, try_first?}` | 計畫：各變體的參數、錯誤與警告 |
| `POST /api/studies` `{study, gpus?, priority?, try_first?}` | 排入：`{id, jobs}`；有問題時 422 |
| `GET /api/studies/{id}?lang=` | 表格 |
| `GET /api/studies/{id}/export?format=tex\|md\|csv&metrics=…` | 檔案 |
| `POST /api/studies/{id}/cancel` | 取消尚未完成的部分 |

`study` 的鍵和實驗組檔案相同。

## 測試

[`tests/test_study.py`](../../../tests/test_study.py)：以已知答案的模擬資料檢查區間與結論、計畫與拒絕的情況、提前停止的規則、表格（裝有 `pdflatex` 時會編譯 LaTeX）、指令與 API。[`Study.test.tsx`](../../../web/src/pages/Study.test.tsx) 與 `web/e2e/training.spec.ts`：表單、頁面，以及瀏覽器中一組真正的實驗。

## 相關文件

[排程器](scheduler.md) · [自己的訓練](own-training.md) · [比較報告](comparison-report.md) · [決策 D41](../design/decisions.md)
