# 終端介面

不帶參數的 `cvlib` 會在終端開啟全螢幕畫面，顯示主機與實驗佇列。它是為了沒有螢幕、以 SSH 連線的實驗室主機而做的。

![五個面板：GPU、系統、佇列、實驗與指令列](../../images/terminal.webp)

*圖中的數字是虛構的。*

## 用途與範圍

- 查看 GPU、佇列與訓練曲線；用指令排入、暫停、比較與匯出；不需要瀏覽器，也不開連接埠。
- 終端關閉後訓練會繼續：由[背景服務](scheduler.md#每個佇列一個排程器)執行佇列，介面只負責顯示。沒有程式在執行佇列時，開啟介面會啟動服務。
- 單行指令（`cvlib train …`）不變。沒有終端時（腳本、管線）`cvlib` 會印出說明。
- 不包含：標註與模型圖編輯器（[伺服器與介面](server-and-gui.md)）。
- 只以模擬的 `nvidia-smi` 輸出檢查過；GPU 面板還沒有在有 GPU 的機器上看過。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/tui/app.py`](../../../cvlib/tui/app.py) | `CvlibApp`：版面、按鍵、定時更新、指令列；`run(db)` |
| [`cvlib/tui/pages.py`](../../../cvlib/tui/pages.py) | 日誌、曲線、比較、說明、確認、新實驗的步驟 |
| [`cvlib/tui/commands.py`](../../../cvlib/tui/commands.py) | `COMMANDS`、`execute`、`suggestions`；與畫面無關（`UI` 協定） |
| [`cvlib/tui/data.py`](../../../cvlib/tui/data.py) | `Backend`：`refresh()` → `Snapshot`、`run_view(job)` → `RunView` |
| [`cvlib/tui/panels.py`](../../../cvlib/tui/panels.py)、[`draw.py`](../../../cvlib/tui/draw.py) | 把資料變成彩色文字行的純函式；量表、點字圖、橫幅 |
| [`cvlib/tui/theme.py`](../../../cvlib/tui/theme.py)、[`i18n.py`](../../../cvlib/tui/i18n.py)、[`settings.py`](../../../cvlib/tui/settings.py) | 顏色、文字（英文、繁體中文）、保存的設定 |
| [`cvlib/compare.py`](../../../cvlib/compare.py) | `Results`：每個工作的最佳值、論文數字、大小與速度（[比較報告](comparison-report.md)） |

## 使用方式

```bash
cvlib
```

在[開發環境](../guides/setup.md)中需要 `tui` 套件組。`/guide` 列出從資料到比較的第一輪步驟。

### 面板與按鍵

| 按鍵 | 作用 |
|---|---|
| `1`–`5` | GPU、系統、佇列、實驗、指令列 |
| `↑` `↓`, `PgUp` `PgDn` | 選擇工作、翻頁 |
| `Enter`, `l` | 工作的曲線、日誌 |
| `p`, `r`, `x` | 暫停、繼續、取消（會先詢問） |
| `+`, `-` | 優先順序 |
| `Space`, `c` | 標記工作、比較標記的工作（沒有標記時：最近的執行） |
| `n` | 新實驗：任務、recipe、資料、設定、排入 |
| `/` | 指令列；`Tab` 補完，`↑` `↓` 選擇補完項目，空白時選擇先前的指令 |
| `t`, `?`, `q` | 換配色、說明、離開 |

在頁面中（日誌、曲線、`/guide`……），`/` 會關閉它並開啟指令列。焦點在指令列時，字母只是文字；`Esc` 離開指令列。`Ctrl+C` 清空該行，已經空白時則離開程式。

寬度 120 欄以上會顯示所有面板；較窄時一次顯示一個。文字藝術需要 34 列。最小尺寸是 80 × 24。

### 指令

| 指令 | 作用 |
|---|---|
| `/new` | 同 `n` |
| `/train RECIPE`, `/eval`, `/predict`, `/bench`, `/export` | 排入工作；選項與單行指令相同，另有 `--name`、`--gpus`、`--priority` |
| `/external FILE …` | 評估 cvlib 以外的模型（[外部模型](external-models.md)） |
| `/sweep RECIPE optim.lr=0.01,0.02 train.batch=8,16` | 每種組合排一個訓練 |
| `/study [ls\|parts\|check\|add\|show\|table] …` | 多個種子、消融與它們的表格（[實驗設計](experiment-design.md)） |
| `/analyze robust\|features\|pictures JOB …`, `/analyze compare JOB JOB`, `/analyze explain JOB IMAGE` … | 模型的表現（[模型分析](model-analysis.md)） |
| `/preview RECIPE [--count N] [--output FILE.png]`, `/analyze explore SOURCE …`, `/analyze profile RECIPE` | 什麼進了模型、資料裡有什麼、時間花在哪裡（[資料探索](data-exploration.md)） |
| `/scene ls\|import\|estimate\|check\|split\|snapshot …` | 帶相機資訊的照片（[3D 場景](scenes.md)）；`estimate` 會成為工作 |
| `/queue [all\|active\|done\|failed]` | 佇列面板顯示哪些工作 |
| `/pause`, `/resume`, `/cancel [JOB …]`, `/priority JOB N` | 沒有編號時：目前選取的工作 |
| `/watch [JOB]`, `/log [JOB]` | 全螢幕曲線、日誌 |
| `/compare [JOB … PUBLISHED_MODEL …] [--export FILE.md\|FILE.csv]` | [並列比較](comparison-report.md)，並指出讓它們難以相比的地方 |
| `/data …` | `cvlib annotate …`：`ls`、`practice`、`new`、`add-images`、`import`、`train`、`export`、`snapshot` |
| `/try RECIPE [--set key=value …]` | 用一批資料走過訓練（[自己的訓練](own-training.md#試跑一批資料)） |
| `/modules [ls\|add FILE\|rm NAME\|check COMPONENT]` | [自己的模組](own-modules.md) |
| `/models [TASK or NAME]`, `/weights [list\|fetch NAME]` | recipe 與已發表的結果、官方權重 |
| `/gpu`, `/service [status\|start\|stop]` | GPU 上的程序、背景服務 |
| `/guide` | 第一輪步驟，打勾與網頁總覽頁一致 |
| `/theme`, `/lang`, `/help`, `/exit` | 設定、說明、離開 |

recipe 可以是名稱（`yolox_s_coco`）或 YAML 檔。`/eval`、`/predict`、`/bench` 與 `/export` 也接受訓練工作的編號：會使用它的 recipe、覆寫設定與 `best.pt`。路徑相對於啟動 `cvlib` 的目錄。

```text
/train yolox_s_coco --set schedule.epochs=50 train.batch=16
/eval 12
/compare 12 13 --export table.md
```

### 顏色、字元、語言

`/theme dark | light | contrast | mono`。顏色數量依終端決定（`COLORTERM`、`TERM`），`NO_COLOR` 會移除顏色。在 Linux 主控台上，或系統語系不是 UTF-8 時，一律用 ASCII 與英文顯示；`/theme ascii` 與 `/theme unicode`（或 `CVLIB_ASCII=1`／`0`）可以手動決定。語言依 `LANG`，直到用 `/lang` 改變。設定存在 `$CVLIB_HOME/tui.json`，先前的指令存在 `$CVLIB_HOME/tui_history`。

在 tmux 中，如果主機的語系不是 UTF-8，請用 `tmux -u` 啟動。要用滑鼠選取文字，請按住 Shift。

## 運作方式

- `CvlibApp.poll` 每秒在一個執行緒中讀取全部資料一次。`PRAGMA data_version` 能得知資料庫有沒有變動；閒置的佇列不會重讀。指標從上次讀到的編號之後讀起。有 1000 個工作與 100,000 筆測量、畫面為 200 × 60 時，閒置的介面約使用一個 CPU 核心的 2–3 %。
- 較慢的指令（需要載入 PyTorch 或啟動程式）在執行緒中執行；打錯會變成訊息，絕不會讓介面結束。
- 介面不開連接埠。能讀取 `$CVLIB_HOME` 的人就能讀取佇列；新建立的資料夾只有擁有者能讀。
- 剩餘時間由目前這次執行的最近 60 個進度值估計。
- 內建 recipe 會以指標的單位顯示論文數字（0.405 即 40.5 AP）。

## 測試

[`tests/test_tui.py`](../../../tests/test_tui.py)：兩種語言、三種大小的畫面（`tests/data/tui/`；`CVLIB_UPDATE_PICTURES=1` 會重新寫出），每個指令各一次正確與錯誤的用法，只用鍵盤並以真正的 CPU 訓練工作從新實驗走到比較，以及四個真正的虛擬終端。

## 擴充

- 指令：在 `commands.py` 寫一個帶 `@command(name, arguments, completion, slow)` 的函式，在 `_ORDER` 放好位置，並在 `i18n.py` 加入文字 `c_<name>`。
- 面板或頁面：在 `panels.py` 以資料、寬度與高度的函式畫出；每一行都必須放得進終端的格數（`draw.fit`；一個中文字占兩格）。

## 相關文件

[排程器](scheduler.md) · [伺服器與介面](server-and-gui.md) · [評估與基準](evaluation-and-benchmarks.md) · [決策 D30–D32](../design/decisions.md)
