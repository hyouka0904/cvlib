# 實驗排程器

以 SQLite 保存的工作佇列，把訓練、評估、測速、推論、匯出、預標註、pipeline 與追蹤評估當成子程序執行，分配 GPU，並在重新啟動後接續。

## 用途與範圍

- 在一台機器上排入許多實驗，讓它們不必有人看著也能執行：優先順序、分配 GPU 並讓小工作補空檔、暫停／繼續／取消，以及當掉後自動接續。
- 每個工作都是在自己程序中執行的一般 `cvlib` 指令，所以從佇列與從終端執行的行為相同。
- 只有一個程式執行佇列：背景服務（`cvlib daemon`）、伺服器（[伺服器與介面](server-and-gui.md)）或 `cvlib queue run`。沒有人執行時，[終端介面](terminal-interface.md)會啟動服務。
- 狀態：只支援單一機器。多 GPU 工作（DDP）只限訓練，且只限 Linux。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/scheduler/scheduler.py`](../../../cvlib/scheduler/scheduler.py) | `Scheduler`, `SchedulerConfig`, `expand_grid`, `detect_gpus` |
| [`cvlib/job_kinds.py`](../../../cvlib/job_kinds.py) | `KINDS`：佇列能執行的工作，以及每種工作的檢查、指令與優先順序 |
| [`cvlib/scheduler/db.py`](../../../cvlib/scheduler/db.py) | SQLAlchemy 模型 `Job`、`Sweep`、`Metric`；`open_db`（預設 `$CVLIB_HOME/cvlib.db`） |
| [`cvlib/scheduler/worker.py`](../../../cvlib/scheduler/worker.py) | worker 程序：持有工作的鎖、執行指令、寫出結束代碼 |
| [`cvlib/scheduler/service.py`](../../../cvlib/scheduler/service.py) | `SchedulerLock`、`status`、`start`、`stop`：每個資料庫一個排程器，以及背景服務 |
| [`cvlib/scheduler/gpu.py`](../../../cvlib/scheduler/gpu.py) | `query_gpus`（nvidia-smi）、`taken_by_others`、程序屬於誰 |
| [`cvlib/scheduler/proc.py`](../../../cvlib/scheduler/proc.py) | `FileLock`、`is_locked`、`terminate_tree`、`popen_kwargs`（Linux 與 Windows） |

## 工作的生命週期

```mermaid
stateDiagram-v2
  [*] --> queued: 加入（先檢查 recipe）
  queued --> running: 週期中啟動
  running --> done: 結束代碼 0
  running --> failed: 結束代碼不是 0
  running --> queued: 行程消失（restarts < max_restarts，訓練會接續）
  running --> pausing: 暫停
  running --> cancelling: 取消
  pausing --> paused
  cancelling --> cancelled
  paused --> queued: 繼續
  queued --> cancelled: 取消
  queued --> paused: 暫停
```

- `add` 在排入之前檢查：模型工作用 `check_recipe_file`（模型圖、任務、標註），並檢查 `--weights` 是否存在（[D61](../design/decisions.md#d61-一種工作的意義集中在一筆紀錄)），pipeline 用 `check_pipeline_file`，`track_eval` 檢查檔案是否存在，`external` 檢查說明檔列出的檔案，`gpus` 不得為負數。錯誤會產生 `ValueError`；警告附在工作上回傳。
- 失敗工作的 `error` 保存日誌中的最後一個錯誤。被系統終止的工作（結束代碼 -9 或 137，通常是記憶體不足）會說明這一點，並建議較小的批次。
- `tick()` 是一輪排程：回收結束的工作、讀入指標（在回收之後，所以工作的最後幾行也會讀到）、處理停不下來的工作（`kill_grace` 30 秒後送出 SIGKILL），再依優先順序（數字大的先）與編號啟動排隊中的工作。
- 需要的 GPU 比機器擁有的還多時，工作立刻失敗。目前放不下的工作會等待，後面較小的工作可以先開始（補空檔）。不用 GPU 的工作受 `max_cpu_jobs`（1）限制；大於一時，每個工作透過 `OMP_NUM_THREADS` 分到自己那一份核心，除非已經設定過。

- 以 0 結束的工作一律是 `done`，即使當時正在暫停或取消。`resume` 會重新給予自動重啟的次數。

## 每個佇列一個排程器

執行佇列的程式持有一個鎖（`<database>.scheduler.lock`），程序結束時就會釋放，當掉也一樣。第二個排程器會被拒絕，並告知第一個是誰；這時 `cvlib serve` 會在不排程的情況下執行，等鎖釋放後接手。

```bash
cvlib daemon start        # 立刻返回；服務在終端關閉後繼續執行
cvlib daemon status       # 誰在執行佇列；沒有人時結束代碼為 3
cvlib daemon stop         # 執行中的工作會繼續；由下一個排程器接手
```

`start` 與 `run`（在前景執行服務）接受 `--reserve`、`--max-cpu-jobs`、`--others-mb`、`--ignore-others` 與 `--interval`。服務把日誌寫到 `<database>.scheduler.log`。其他程式對工作的修改與一輪排程絕不會重疊：兩者都在讀取之前先取得 SQLite 的寫入鎖。

有些機器會在使用者登出時結束他的所有程序（systemd-logind 的 `KillUserProcesses=yes`）。`start` 會認出這個設定並說明解法（`loginctl enable-linger`）。在 Windows 上，不保證服務在登出後繼續執行。

## 程序與檔案

每個工作有自己的工作目錄，預設為 `$CVLIB_HOME/runs/<id>-<name>/`：

| 檔案 | 由誰寫入 | 內容 |
|---|---|---|
| `job.json` | 排程器 | 編號、名稱與完整指令 |
| `job.log` | 工作 | stdout 與 stderr；失敗工作的 `error` 取自最後一行 `error: …` 或 traceback 的結尾 |
| `.job.lock` | worker | 工作執行期間持有；讓重新啟動的排程器接手仍在執行的工作 |
| `.job_exit` | worker | 指令的結束代碼 |
| `metrics.jsonl` | 工作 | 依位元組位置逐步讀入 `metrics` 資料表；損壞的行與非有限的數值會略過。`train` 以外的種類在重新啟動時會從頭寫起 |
| `result.json`、檢查點、輸出 | 工作 | 依種類而定 |

排程器以 `python -m cvlib.scheduler.worker <work_dir> -- <cvlib command>` 啟動獨立的程序群組，並把 `CUDA_VISIBLE_DEVICES` 設成分配到的 GPU，另設 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 與 `CVLIB_JOB_ID`。停止工作會停止整棵程序樹。worker 收到停止訊號後不會立刻結束，而是在指令結束之後才結束：在那之前，工作的狀態是「取消中」或「暫停中」，並保有它的 GPU。

## 各種類的指令

`Scheduler.command(job)` 組出指令：

| 種類 | 指令另外加上 |
|---|---|
| `train` | `--work-dir`；接續時加 `--resume last.pt`；多於一張 GPU 時用 `torch.distributed.run` |
| `eval` | `--save result.json --errors` |
| `bench` | `--save result.json` |
| `predict` | `--output output.<ext> --save detections.json`；來源是圖片資料夾時為 `--output output`，也是資料夾 |
| `export` | `--output model.onnx` |
| `prelabel` | `--db <url> --progress metrics.jsonl --save result.json` |
| `pipeline` | `pipeline run <yaml> --out <work_dir> --progress metrics.jsonl`（從第一格重新開始） |
| `track_eval` | `track eval <gt> <pred> --save result.json`（從不使用 GPU） |
| `external` | `external run <description> --save result.json --errors`；預測檔從不使用 GPU（[外部模型](external-models.md)） |
| `cameras` | `scene run-estimate <description> --out <work dir>`；除非要求，否則不用 GPU（[3D 場景](scenes.md)） |
| `analyze` | `analyze run <description> --out <work dir>`，沒有 GPU 時加 `--device cpu`（[模型分析](model-analysis.md)、[資料探索](data-exploration.md)） |

CPU 工作會加上 `--device cpu`。額外引數與 `--set` 覆寫附在最後。

## GPU

- `detect_gpus()`：依序為 `CVLIB_GPUS`（逗號清單，可以為空）、`CUDA_VISIBLE_DEVICES` 中的 GPU、全部。編號是 `nvidia-smi` 的編號。
- cvlib 以外的程式占用超過 1000 MB（`--others-mb`）的 GPU，在它們離開之前不會分配工作；`--ignore-others` 可以關掉這個行為。使用者自己的 `cvlib serve` 不算；手動啟動的訓練算。在容器中 `nvidia-smi` 不列出程序，這時計入所有已用的記憶體。沒有 `nvidia-smi` 時不保留任何 GPU。
- `reserved_gpus`（`--reserve`）絕不會分配出去，例如留一張給介面的推論使用。
- 工作的預設 `gpus`：機器有 GPU 時為 1，否則為 0。沒有模型節點的 pipeline 為 0。

## 參數掃描

`add_sweep(recipe, grid)` 為笛卡兒積的每一點排入一個工作；`expand_grid` 把 `{"optim.lr": [0.01, 0.02], "train.batch": [16]}` 轉成 `--set` 清單。所有工作先檢查，再以單一交易排入：有任何組合跑不起來時，什麼都不會排入。

`add_study(plan)` 排入檢查過的實驗組：每個變體搭配每個種子（[實驗設計](experiment-design.md)）。參數掃描與實驗組存在同一張資料表（`sweeps`）；實驗組另有 `plan`，它的工作另有 `variant` 與 `seed`。實驗組若要求提前停止，讀到新評估結果的那一輪可能會結束該工作（`stop_reason`；狀態 `cancelled`）。繼續執行的工作不再適用（`stop_exempt`）。

## 使用方式

已在 CPU 上驗證（`CVLIB_GPUS=` 為空）：

```bash
cvlib queue add configs/recipes/yolox_nano_coco.yaml --kind bench
cvlib queue run --interval 1 --exit-when-idle
cvlib queue ls --all
```

- `Scheduler.add` 會拒絕不存在的配方檔；CLI 也接受配方名稱（`cvlib.catalog.find_recipe`），並提示相近的名稱。

```bash
cvlib queue sweep configs/recipes/yolox_s_coco.yaml --grid optim.lr=0.01,0.02 train.batch=16
cvlib queue add configs/recipes/yolox_s_coco.yaml --kind eval -- --weights yolox_s
cvlib queue log 3 -n 100
```

其他動作：`show`、`cancel`、`pause`、`resume`、`priority <job> <n>`（數字大的先執行）。完整選項：[USAGE.md](../USAGE.md)。

## 測試

[`tests/test_scheduler.py`](../../../tests/test_scheduler.py)（生命週期、復原、分配 GPU、參數掃描、指令；不需要程序的地方使用假的啟動器）、[`tests/test_service.py`](../../../tests/test_service.py)（鎖、背景服務，以模擬的 `nvidia-smi` 測試他人的 GPU）。

## 擴充

新增工作種類只需在 `cvlib/job_kinds.py` 加一個 `Kind`：排入前的檢查、指令與優先順序。它的指令要寫出 `metrics.jsonl`（進度）與 `result.json`。排程器不認得任何種類的名稱。`POST /api/jobs` 接受 `KINDS` 中的任何種類；介面中排入工作的表單依種類寫在 `web/src/pages/`。

## 相關文件

[終端介面](terminal-interface.md) · [訓練](data-and-training.md) · [伺服器與介面](server-and-gui.md) · [Pipeline](pipelines.md) · [架構](../architecture.md)
