# 架構

cvlib 的各個套件如何配合，以及資料如何流過訓練、佇列、介面與 pipeline。各元件在自己的[功能文件](DEVELOPMENT.md#功能文件)裡說明。

## 分層

```mermaid
flowchart TB
  subgraph Entry["入口"]
    CLI["cli（cvlib …）"]
    TUI["tui（只打 cvlib：終端介面）"]
    SRV["server（FastAPI + 網頁介面）"]
  end
  subgraph Services["服務"]
    SCH[scheduler]
    ANN[annotate]
    PIPE[pipeline]
  end
  subgraph Engine["引擎"]
    ENG["engine（訓練、評估、預測、測速）"]
    EXP[export]
    TRK[tracking]
  end
  subgraph Models["模型"]
    API["api（recipe → 偵測模型）"]
    DET[detectors]
    MOD[modules]
    GR[graph]
    TASK[tasks]
    W[weights]
  end
  subgraph Foundation["基礎"]
    CORE["core（登記、recipe、結構）"]
    DATA[data]
    OPS[ops]
  end
  CLI --> SCH & ANN & PIPE & ENG & EXP & TRK
  SRV --> SCH & ANN & PIPE & ENG
  TUI --> SCH & ANN
  SCH -. "子行程：python -m cvlib" .-> CLI
  PIPE --> ENG & TRK
  ANN --> ENG
  ENG --> API & DATA & TASK
  API --> DET & GR & W
  DET --> MOD & OPS
  MOD --> GR
  GR --> CORE
  DATA --> CORE & OPS
```

箭頭由使用者指向被依賴者。入口（`server`、`cli`、`tui`、`app`）建立在其他部分之上；下層不會匯入任何入口，伺服器不匯入其他入口，FastAPI 只由 `server`、`cli` 與 `app` 匯入（`tests/test_layers.py`）。所以介面提供的功能都寫在它的下層：路由或指令只負責讀取輸入、呼叫函式、顯示答案。`annotate`、`assist`、`data`、`engine`、`graph` 與 `weights` 在第一次使用時才匯入公開名稱（[D53](design/decisions.md#d53-只在用到的地方載入-pytorch)）。在這條線以下，有些匯入會在函式內向上（延遲匯入），例如 `scheduler` 匯入 `pipeline.spec` 與 `tasks` 來檢查工作。

`web/` 裡的介面是獨立的程式，只認得 API（[前後端分離](features/server-and-gui.md#伺服器與介面分離)）。

| 套件 | 職責 | 文件 |
|---|---|---|
| `core` | 註冊表（`MODULES`, `CRITERIA`, `POSTPROCESS`, `TRANSFORMS`, `DATASETS`, `TRACKERS`, `PIPELINE_NODES`）、recipe 的載入與覆寫、`Args` 結構；`files`：取代與讀取別的程式正開著的檔案（Windows） | [模型圖](features/model-graph.md) |
| `graph`, `modules`, `tasks` | 模型圖 YAML → 檢查過、推導出形狀的 `GraphModel`；元件；任務表 | [模型圖](features/model-graph.md) |
| `detectors`, `ops` | 每個系列的 criterion 與 postprocess；框與遮罩運算 | [偵測模型](features/detectors.md) |
| `data` | COCO 資料集、增強流程、loader；類別編號遮罩；骨架與關鍵點裁切；骨架軌跡的視窗 | [訓練](features/data-and-training.md)、[語意分割](features/semantic-segmentation.md)、[關鍵點](features/keypoint-estimation.md)、[動作](features/action-recognition.md) |
| `engine` | 訓練器、評估器、錯誤分解、測速、來源紀錄、預測器、`inference`（供伺服器、`cvlib stream` 與預標註使用的已載入模型）；分類、分割、關鍵點與動作的訓練器和報告 | [訓練](features/data-and-training.md)、[評估](features/evaluation-and-benchmarks.md)、[分類](features/classification.md)、[語意分割](features/semantic-segmentation.md)、[關鍵點](features/keypoint-estimation.md)、[動作](features/action-recognition.md) |
| `weights`, `export`, `api` | 官方檢查點與轉換器、ONNX、recipe → 偵測模型 | [推論與匯出](features/inference-export-weights.md) |
| `kits` | 較新的任務，每個任務一個類別，共用訓練器、評估、預測與報告 | [任務套件](features/task-kits.md) |
| `stream` | 只讀最新影格，每個即時畫面一個工作執行緒；由伺服器與 `cvlib stream` 使用 | [即時串流](features/live-stream.md) |
| `scheduler` | SQLite 工作佇列、每個佇列唯一的排程器與其背景服務、worker 程序、GPU | [排程器](features/scheduler.md) |
| `annotate` | 標註資料庫、格式、預標註、影片軌跡、像素遮罩、全景區段、影片物件遮罩、文字、異常、關鍵點實例、軌跡的動作區段 | [標註](features/annotation.md)、[動作](features/action-recognition.md) |
| `assist` | 以 Segment Anything 協助標註，由伺服器呼叫 | [語意分割](features/semantic-segmentation.md) |
| `tracking` | 追蹤器、MOT 檔、指標、合成影片 | [追蹤](features/tracking.md) |
| `pipeline` | 影片推論與追蹤的節點圖；裁切、分類、分割與關鍵點節點；處理完整骨架軌跡的動作節點與端到端分數 | [Pipeline](features/pipelines.md)、[分類](features/classification.md)、[語意分割](features/semantic-segmentation.md)、[關鍵點](features/keypoint-estimation.md)、[動作](features/action-recognition.md) |
| `server`, `web/` | REST API、WebSocket、React 介面 | [伺服器與介面](features/server-and-gui.md) |
| `tui` | 直接使用排程器資料庫的終端介面；不開連接埠 | [終端介面](features/terminal-interface.md) |
| `projects.py` | 每種標註專案的格式、適用模型與第一個 recipe；由 `annotate`、`cli` 與 `server` 使用 | [伺服器與介面](features/server-and-gui.md) |
| `first_steps.py` | 第一次使用的四個步驟完成了哪些；由 `server`、`tui` 與 `cli` 使用 | [伺服器與介面](features/server-and-gui.md) |
| `evaluation.py` | `evaluate`：各任務模型的分數，以值回傳；由 `cli` 與 `analysis` 使用 | [評估](features/evaluation-and-benchmarks.md) |
| `run_folder.py` | 工作在其資料夾中留下的內容：該用哪份權重，以及可能不存在或只寫到一半的紀錄；由所有介面使用 | |
| `job_model.py` | 一個工作對應哪個模型，或為什麼沒有；由 `tui`、`annotate`、`analysis` 與 `pipeline` 使用 | [排程器](features/scheduler.md) |
| `errors.py` | 輸入有誤或程式缺陷：哪些錯誤要顯示 traceback | |
| `catalog.py` | recipe、模型圖、權重與已發表結果；由 `server` 與 `tui` 使用 | [評估](features/evaluation-and-benchmarks.md) |
| `compare.py`, `fairness.py` | 並列多個工作與已發表模型，並指出它們之間的差異；由 `server` 與 `tui` 使用 | [比較報告](features/comparison-report.md) |
| `study.py`, `study_report.py`, `stats.py` | 把一個 recipe 的多個種子與變體整理成一張表，附區間與檢定；由 `server`、`cli` 與 `tui` 使用 | [實驗設計](features/experiment-design.md) |
| `analysis` | 訓練好的模型表現如何：干擾、特徵、熱力圖、圖表；執行一般的評估，透過 `engine/probe.py` 取得過程。也包括資料裡有什麼、訓練的時間花在哪裡；由 `server`、`cli` 與 `tui` 使用 | [模型分析](features/model-analysis.md)、[資料探索](features/data-exploration.md) |
| `distill.py` | 訓練時在旁的教師模型；它的項目加入 `detectors/losses.py` 中 recipe 的 loss | [微調](features/fine-tuning.md) |
| `scene` | 帶相機資訊的照片：匯入、檢查、快照、COLMAP 工作；新視角與表面的指標；給檢視器的 3D 檔案；由 `external`、`server` 與 `cli` 使用 | [3D 場景](features/scenes.md) |
| `app` | 包住介面的桌面視窗；在這台機器或透過 `ssh` 在另一台啟動伺服器 | [桌面 APP](features/desktop-app.md) |
| `custom` | 把使用者自己的 `nn.Module` 檔案當元件、以引數名稱呼叫自己的函式、每次執行保存程式碼副本 | [自己的模組](features/own-modules.md) |
| `experiment`, `kits/own` | 內建任務以外的實驗：在 cvlib 訓練迴圈中執行使用者的類別 | [自己的訓練](features/own-training.md) |
| `external` | 為 cvlib 以外的模型計分：預測檔與 ONNX 檔 | [外部模型](features/external-models.md) |
| `cli` | `cvlib` 指令（`cvlib/cli/main.py`） | [USAGE.md](USAGE.md) |

## 模型的建立

```mermaid
flowchart LR
  R["recipe YAML"] --> L["load_recipe（路徑、${CVLIB_HOME}、--set）"]
  L --> G["模型圖 YAML（+ scale）"] --> RS["resolve：形狀與 stride"] --> GM[GraphModel]
  L --> C["criterion（CRITERIA）"] & P["postprocess（POSTPROCESS）"] & IS[InputSpec]
  GM & C & P & IS --> D[Detector]
  W["權重（來源／path:converter／檢查點）"] --> LP[load_pretrained] --> D
```

## 訓練

`cvlib train` → `Trainer`（每個任務的訓練器都繼承 `engine/base.py` 的 `BaseTrainer`）：依 recipe 準備資料與增強、規劃有效批次大小、AMP、EMA、學習率排程，定期執行 `COCOEvaluator` → 在工作目錄寫出 `metrics.jsonl`、`last.pt`／`best.pt`、`run_info.json`、`errors.json`。DDP 在 Linux 上透過 `torch.distributed.run` 執行。帶有 `classify` 任務的模型圖改用 `ClassificationTrainer`（迴圈、優化器、學習率排程與檢查點格式相同；驗證時寫出 top-1、macro F1、混淆矩陣與 `classification.json`）。類別對照表隨檢查點保存；見[影像分類](features/classification.md)。`semantic_seg` 模型圖用 `SegmentationTrainer`（前者的子類別）：驗證以原始圖片大小進行，寫出 mIoU、像素準確率、各類別 IoU、`segmentation.json` 與驗證圖片的預測遮罩；`best.pt` 依 mIoU 選出。見[語意分割](features/semantic-segmentation.md)。`keypoint` 模型圖用 `KeypointTrainer`（top-down：每個實例依它的框用一次仿射轉換裁切，head 預測熱圖，再用反轉換把點對回原圖）；驗證時寫出 PCK、各關鍵點誤差與 `keypoints.json`，`best.pt` 依 PCK 選出，骨架與裁切設定隨檢查點保存。見[關鍵點估計](features/keypoint-estimation.md)。

有「套件」（`tasks.py` 的 `Task.kit`）的任務共用 `KitTrainer`；套件提供資料、指標與預測。見[任務套件](features/task-kits.md)與 [D28](design/decisions.md)。

## 佇列與介面

```mermaid
sequenceDiagram
  participant B as 瀏覽器
  participant S as 伺服器 (FastAPI)
  participant Q as 排程器執行緒
  participant DB as SQLite ($CVLIB_HOME/cvlib.db)
  participant W as worker 行程
  B->>S: POST /api/jobs
  S->>Q: add()（檢查 recipe）
  Q->>DB: 工作已排入
  loop 每個週期
    Q->>DB: 空閒的 GPU，依優先順序取下一個工作
    Q->>W: python -m cvlib.scheduler.worker dir -- cvlib train …
    W-->>W: .job.lock, job.log, metrics.jsonl
    Q->>DB: 讀入指標，取得結束代碼 (.job_exit)
  end
  S-->>B: WebSocket /api/ws：工作、指標、GPU
```

同一個資料庫也放標註的資料表。重新啟動伺服器不會停止工作：新的排程器透過鎖定檔接手它們。

## Pipeline 與追蹤

```mermaid
flowchart LR
  V[video_input] --> M["detection_model / instance_seg_model"] --> T["sort / bytetrack"]
  M <-. 快取 .-> C[("$CVLIB_HOME/cache/detections")]
  T --> VZ[visualization] --> VO[video_output]
  T --> MO[mot_output] & JO[json_output]
  MO --> E["追蹤評估：HOTA / CLEAR / IDF1"]
  JO --> A["送到標註：關鍵影格軌跡"]
```

單張圖片的 pipeline 使用相同的執行環境：

```mermaid
flowchart LR
  I[image_input] --> D[detection_model] --> CR[crop] --> CL[classification_model]
  I --> CR
  I -. "classify-images" .-> CL
  CL --> VZ[visualization] --> IO[image_output]
  CL --> JO["json_output（objects：框 ↔ 類別）"]
  I -. "segment-images" .-> SG[segmentation_model] --> MO["mask_output（遮罩、疊圖、classes.json）"]
```

## 磁碟上的資料

| 路徑 | 內容 |
|---|---|
| `configs/models/`, `configs/recipes/` | 內建模型圖與 recipe（設定編號 `builtin/…`）；安裝版的 cvlib 把它們放在 wheel 的 `cvlib/share/`，或[安裝位置](guides/install.md#東西放在哪裡)的 `share/<n>/` |
| `$CVLIB_HOME`（預設 `~/.cvlib`；由 cvlib 建立時只有擁有者能讀取） | `cvlib.db`、`cvlib.db.scheduler.*`（執行佇列的程式的鎖定、狀態與日誌）、`server_token`、`tui.json`、`tui_history`、`app.json`（用過的主機）與 `app/`（視窗保存的內容）、`modules.json`（自己的模組）、`trusted_code/`、`runs/`、`weights/`、`datasets/`、`configs/`（使用者的模型圖與 recipe）、`pipelines/`、`annotate/`、`uploads/`、`cache/` |
| `benchmarks/results/` | 結果紀錄；`benchmarks/TABLE.md` 由它們產生 |
| `cvlib/server/static/` | 建置好的介面（不進 git，由 `npm run build` 產生） |
