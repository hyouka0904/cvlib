# 任務套件

「套件」（kit）是一個任務與其他任務不同的那一小部分。其餘一切（訓練器、評估紀錄、報告、預測、排程工作、介面頁面）都共用，所以新任務只需要一個模組、一張模型圖與一份 recipe。

| 檔案 | 職責 |
|---|---|
| [`cvlib/kits/base.py`](../../../cvlib/kits/base.py) | `Kit`（任務要實作的內容）、`Prediction`、`Metric`、`Sample`、報告格式 |
| [`cvlib/kits/run.py`](../../../cvlib/kits/run.py) | `KitTrainer`、`KitModel`（帶權重的模型）、`evaluate` 與 `predict` 指令 |
| [`cvlib/tasks.py`](../../../cvlib/tasks.py) | `Task.kit` 指定類別（`module:Class`）；允許的 criterion 與輸出 head |
| [`web/src/components/TaskReport.tsx`](../../../web/src/components/TaskReport.tsx) | 實驗頁上的報告 |
| [`tests/test_kits.py`](../../../tests/test_kits.py)、[`test_kit_tasks.py`](../../../tests/test_kit_tasks.py) | 共用程式；用各任務的試跑 recipe 從資料走到預測 |
| [`scripts/make_synthetic_kits.py`](../../../scripts/make_synthetic_kits.py) | 給試跑 recipe 的極小資料集 |

較早的任務（偵測、實例與語意分割、單標籤分類、關鍵點、骨架動作）保留自己的訓練器與頁面。

## 任務

| 任務 | 文件 |
|---|---|
| `multilabel` | [多標籤分類](multi-label.md) |
| `retrieval` | [影像檢索](image-retrieval.md) |
| `anomaly` | [異常偵測](anomaly-detection.md) |
| `depth` | [單圖深度估計](depth.md) |
| `flow` | [光流](optical-flow.md) |
| `video` | [影片分類、從像素辨識動作](video-classification.md) |
| `interaction` | [雙人互動](interaction.md) |
| `rotated` | [旋轉框物件偵測](rotated-detection.md) |
| `panoptic` | [全景分割](panoptic-segmentation.md) |
| `multitask` | [一個模型同時做分割與深度](multi-task.md) |
| `ocr` | [文字辨識（OCR）](text-recognition.md) |
| `vos` | [影片物件分割](video-object-segmentation.md) |
| `pose3d` | [3D 人體姿態](pose-3d.md) |

## 套件如何執行

```mermaid
flowchart LR
  R[recipe + 模型圖] --> K[Kit]
  K -->|dataset、collate| T[KitTrainer]
  T -->|評估| REP[report.json + samples/]
  T --> C["best.pt、last.pt（含 Kit.state）"]
  C --> M[KitModel] -->|預測| P["Prediction：JSON、圖片、表格"]
  REP --> E[實驗頁]
  P --> I[推論頁／輸出檔]
```

1. `check_recipe` 比對模型圖的任務與 criterion、增強流程（名稱同任務）和輸出 head，再呼叫 `Kit.check`。跑不起來的工作在排入時就會被拒絕。
2. `KitTrainer` 建立資料集，讓套件接手類別對照表（`Kit.adopt`），再用和其他訓練器相同的 AMP、EMA、梯度累積、接續與 DDP 程式訓練。主程序評估整個驗證集。
3. `best.pt` 依 `Kit.best` 選出，越高或越低越好由 `metric_info` 決定。檢查點存有 `task` 與 `Kit.state()`（類別對照表、骨架……）；其他任務或類別對照表的檢查點會被拒絕。
4. `cvlib eval --save x/result.json` 寫出紀錄與 `x/report.json`；`cvlib predict` 寫出圖片或影片，以及 JSON。

自己的指標（[自己的訓練](own-training.md)）會在 `Kit.evaluate` 執行模型時觀察它。每個樣本會跑好幾次模型的套件要實作 `Kit.merge_runs`；評估時不以批次呼叫模型的套件要設 `own_metrics = False`。

`report.json` 存有 `metrics`、`metric_info`、`tables`，以及 24 個最差的驗證樣本（圖片在 `samples/`）。介面不需要認得任務就能畫出它。

## 指令與 API

```bash
cvlib train   configs/recipes/<recipe>.yaml --work-dir runs/x
cvlib eval    configs/recipes/<recipe>.yaml --weights runs/x/best.pt --save runs/x_eval/result.json
cvlib predict configs/recipes/<recipe>.yaml input.jpg --weights runs/x/best.pt --output out.jpg --save out.json
cvlib bench   configs/recipes/<recipe>.yaml
```

- `GET /api/tasks`：每個任務的指標，以及預測時讀取什麼（`inputs`：`image`、`pair`、`video`、`video_mask`、`poses`）。
- `POST /api/predict` 對套件回傳 `output: {data, tables, image_jpg}`；`second` 是一對圖片的第二張。
- `GET /api/jobs/{id}/files/report.json`：報告。

在介面中：**實驗 → 新實驗**（選擇 recipe；資料集路徑寫在覆寫欄，例如 `data.train.ann_file=/data/train.json`）、實驗頁，以及**推論**。

## 新增任務

1. 現有元件不夠用時，新增模型的元件；並在 `configs/models/` 加一張 `task: <name>` 的模型圖。
2. `cvlib/kits/<name>.py`，內含 `Kit` 子類別：`dataset`、`evaluate`、`predict` 與 criterion。
3. 在 `TASKS` 加一項 `kit="<name>:<Class>"`，並在 `web/src/locales/*.json` 加入任務名稱（`task.<name>`）。
4. 一份論文設定的 recipe 與一份 `*_synthetic_smoke` recipe、測試，以及連結在上表的文件。

## 限制

除了 `vos`，每個套件都能[匯出成 ONNX](inference-export-weights.md#onnx-匯出)。`rotated`、`ocr`、`anomaly`、`panoptic` 與 `vos` 有標註專案與預標註（[標註](annotation.md)）。其餘會以訊息拒絕。
