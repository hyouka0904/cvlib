# 資料與訓練

資料集、增強流程與 `Trainer`：從 recipe 到 `best.pt` 之間，`cvlib train` 做的所有事情。

## 用途與範圍

- 內部只有一種標註格式：COCO JSON。VOC 與其他資料集先轉換（[`scripts/voc_to_coco.py`](../../../scripts/voc_to_coco.py)）；[標註工具](annotation.md)的快照也寫成 COCO。
- 所有偵測模型系列與實例分割共用一個訓練器：AMP、EMA、梯度累積、檢查點／接續、DDP（只限 Linux）、定期評估、排程器可以即時讀取的指標紀錄。
- recipe 給的是**有效**總批次；每個裝置的批次與梯度累積依硬體推算，所以同一份 recipe 在小 GPU 與多張 GPU 上的執行可以相比。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/data/coco.py`](../../../cvlib/data/coco.py) | `COCODetection`：圖片、框、連續的標籤、選用的多邊形 |
| [`cvlib/data/transforms.py`](../../../cvlib/data/transforms.py) | 縮放（`letterbox`、`stretch`、`keep_ratio`、`resize_image`）、訓練用的轉換、`MosaicDataset`、`RTMDetTrainDataset` |
| [`cvlib/data/loader.py`](../../../cvlib/data/loader.py) | `build_loader`, `collate` |
| [`cvlib/data/names.py`](../../../cvlib/data/names.py) | `COCO80`, `VOC20`, `recipe_class_names` |
| [`cvlib/engine/base.py`](../../../cvlib/engine/base.py) | `BaseTrainer`：各任務訓練器共用的準備、訓練迴圈、檢查點與執行紀錄；`plan_batches`、`steps_per_epoch`、`build_param_groups`、`build_optimizer`、`build_lr_schedule`、`freeze_nodes` |
| [`cvlib/engine/trainer.py`](../../../cvlib/engine/trainer.py) | `Trainer`：偵測與實例分割 |
| [`cvlib/engine/schedule.py`](../../../cvlib/engine/schedule.py) | `WarmupCosine`, `WarmupConstant`, `WarmupMultiStep`, `WarmupFlatCosine` |
| [`cvlib/engine/ema.py`](../../../cvlib/engine/ema.py)、[`precision.py`](../../../cvlib/engine/precision.py)、[`dist.py`](../../../cvlib/engine/dist.py)、[`logger.py`](../../../cvlib/engine/logger.py) | EMA、AMP 型別的選擇、DDP 輔助函式、指標紀錄 |

## 資料

- `COCODetection(ann_file, img_dir, transform, with_masks)` 把 COCO 的 category id 對應到連續的標籤 `0..C-1`（`num_classes`）。圖片以 OpenCV 讀成 BGR。
- 每個轉換都回傳 `(image CHW float32 BGR 0-255, boxes xyxy, labels, meta)`；正規化在模型內由 `Detector` 進行（[偵測模型](detectors.md#detector)）。
- `ValTransform` 只縮放。`meta` 帶有比例與原始大小，用來把預測對回原圖。

### 增強流程（`augment.pipeline`）

| 流程 | 使用者 | 步驟 |
|---|---|---|
| `yolox`（預設） | YOLOX, FCOS | `MosaicDataset`（mosaic、隨機仿射、mixup）→ `TrainTransform`（HSV、翻轉、縮放、移除過小的框） |
| `detr` | RT-DETR, D-FINE | `DETRTrainTransform`：光度擾動、縮小外擴、SSD IoU 裁切、翻轉、拉伸縮放 |
| `rtmdet` | RTMDet | `RTMDetTrainDataset`：第 1 階段在 2× 畫布上做 mosaic 並使用 mixup 快取，第 2 階段不用 |
| `seg` | YOLOX-Seg | `SegTrainTransform`：HSV、翻轉、隨機仿射，多邊形隨圖片移動（沒有 mosaic／mixup） |

最後 `schedule.no_aug_epochs` 個 epoch 關閉強增強（`enable_mosaic`、`strong`）；YOLOX 這時也會加入 L1 loss（`use_l1`）。

## 訓練

```mermaid
flowchart TD
  A[load_recipe + 覆寫] --> B[Trainer.__init__]
  B --> B1[check_recipe：任務、資料、遮罩]
  B --> B2[資料集與增強]
  B --> B3["detector_from_recipe；預訓練權重"]
  B --> B4["plan_batches：每裝置批次 x 行程數 x 累積"]
  B --> B5[優化器分組、學習率排程、AMP、EMA、DDP]
  B --> C{epoch 迴圈}
  C --> D[小批次：forward、loss / accumulate、backward]
  D --> E[優化器更新、學習率、EMA、每 log_interval 記錄]
  E --> C
  C --> F[每個 epoch 寫 last.pt]
  C --> G[每 eval_interval 評估]
  G --> H[依任務主要指標寫 best.pt]
  G --> I[最終評估後寫 errors.json]
```

訓練器讀取的 recipe 鍵（預設值在 [`trainer.py`](../../../cvlib/engine/trainer.py) 與 [`base.py`](../../../cvlib/engine/base.py)）：

| 區段 | 鍵 |
|---|---|
| `data` | `img_size`, `num_workers`, `train`／`val`（`ann_file`, `img_dir`） |
| `optim` | `type`（`SGD`／`AdamW`／`Adam`／`Adadelta`）、`lr`、`base_batch`（LR 隨有效批次縮放）、`weight_decay`、`momentum`、`nesterov`、`betas`、`rho` 與 `eps`（Adadelta）、`group_lr_mult` |
| `schedule` | `type`（`cosine`, `constant`, `exponential`, `multistep`, `flat_cosine`, `poly`）、`epochs`、`warmup_epochs`／`warmup_steps`、`no_aug_epochs`、`min_lr_ratio`、`milestones`、`gamma`、`decay_steps`（`exponential`：每乘一次 `gamma` 的步數）、`flat_epochs`、`power`、`warmup_ratio`（`poly`：暖身占總步數的比例） |
| `train` | `batch`（有效）、`device_batch`、`amp`（`auto`／`bf16`／`fp16`／`fp32`）、`ema`、`ema_decay`、`clip_grad`、`multi_scale`、`freeze_nodes`、`eval_interval`、`save_interval`、`log_interval`、`max_steps`、`seed`、`tensorboard` |
| `lora`, `distill` | 在預訓練權重旁訓練一小部分；向教師學習（[微調](fine-tuning.md)） |
| 最上層 | `pretrained`（官方來源名稱，或 `{path, converter}`）、`num_classes`（必須與訓練集一致） |

- norm 層與 bias 沒有 weight decay（`build_param_groups`）。
- 每個 epoch 最後不滿的批次會丟棄，除非某個程序因此完全沒有批次。
- recipe 與 `--set` 中的數字可以寫成 `1e-4`（單純的 YAML 1.1 會把它讀成文字）。路徑（`ann_file`、`img_dir`、`mask_dir`、`root`……）相對於 recipe 檔。
- `cvlib train --weights <value>` 取代 `pretrained`，形式同 [`weights_spec`](inference-export-weights.md#權重)；介面的初始權重也使用它。
- `amp: auto` 在支援時選 bf16，在其他 CUDA 裝置選 fp16，在 CPU 選 fp32。
- DDP 從 `torchrun` 的環境變數啟動（`engine/dist.py`）；在 Windows 上只能單 GPU 訓練。

### 輸出（`--work-dir`，預設 `runs/<recipe stem>`）

| 檔案 | 內容 |
|---|---|
| `metrics.jsonl` | 每個紀錄步驟一行 JSON（`step`、`phase`、`time`、指標值）；排程器即時讀取 |
| `last.pt`, `best.pt`, `epoch_<n>.pt` | 模型、EMA、優化器、scaler、epoch、step、最佳 AP 與 RNG 狀態（以不可分割的方式寫入） |
| `run_info.json`, `recipe.yaml` | 來源（git commit、recipe 雜湊、硬體、版本、種子、批次規劃）與解析後的 recipe |
| `errors.json` | 最後一次評估的錯誤分解（[評估](evaluation-and-benchmarks.md)） |

接續（`--resume last.pt`）會還原以上全部，所以訓練從停下的地方繼續（使用 DDP 時，RNG 狀態是 rank 0 的；其他 rank 依 epoch 重新設定種子）；對於暫停或當掉的訓練工作，排程器會自動這麼做（[排程器](scheduler.md)）。

## 範例

```bash
python scripts/make_synthetic.py ~/.cvlib/datasets/synthetic
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke --set train.batch=4
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke --resume runs/smoke/last.pt
```

```python
from cvlib.core.config import load_recipe
from cvlib.engine.trainer import Trainer

recipe = load_recipe("configs/recipes/yolox_synthetic_smoke.yaml", ["schedule.epochs=1", "train.max_steps=2"])
metrics = Trainer(recipe, "runs/api-smoke", device="cpu").train()   # 最後一次驗證的指標
print(metrics["AP"])
```

## 錯誤

- 以下情況 `Trainer` 會在訓練前產生 `ValueError`：不相容的 recipe（`check_recipe`）、不認得的增強流程或 `amp` 模式、`num_classes` 與訓練集不符，或在沒有遮罩分支的模型上使用 `seg` 流程。
- 實例分割會檢查多邊形的涵蓋程度：允許只有框的實例，但會警告。

## 測試

[`tests/test_data_and_engine.py`](../../../tests/test_data_and_engine.py)（轉換、學習率排程、批次規劃、檢查點）、[`tests/test_train_smoke.py`](../../../tests/test_train_smoke.py)（每個系列都在 CPU 上訓練）、[`tests/test_dist.py`](../../../tests/test_dist.py)（DDP 輔助函式、兩個程序的訓練）、[`tests/test_instance_seg.py`](../../../tests/test_instance_seg.py)。

## 擴充

- 新的增強流程：在 `cvlib/data/transforms.py` 寫一個維持上述輸出格式的轉換（或資料集外層），在 `Trainer.__init__` 以新的 `augment.pipeline` 值選用；只適合某個任務時，在 `TASKS` 登記給它。
- 新的學習率排程：在 `cvlib/engine/schedule.py` 寫一個具有 `__call__(step) -> lr` 的類別，在 `build_lr_schedule` 以 `schedule.type` 選用。
- 新任務的訓練器：繼承 `BaseTrainer`（準備順序見它的說明字串），並在任務不同之處覆寫 `_losses`、`_prepare` 或 `_restore`。

## 相關文件

[模型圖](model-graph.md) · [偵測模型](detectors.md) · [評估](evaluation-and-benchmarks.md) · [排程器](scheduler.md) · [標註](annotation.md)（快照） · [微調](fine-tuning.md) · [預覽、資料探索與速度](data-exploration.md)
