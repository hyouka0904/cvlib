# 影像分類

單標籤、多類別的影像分類：每張圖片一個類別。它與偵測共用模型圖、recipe、訓練器基礎、排程器、標註工具與 pipeline，另外加上分類 head、每個階段都會檢查的類別對照表、分類報告，以及能分類整張圖片或偵測裁切的 pipeline 節點。

## 用途與範圍

- 從指令或介面以分類器訓練、評估、預測與預標註。
- 在分類專案中為整張圖片標註（類別就是專案的圖片標籤）。
- 在 pipeline 中為偵測模型的每個偵測分類（偵測 → 裁切 → 分類），每個類別都能對回原圖座標中的框。
- 靜態圖片，每張一個類別。一張圖片有多個類別時：[多標籤分類](multi-label.md)。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/classify.py`](../../../cvlib/modules/classify.py) | 模型圖元件 `GlobalPool`（avg / max / avgmax）與 `ClassifierHead` |
| [`cvlib/detectors/classifier.py`](../../../cvlib/detectors/classifier.py) | `ClassScores`、`ClassificationCriterion`（cross-entropy、label smoothing）、`ClassificationPostprocess` |
| [`cvlib/data/classification.py`](../../../cvlib/data/classification.py) | 類別對照表（`class_map`、`check_class_map`、`ClassMapError`）、`ClassificationDataset`、轉換、載入器 |
| [`cvlib/engine/classify.py`](../../../cvlib/engine/classify.py) | `ClassificationTrainer`, `classification_report`, `evaluate_classifier`, `confusion_matrix` |
| [`cvlib/engine/predictor.py`](../../../cvlib/engine/predictor.py) | `ClassifierPredictor`, `resolve_classes` |
| [`cvlib/tasks.py`](../../../cvlib/tasks.py) | `classify` 任務與相容性檢查 |
| [`cvlib/annotate/classes.py`](../../../cvlib/annotate/classes.py)、[`prelabel.py`](../../../cvlib/annotate/prelabel.py) | 分類專案、可用數量、快照、`prelabel_classify` |
| [`cvlib/pipeline/classify_nodes.py`](../../../cvlib/pipeline/classify_nodes.py) | `crop_detections`，節點 `crop`、`classification_model`、`image_output` |
| [`cvlib/viz.py`](../../../cvlib/viz.py) | `draw_classification`, `draw_box_classifications` |
| [`configs/models/resnet18_cls.yaml`](../../../configs/models/resnet18_cls.yaml) | 基準模型圖（torchvision ResNet-18 的結構） |
| [`configs/recipes/resnet18_cls.yaml`](../../../configs/recipes/resnet18_cls.yaml)、[`resnet18_cls_synthetic_smoke.yaml`](../../../configs/recipes/resnet18_cls_synthetic_smoke.yaml) | 以 ImageNet 初始化的 recipe（224 px）與 CPU 試跑 recipe（64 px） |
| [`scripts/make_synthetic_cls.py`](../../../scripts/make_synthetic_cls.py) | 可重現的顏色資料集（red / green / blue）與偵測場景 |
| [`web/src/components/ClassificationReport.tsx`](../../../web/src/components/ClassificationReport.tsx)、[`ImageResults.tsx`](../../../web/src/components/ImageResults.tsx) | 實驗報告；靜態圖片的 pipeline 結果 |

## 基準模型

`resnet18_cls` 是一張模型圖：`stem` 與 `res2`–`res5`（basic block，torchvision 的結構）、`pool`（`GlobalPool`）與 `head`（`ClassifierHead`）。節點編號與 cvlib 的 ResNet 骨幹相同，所以 `resnet18_imagenet_tv` 來源能透過 `torchvision_resnet_cls` 轉換器載入 torchvision 的 ImageNet 權重（輸出與 torchvision 完全一致）。recipe 依資料設定 `num_classes`，因此微調時 1000 類的 `fc` 會因形狀不符而略過。任何骨幹特徵圖都可以接 `ClassifierHead`（收到特徵圖時它會自己做 pooling）；模型圖編輯器把這兩個元件列在「頭部」與「頸部」。

`resnet34_cls`、`resnet50_cls` 與 `resnet101_cls` 是較大的 ResNet，節點編號相同。

## 有公開準確率的 ImageNet 分類器

`resnet18_imagenet`、`resnet34_imagenet`、`resnet50_imagenet` 與 `resnet101_imagenet` 是完整的 1000 類分類器，使用 *ResNet strikes back*（Wightman et al., 2021，procedure A1；Apache-2.0）的權重：224 px 的 top-1 為 71.5、76.4、80.4 與 81.5 %。它們不需要訓練就能使用，其骨幹（`resnet50_a1_in1k_backbone` 等）可作為其他模型的起點。

```bash
cvlib predict configs/recipes/resnet50_imagenet.yaml photo.jpg --weights resnet50_a1_in1k
cvlib eval configs/recipes/resnet50_imagenet.yaml --weights resnet50_a1_in1k   # 需要 ImageNet val
```

驗證集是每個 WordNet id 一個子資料夾的資料夾（`$CVLIB_HOME/datasets/imagenet/val/n01440764/...`）。公開數字取決於縮放方式，所以這些 recipe 設定 `input.crop_ratio: 0.95` 與 `input.interpolation: bicubic`（Pillow 的抗鋸齒縮放；另有 `bilinear`，以及預設的 `linear`，即 OpenCV 的方法）。

## 類別對照表

類別對照表是資料集各類別的清單 `[{id, name}]`，依類別編號排序。網路的第 `k` 個輸出就是第 `k` 項。同一份清單保存在：

- 檢查點（`classes`，與權重放在一起），
- 執行的 `recipe.yaml`（`classes`、`class_names`、`num_classes`）與 `run_info.json`，
- 分類報告（`classes`）。

`check_class_map(expected, found, where)` 比較兩份對照表，不同時產生 `ClassMapError`，指出第一個不同的索引（只有順序不同時也會說明）。它在這些時候執行：訓練接續、`cvlib eval` 以檢查點評估資料集（結束碼 2）、pipeline 節點載入分類器，以及預標註把模型類別對應到專案標籤（先比編號與名稱，再比名稱；不認得的類別會列出）。

## 資料

`ClassificationDataset` 讀取標註只有 `category_id` 的 COCO 格式檔（分類快照寫出的格式，`"task": "classify"`），或每個類別一個子資料夾的資料夾。沒有標籤或有多個標籤的圖片會略過，並計入 `skipped`（`unlabeled`、`multiple`）；偵測用的檔案會被拒絕。訓練使用隨機縮放裁切、翻轉與可選的 HSV 擾動（`augment.pipeline: classify`）；驗證與推論以 `input.resize` 縮放：`center_crop`（預設；除非設定，`input.crop_ratio` 為 0.875、`input.interpolation` 為 `linear`）、`stretch` 或 `letterbox`。分類器不接受 `keep_ratio`（輸入大小不固定），偵測與分割模型不接受 `center_crop`（會切掉框）。

## 訓練、評估與 best.pt

recipe 的模型圖任務是 `classify` 時，`cvlib train` 使用 `ClassificationTrainer`。每次驗證把 `top1`、`macro_f1`、`val_loss`（超過五個類別時另有 `top5`）寫入 `metrics.jsonl`，並把完整報告寫入 `classification.json`：

| 欄位 | 內容 |
|---|---|
| `metrics` | `top1`、`macro_f1`、`val_loss`，可能有 `top5` |
| `per_class` | 各類別的 support、predicted、precision、recall、F1 |
| `confusion` | `confusion[true][pred]` 的數量 |
| `predictions` | 每張圖片：`true`、`pred`、`score`、`true_score`、`top`、`file`、`image_id` |
| `epoch`, `best_epoch`, `val_counts`, `train_counts` | 由訓練器寫出時才有 |

`best.pt` 是 top-1 最高的 epoch；相同時取驗證 loss 較低的。`cvlib eval` 印出相同的報告（`--save` 也會寫出 `classification.json`）；`cvlib predict` 分類一個檔案或一個資料夾。

## 標註與預標註

以任務 `classify` 建立的專案（`cvlib annotate new --task classify`，或介面的新增專案視窗）以圖片標籤作為類別；只接受標籤標註。圖片完成（已完成或已審核）且剛好有一個已接受的類別時，才算已標註。可用數量卡片與訓練視窗會顯示有多少圖片已標註，以及多少因為未標註、只有待確認的預測、有多個類別、未完成或是影片而排除。快照依類別切分。

以分類器執行 `prelabel` 時，每張圖片寫入一個待確認的標籤，附上信心與前幾名類別。已有接受的類別的圖片絕不會更動；先前的模型預測會被取代。在標註工具中，1–9 選擇類別、A 接受建議、X 拒絕、Enter 完成圖片（只有剛好一個類別時）。`analyze` 模式只適用於偵測，會被拒絕。從專案移除的類別，其標籤在任何地方都不算類別。

**每個類別一個資料夾**（格式 `folders`）：`zebra/0001.jpg` 的類別是 `zebra`，`train/zebra/0001.jpg` 也是。資料集還沒有的圖片會加入；已有的圖片（依內容比對，不論檔名）只加上類別。不在任何資料夾中的圖片會排除並計數。在圖形介面中：「匯入標註」並選擇 ZIP，或在「加入圖片或影片」選電腦上的資料夾並勾選「子資料夾就是類別」；後者與指令都會讓檔案留在原處：

```bash
cvlib annotate new animals --task classify --labels zebra giraffe
cvlib annotate import 1 path/to/folders --format folders     # 或 ZIP，其中的圖片會複製
cvlib annotate export 1 classes.zip --format folders         # 已完成且剛好一個類別的圖片
```

匯出與匯入也使用上述的分類檔案格式（`"task": "classify"`，每個標註一個 `category_id`，沒有框）；以 `format=coco` 匯出的檔案，`ClassificationDataset` 可以直接讀取。匯入時依檔名對應圖片、依名稱對應類別（缺少的類別會新增）；待確認的預測保持待確認。分類專案不接受 YOLO、VOC 與 MOT，匯入含有框的檔案也會被拒絕。

## Pipeline

| 節點 | 輸入 → 輸出 | 說明 |
|---|---|---|
| `crop`（轉換） | `image`, `detections` → `crops` | `padding`、`min_size`、`max_crops`；框會裁到圖片範圍內 |
| `classification_model`（模型） | `image` 或 `crops`（剛好一個） → `classifications` | `recipe` + `weights`，或 `job`；`top_k`、`batch` |
| `image_output`（輸出） | `frames` → 每張輸入圖片一個圖檔 | 以來源圖片命名 |

裁切會保留偵測的索引，所以每個類別都能對回原圖像素中的框。略過的框會附上原因（`invalid`、`outside`、`empty`、`small`、`limit`）；沒有偵測的影格得到空的結果。`json_output` 對整張圖片的分類寫出 `classification`，對裁切寫出 `objects`：每個偵測有 `box`、`det_label`/`det_name`/`det_score`，以及 `cls_label`/`cls_name`/`cls_score`/`cls_top`/`crop_box` 或 `skip_reason`。範本：`classify-images`（圖片 → 分類器 → 疊圖／JSON）與 `detect-classify`（圖片 → 偵測模型 → 裁切 → 分類器 → 疊圖／JSON），偵測模型與分類器的權重分別選擇。結果頁列出每張圖片的疊圖，以及把每個框（編號與疊圖相同）連到類別的表格。

## 使用方式

```bash
python scripts/make_synthetic_cls.py $CVLIB_HOME/datasets/synthetic_cls --scenes 160
cvlib train configs/recipes/resnet18_cls_synthetic_smoke.yaml
cvlib eval configs/recipes/resnet18_cls_synthetic_smoke.yaml --weights runs/<run>/best.pt
cvlib predict runs/<run>/recipe.yaml images/ --weights runs/<run>/best.pt --save classes.json
cvlib pipeline template detect-classify -o dc.yaml --images scenes/val --recipe det.yaml --weights det.pt \
  --classifier-recipe runs/<run>/recipe.yaml --classifier-weights runs/<run>/best.pt
cvlib pipeline run dc.yaml
```

## 測試

[`tests/test_classification.py`](../../../tests/test_classification.py)（轉換器、已知答案的指標、資料集、指令、類別對照表不符、介面推論）、[`tests/test_classification_annotate.py`](../../../tests/test_classification_annotate.py)、[`tests/test_pipeline_classify.py`](../../../tests/test_pipeline_classify.py)、[`tests/test_annotate_api.py`](../../../tests/test_annotate_api.py) 中的分類流程；網頁：`web/src/lib/classify.test.ts`。

## 相關文件

[模型圖與任務](model-graph.md) · [資料與訓練](data-and-training.md) · [標註](annotation.md) · [Pipeline](pipelines.md) · [決策 D12–D13](../design/decisions.md)
