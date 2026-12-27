# 外部模型

為不是用 cvlib 訓練的模型計分：讀取它的預測檔，或執行它的 ONNX 檔。數字由評估 cvlib 自己模型的同一套程式算出。

## 用途與範圍

- 任務：偵測、實例分割、影像分類、語意分割、關鍵點；場景的新視角與表面（[3D 場景](scenes.md#別處的結果)）只能從結果檔計分。
- 評估資料必須在這台機器上：你自己資料集的快照，或公開資料集。
- 結果到處都標示為外部，不論名稱或資料是什麼，都絕不算作復現論文。
- 不包含：執行外來的 Python 程式碼或檢查點；任務套件的任務；動作辨識。

## 快速開始

從預測檔，或從 `cvlib export` 寫出的 ONNX 檔：

```bash
cvlib external run results.json --task detect --ann val.json --images val/ --name my-detector
cvlib external run model.onnx --task detect --ann val.json --images val/ --save result.json
```

其他情況請寫一份說明檔。`template` 印出可以填寫的範本，`check` 讀取檔案但不計分：

```bash
cvlib external template detect --onnx > model.yaml
cvlib external check model.yaml
cvlib external run model.yaml --save result.json --errors
```

- **介面**：「比較」→「評測外部模型」。「檢查檔案」等同 `check`；「評估」排入一個工作。
- **終端介面**：`/external`，引數與 `cvlib external run` 相同，另有 `--gpus` 與 `--priority`。

排入的說明檔保存在 `$CVLIB_HOME/external`。

## 預測檔

| 任務 | 檔案 |
|---|---|
| `detect` | COCO 結果 |
| `instance_seg` | 帶 `segmentation` 的 COCO 結果：與圖片同大小的 RLE，或多邊形 |
| `classify` | CSV／TSV 或 JSON |
| `semantic_seg` | 資料夾，每張圖片一個類別編號 PNG，名稱與大小同圖片 |
| `keypoint` | COCO 關鍵點結果 |
| `novel_view` | 資料夾，每張測試照片一張圖（[詳細說明](scenes.md#別處的結果)） |
| `shape` | PLY、OBJ 或 GLB，或放有它們的資料夾 |

**偵測。** 框是 `[x, y, width, height]`，以原圖像素為單位。可以用 `file` 代替 `image_id`。

```json
[{"image_id": 1, "category_id": 3, "bbox": [10.5, 20, 40, 32], "score": 0.91}]
```

**分類。** 每個類別的分數（欄位以類別命名，順序不拘），或只有類別。沒有分數就沒有 top-5。

```text
file,cat,dog            file,label
a.jpg,0.9,0.1           a.jpg,cat
b.jpg,0.2,0.8           b.jpg,dog
```

**關鍵點。** 有 `ann_id` 時，每個結果屬於那個已標註的實例，分數是 PCK，與 `cvlib eval` 相同；`"keypoints": null` 代表模型沒有找到的實例。沒有它時，以論文的方式對所有人計算 OKS AP。

```json
[{"image_id": 1, "category_id": 1, "ann_id": 7, "keypoints": [120, 80, 0.9, 131, 78, 0.8], "score": 0.7}]
```

`cvlib eval … --predictions FILE` 會以這些格式寫出 cvlib 模型的預測。

### 什麼會被拒絕

訊息會指出每種問題的前幾個例子。

- 沒有預測的圖片。偵測模型什麼都沒找到時，請用 `allow_empty: true` 說明，或列出它看過的所有圖片：`{"images": [1, 2, 3], "results": […]}`。
- 資料中沒有的圖片、類別或標註；同一張圖片或實例的第二個預測。
- 以 0 到 1 表示的框、以兩個角點表示的框、大小不同的遮罩、不是數字的分數。

### 類別編號

預測檔中的數字是資料的 category id。`labels: index` 表示資料類別順序（依 id 排序）中的位置 0、1、2……。順序不同或類別不同的模型要列出它的類別；`null` 是資料沒有的類別，它的預測會忽略：

```yaml
classes: [person, null, car]
```

## ONNX 檔

`cvlib export` 的檔案帶有前處理、類別與門檻，不需要設定。其他檔案用 `input` 與 `output` 描述：

```yaml
task: detect
name: their-yolo
onnx: yolo.onnx
data: {ann_file: instances_val.json, img_dir: val/}
input: {size: 640, resize: letterbox_center, color: rgb, divide: 255}
output: {format: yolo, nms: 0.7, conf: 0.001}
info: {source: "their repository", training: "COCO, 300 epochs"}
```

### `input`

| 鍵 | 預設 | 意義 |
|---|---|---|
| `size` | 檔案中的大小 | 邊長，或 `[height, width]` |
| `resize` | 依任務 | `letterbox_center`、`letterbox`（在右側與下方補邊）、`stretch`、`center_crop` |
| `color` | `rgb` | 通道的順序 |
| `divide`, `mean`, `std` | 255, 0, 1 | `(pixel / divide - mean) / std` |
| `pad` | 114 | 補邊的像素值，0–255 |
| `layout` | `nchw` | 或 `nhwc` |
| `crop_ratio`, `interpolation` | 0.875, `linear` | 分類 |
| `padding` | 1.25 | 關鍵點：裁切大小相對於框的倍率 |

### `output`

| `format` | 檔案的輸出 |
|---|---|
| `yolo`（預設） | 框與類別分數在同一張表（YOLOv8、v9、v11）；遮罩來自原型 |
| `yolo_obj` | 框、objectness、類別分數（YOLOv5、v7） |
| `boxes_scores` | 框與類別分數分開 |
| `detr` | 類別 logits、0 到 1 的 `cxcywh` 框 |
| `boxes_scores_labels` | 三個輸出的最終偵測（torchvision、RT-DETR、D-FINE） |
| `detections` | 一張表的最終偵測；`columns` 給出欄位順序 |
| `heatmap`（預設）, `simcc`, `points` | 關鍵點 |

- 只看形狀分不出輸出時，用 `boxes`、`scores`、`labels`、`masks` 指定名稱。
- `box`（`xyxy`、`xywh`、`cxcywh`）、`coords`（`input`、`normalized`）、`activation`（`none`、`sigmoid`、`softmax`）、`multi_label`、`nms`、`conf`、`max_det` 改變格式的預設行為。
- 分類與語意分割讀取一個分數輸出（除非另外指定，否則套用 softmax）；分割也接受類別編號圖。
- 關鍵點模型使用已標註的框，或 `data.boxes` 中的偵測。

`check` 會用一張圖片執行模型，並指出哪個設定不合。

## 紀錄

`--save` 寫出種類為 `eval` 的紀錄，含 `external: {from, file, sha256, info, …}`、`recipe: null`、一般的 `metrics`、`images` 與 `data`；ONNX 檔另有 `size` 與 `speed`（ONNX Runtime，包含前處理與後處理）。`info` 照填寫的內容顯示，不會查證。`--limit N` 讓 ONNX 檔只跑 N 張圖片，並把紀錄標示為試跑。偵測、分類、分割與關鍵點的報告會像自己的模型一樣顯示在工作頁。

## Python

```python
from cvlib.external import load_spec
from cvlib.external.run import check, evaluate, make_record

spec = load_spec("model.yaml")
check(spec)
result = evaluate(spec, device="cpu")
print(result.metrics["AP"], make_record(spec, result)["external"]["from"])
```

`ExternalError`（一種 `ValueError`）會說明哪裡不合。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`spec.py`](../../../cvlib/external/spec.py) | 說明檔、範本 |
| [`evalset.py`](../../../cvlib/external/evalset.py) | 評估資料、類別順序、呼叫 cvlib 的評估器 |
| [`results.py`](../../../cvlib/external/results.py) | 預測檔與它們的檢查 |
| [`onnx_model.py`](../../../cvlib/external/onnx_model.py) | 外來的 ONNX 檔：前處理與輸出格式 |
| [`run.py`](../../../cvlib/external/run.py) | `check`, `evaluate`, `make_record` |
| [`jobs.py`](../../../cvlib/external/jobs.py) | 工作種類 `external`、可供選擇的評估資料 |

## 限制

- 其他工具四捨五入過的 COCO 結果，最後幾位可能與它自己的報告不同。
- 還沒有檢查過在真實公開資料上的準確率與 GPU 上的速度（[GPU 驗證清單](../guides/gpu-verification.md)）。

## 測試

`tests/test_external.py`：每個任務一個模型，分別由 `cvlib eval`、它的預測檔與它的 ONNX 檔計分；每種輸出格式各用一個手工製作的檔案；每一種拒絕的情況。

## 相關文件

[評估](evaluation-and-benchmarks.md) · [ONNX 匯出](inference-export-weights.md) · [排程器](scheduler.md) · 決策 [D36](../design/decisions.md)
