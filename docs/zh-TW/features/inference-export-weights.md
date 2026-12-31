# 推論、匯出與權重

在圖片與影片上執行訓練好的或官方的模型、匯出成 ONNX，以及取得並轉換官方檢查點。

## 用途與範圍

- 指令、介面、預標註與 pipeline 共用同一條推論路徑：依偵測模型的 `InputSpec` 縮放、`Detector.predict`，再以 `Detections.unresize` 對回原圖像素。
- 官方檢查點從發布者下載、以 SHA-256 核對，並轉換成 cvlib 的參數名稱。權重絕不提交進專案。
- ONNX 匯出涵蓋所有任務，只有影片物件分割（它的記憶會隨影片變長）與自己的實驗除外。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/api.py`](../../../cvlib/api.py) | `detector_from_recipe`, `load_pretrained` |
| [`cvlib/engine/predictor.py`](../../../cvlib/engine/predictor.py) | `Predictor`, `weights_spec`, `weights_identity`, `model_signature`, `file_sha256` |
| [`cvlib/engine/inference.py`](../../../cvlib/engine/inference.py) | `LoadedModel`：能讀一張圖片的模型，不限任務；`InferenceService`（介面、即時畫面與預標註使用，以 LRU 快取已載入的模型）、`detection_polygons` |
| [`cvlib/export/onnx.py`](../../../cvlib/export/onnx.py) | `export_onnx`, `check_onnx`, `describe`, `load_for_export` |
| [`cvlib/export/runtime.py`](../../../cvlib/export/runtime.py) | `OnnxModel`：不需要 PyTorch 就能執行匯出的檔案 |
| [`cvlib/weights/download.py`](../../../cvlib/weights/download.py) | `SOURCES`, `WeightSource`, `fetch`, `cvlib_home` |
| [`cvlib/weights/convert.py`](../../../cvlib/weights/convert.py) | `CONVERTERS`, `read_state_dict`, `convert_state_dict`, `load_into`, `LoadReport` |
| [`cvlib/weights/mxnet.py`](../../../cvlib/weights/mxnet.py) | `read_params`, `parse_params`, `is_params` |

## 權重

```mermaid
flowchart LR
  A["--weights 的值"] --> B[weights_spec]
  B -->|"來源名稱"| C["fetch：下載 + SHA-256"] --> D["轉換器（CONVERTERS）"]
  B -->|"path:converter"| D
  B -->|"cvlib 檢查點"| E[read_state_dict]
  D --> F["load_into(detector.model)"]
  E --> F --> G[LoadReport]
```

- `weights_spec(value)` 接受三種形式：`SOURCES` 中的名稱（例如 `yolox_s`）、本機官方檢查點的 `path:converter`，或 cvlib 檢查點（`best.pt`）的路徑。只有認得轉換器名稱時才採用 `path:converter` 形式，所以帶磁碟代號冒號的 Windows 路徑仍可使用。
- `SOURCES`（清單：`cvlib weights list`）包含 COCO 偵測模型（YOLOX、RT-DETR、D-FINE、RTMDet、torchvision FCOS）、COCO 人體關鍵點模型（[SimpleBaseline](keypoint-estimation.md#使用官方權重的人體關鍵點)）、ImageNet 分類器與骨幹、[DINO 與 DINOv2](fine-tuning.md#vit-骨幹)，以及語意分割模型。每一項都記錄網址、SHA-256（或 torchvision 檔名前綴，至少 8 個十六進位數字）、轉換器與授權。確認授權之後才可以新增項目。
- 以 [LoRA](fine-tuning.md#lora) 訓練的檢查點在讀取時會合併它新增的部分；`cvlib weights merge` 會寫出合併後的檔案。
- `GET /api/recipes` 的 `weights` 是內建 recipe 的公開權重（[`cvlib/catalog.py`](../../../cvlib/catalog.py) 的 `published_weights`）；選擇 recipe 時介面會自動填入。
- `fetch(name)` 透過 `.part` 檔下載到 `$CVLIB_HOME/weights`（預設 `~/.cvlib/weights`），雜湊相符才保留。沒有網路時，錯誤訊息會寫明檔案、網址與這個資料夾：請自己把檔案放進去。
- `read_state_dict` 以 `weights_only=True` 載入；檢查點有 EMA 權重時優先使用。MXNet 的 `.params` 檔（也可以在 zip 裡）由 `cvlib/weights/mxnet.py` 讀取：它只讀純稠密陣列、檢查每個長度，不需要 MXNet。早於 PyTorch 1.6 的檢查點會被 `weights_only=True` 拒絕，改由 `cvlib/weights/legacy.py` 處理，它的 unpickler 只認得容器與張量。其中的 `read_checkpoint` 能讀兩種格式；檔案損壞或含有其他物件時，會產生指出該檔案的 `ValueError`。
- `load_into` 載入名稱與形狀相符的參數並回報其餘的（`loaded`、`missing`、`unexpected`、`shape_mismatch`），所以修改過的模型圖或類別數仍能載入相符的部分。只有完全沒有剩餘時 `LoadReport.complete` 才是真。
- `weights_identity` 與 `model_signature` 對權重與 recipe 中影響預測的部分計算雜湊；pipeline 以它們作為偵測快取的鍵（[Pipeline](pipelines.md)）。

## 推論

- `Predictor(recipe_path, weights, overrides=None, device=None, conf=0.05, num_classes=None)`：以 BGR `uint8` 圖片呼叫會回傳 `(Detections, polygons)`；只有實例分割才有多邊形。
- 沒有 `num_classes` 的偵測 recipe 會從 `class_names` 或資料的標註檔取得類別數，都沒有時為 80。`cvlib export` 會拒絕不能完整對應模型的權重。
- `cvlib predict <recipe> <image|folder|video> --weights … [--output annotated] [--save all.json] [--conf 0.3]` 每張圖片或每格印出一行 JSON，或用 `--save` 全部寫入檔案。`--conf` 取代 recipe 的門檻。沒有 `--weights` 時模型是隨機的，並會印出警告。
- 介面：`POST /api/predict`（multipart：`file`、`recipe`、`weights`、`conf`）透過 `InferenceService`，它保留最近載入的兩個模型（`cache_size=2`）。影片在[排程器](scheduler.md)中以 `predict` 工作執行。用 `cvlib queue add <recipe> --kind predict -- <資料夾>` 排入的資料夾也是；工作的頁面會顯示其中的圖片。

## ONNX 匯出

- 指令：`cvlib export <recipe> --weights <checkpoint> [--size 640] [--dynamic none|batch|size] [--check] [--save r.json]`（需要 `export` 套件組）。介面：種類為「匯出」的工作；它的頁面會顯示與 ONNX Runtime 的比對，以及 `model.onnx` 的連結。
- `load_for_export(recipe, weights)` 與預測相同，從檢查點取得類別、骨架與前處理。`export_onnx(detector, path, size, batch=1, opset=18, dynamic="none", meta=None)` 以 dynamo 匯出器寫出檔案；`describe(detector, recipe, size)` 產生中繼資料。
- **輸入。** `images`：float32 `[B, 3, H, W]`，BGR，0–255；正規化在圖內。動作模型接收 `skeletons`：float32 `[B, 3, T, K]`（x、y、是否已知），每列一個視窗，由 `cvlib.data.action.window_input` 產生（[做法](action-recognition.md)）。輸入不同的[套件](task-kits.md)：`pairs` `[B, 3, 2, H, W]`（光流）、`clips` `[B, 3, T, H, W]`（影片）、`words` `[B, 1, H, W]`（灰階，0–255）、`skeletons` `[B, 3, T, 2K]`（兩個人）、`keypoints` `[B, 2, K, 1]`（以中繼資料的 `mean` 與 `std` 正規化）。
- **輸出與剩下要做的事：**

  | 任務 | 輸出 | 圖之後 |
  |---|---|---|
  | YOLOX | `predictions` `[B, A, 4 + 1 + C]`：cxcywh、objectness、類別機率 | 分數 = objectness × 最佳類別；門檻；各類別 NMS |
  | FCOS, RTMDet | `boxes` `[B, N, 4]` xyxy, `scores` `[B, N, C]` | 對每個（點，類別）套用門檻；裁到圖內；各類別 NMS |
  | RT-DETR, D-FINE | `labels`, `boxes`（xyxy）, `scores` | 只套用門檻 |
  | 實例分割（YOLOX-Seg） | `predictions` 同 YOLOX, `coefficients` `[B, A, K]`, `prototypes` `[B, K, H/4, W/4]` | 同 YOLOX；遮罩 = 框內 sigmoid(coefficients · prototypes) > 0.5 |
  | 分類 | `probs` `[B, C]` | 無 |
  | 語意分割 | `probs` `[B, C, H, W]` | 去掉補邊、縮放到圖片大小、argmax |
  | 關鍵點 | 每個實例裁切的 `heatmaps` `[B, K, H/4, W/4]` | 峰值 + 四分之一格、× stride、+ `shift`、對回裁切前 |
  | 動作 | 每個視窗的 `probs` `[B, C]` | 把視窗接成區段 |
  | Mask R-CNN | `boxes` `[B, D, 4]` xyxy, `scores`, `labels`, `masks` `[B, D, 28, 28]`；D = `max_det` | 分數為 0 的列是補滿用的；每個遮罩縮放到它的框，> 0.5 |
  | 多標籤分類 | `probs` `[B, C]` | 各類別套用門檻 |
  | 檢索 | 長度為 1 的 `embedding` `[B, E]` | 與其他向量做內積 |
  | 異常檢測 | `distances` `[B, 1, h, w]` | 最大值和 `threshold` 比較；熱圖縮放後以 `sigma` 模糊 |
  | 深度 | `inverse_depth` `[B, 1, H, W]` | 縮放；沒有單位 |
  | 分割與深度 | `logits` `[B, C, H, W]`, `inverse_depth` | argmax；深度 = 1 / 逆深度，單位為公尺 |
  | 全景分割 | `probs`, `centers`, `offsets` `[B, 2, H, W]` | 把物件的像素歸到 `centers` 的各個峰值 |
  | 旋轉框 | `predictions` `[B, A, 5 + C]`：中心、邊長、角度、類別分數 | 門檻；各類別的旋轉框 NMS |
  | 文字辨識 | `probs` `[B, T, 1 + 字元數]` | 每步取最佳字元、合併重複、去掉空白（0） |
  | 光流 | `flow` `[B, 2, H, W]` | 無 |
  | 影片分類、互動 | 每個片段或視窗的 `probs` `[B, C]` | 無 |
  | 3D 姿態 | `poses` `[B, K, 3]`，相對第一個關鍵點的毫米數 | 無 |

  Mask R-CNN 最後的 NMS 只處理分數最高的 4000 個（框，類別）；PyTorch 則處理所有超過門檻的。它的檔案採用 recipe 的橫式大小（800×1333）。直式照片會縮小到放得下，小物件可能因此漏掉；這類照片請用 `--set "data.img_size=[1216,800]"` 另外匯出一個檔案。
- **動態維度。** `--dynamic batch` 讓批次大小可變，`size` 另外讓高與寬可變（必須是模型最大 stride 的倍數）。FCOS、RT-DETR 與 D-FINE 的 anchor 只對應一種輸入大小，動作模型的視窗長度固定，所以它們只能用 `batch`；大多數套件也一樣，例外是深度、分割與深度、全景、光流，以及文字辨識（寬度可變）。Mask R-CNN 兩者都不能用：請以 `--batch` 指定圖片數。固定大小的檔案會收到整張圖片：縮小並重複邊緣（深度、全景、單字）或拉伸（光流），所以結果和 cvlib 不同，cvlib 會保留圖片自己的形狀：六張照片的深度相關係數為 0.96 到 1.00。要得到相同結果請用 `--dynamic size`。文字辨識 recipe 的文字偵測器不在檔案裡，檔案一次只讀一個單字。
- **中繼資料。** 檔案的 `cvlib` 鍵保存 JSON：任務、輸入大小、縮放規則、補邊、類別、NMS 設定、骨架、裁切邊界、`shift`、序列設定。
- **參考執行程式。** [`cvlib/export/runtime.py`](../../../cvlib/export/runtime.py) 以 NumPy 與 OpenCV 完成全部前處理與後處理，不匯入 cvlib 或 PyTorch，所以可以複製到別的程式使用。`predict` 接收一張圖片，光流是兩張，影片分類是一串影格；`lift(points, size)` 給出 3D 姿態。
- `check_onnx(detector, path, size, image=None, batch=1)` 回傳每個輸出在 ONNX Runtime（CPU）與 PyTorch 之間的最大絕對差異。對動態檔案，`--check` 還會試另一種批次（與大小）。top-k 類偵測模型請用真實圖片：用雜訊時分數會相同，位置可能互換。

## 範例

已在 CPU 上以快取的 `yolox_s` 檢查點驗證：

```python
import numpy as np
from cvlib.engine.predictor import Predictor
from cvlib.export.onnx import check_onnx, export_onnx

p = Predictor("configs/recipes/yolox_s_coco.yaml", "yolox_s", device="cpu", conf=0.3)
print(p.report.summary())          # loaded 462, missing 0, unexpected 0, shape mismatch 0
dets, polygons = p(np.full((480, 640, 3), 114, np.uint8))
path = export_onnx(p.det, "yolox_s.onnx", size=640)
print(check_onnx(p.det, path, size=640))   # {'predictions': ~0.005}
```

不用 PyTorch 執行 `cvlib export` 產生的檔案：

```python
import cv2
from cvlib.export.runtime import OnnxModel

model = OnnxModel("model.onnx")
result = model.predict(cv2.imread("street.jpg"), conf=0.3)   # 框、分數、標籤（與遮罩）
print([model.names[i] for i in result["labels"]])
```

## 錯誤

- 不認得的來源名稱：`SOURCES[name]` 產生 `KeyError`；`cvlib weights fetch` 印出錯誤並以 2 結束。
- 下載後雜湊不符：`RuntimeError("checksum mismatch …")`；未完成的檔案會移除。
- 匯出沒有 `onnx_outputs` 的任務：指令與工作檢查都會拒絕，並以該套件的 `no_export` 說明原因。異常檢測與 3D 姿態模型需要訓練過的檢查點，裡面有它們的記憶或統計值。
- `POST /api/predict` 把 `KeyError`、`FileNotFoundError`、`RuntimeError` 與 `ValueError` 轉成 HTTP 422。

## 測試

[`tests/test_export.py`](../../../tests/test_export.py)（ONNX 與 PyTorch 比對，以及參考執行程式與各任務預測器比對）與 [`tests/test_kit_tasks.py`](../../../tests/test_kit_tasks.py)（對每個套件做同樣的比對）。轉換器與部分載入由各偵測模型系列的測試檢查；見[偵測模型](detectors.md#測試)。

## 擴充

- 新的官方權重：在 `convert.py` 以 `@register("name")` 寫轉換器，加入附有網址、雜湊與授權的 `WeightSource`，再確認 `load_into` 沒有回報任何缺少的參數。
- 為新的 postprocess 支援匯出：加上靜態或繫結的 `deploy(out)` 與 `deploy_outputs` 清單。套件則是 `onnx_outputs`、`deploy` 與 `onnx_meta`（[`cvlib/kits/base.py`](../../../cvlib/kits/base.py)），以及 `OnnxModel` 裡的方法。

## 相關文件

[偵測模型](detectors.md) · [Pipeline](pipelines.md) · [伺服器與介面](server-and-gui.md) · [PLAN.md 的授權規則](../PLAN.md)
