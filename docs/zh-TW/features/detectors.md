# 偵測模型與實例分割

cvlib 重現的模型系列，以及把模型圖、loss 與後處理組合起來的 `Detector`。模型圖如何描述與檢查，見[模型圖](model-graph.md)。

## 用途與範圍

- `Detector` 是 `GraphModel` 加上 criterion（訓練 loss 與標籤分配）、postprocess（解碼、NMS 或 top-k）與 `InputSpec`（像素如何送進網路）。
- 系列：YOLOX（nano–x）、RT-DETR（R18/R34/R50/R50-M/R101）、D-FINE（N–X）、FCOS（R50-FPN）、RTMDet（tiny–x）；實例分割有 Mask R-CNN（R50-FPN）與 YOLOX-Seg。
- 狀態：YOLOX、RT-DETR 與 D-FINE 的官方檢查點逐一張量載入，並在測試圖片上給出預期的偵測。**COCO 準確率尚未驗證**：那需要 GPU 機器（[GPU 驗證](../guides/gpu-verification.md)）。FCOS 與 RTMDet 的官方檔案還沒有載入過。
- 尚未實作：RTMDet-X-P6、Objects365 檢查點。

## 原始碼

| 系列 | 元件（`cvlib/modules/`） | Criterion／postprocess（`cvlib/detectors/`） | 模型圖 | 參考實作 |
|---|---|---|---|---|
| YOLOX | `layers.py`, `yolox.py` | `yolox.py`：`YOLOXCriterion`（SimOTA）、`YOLOXPostprocess`（NMS） | `yolox.yaml`, `yolox_nano.yaml` | Megvii YOLOX（Apache-2.0） |
| RT-DETR | `resnet.py`, `rtdetr.py` | `rtdetr.py`：`HungarianMatcher`、`RTDETRCriterion`（VFL + L1 + GIoU，denoising）、`RTDETRPostprocess`（top-k，不用 NMS） | `rtdetr_*.yaml` | `rtdetr_pytorch` v1（Apache-2.0） |
| D-FINE | `dfine.py`（HGNetv2、RepNCSPELAN4、SCDown、FDR 解碼器） | `dfine.py`：`DFINECriterion`（加上 FGL 與 DDF／GO-LSD） | `dfine_*.yaml` | Peterande/D-FINE（Apache-2.0） |
| FCOS | `resnet.py`, `fcos.py` | `fcos.py`：`FCOSCriterion`, `FCOSPostprocess` | `fcos_r50_fpn.yaml` | torchvision（BSD） |
| RTMDet | `rtmdet.py`（CSPNeXt、SepBN head） | `rtmdet.py`：`RTMDetCriterion`（dynamic soft label、QFL、GIoU）、`RTMDetPostprocess` | `rtmdet.yaml` | MMDetection 3.x（Apache-2.0） |
| Mask R-CNN | `mask_rcnn.py`（`MaskRCNNHead`：RPN、框與遮罩 head） | `mask_rcnn.py`：`MaskRCNNCriterion`, `MaskRCNNPostprocess` | `mask_rcnn_r50_fpn.yaml` | GluonCV（Apache-2.0） |
| YOLOX-Seg | `yolox_seg.py`（`MaskProto`, `YOLOXSegHead`） | `yolox_seg.py`：`YOLOXSegCriterion`, `YOLOXSegPostprocess` | `yolox_seg.yaml` | 依 YOLACT 論文撰寫 |

共用：[`cvlib/detectors/base.py`](../../../cvlib/detectors/base.py)（`Detector`、`Detections`、`InputSpec`、`build_detector`）、[`cvlib/ops/boxes.py`](../../../cvlib/ops/boxes.py)（框的轉換、IoU、GIoU）、[`cvlib/ops/masks.py`](../../../cvlib/ops/masks.py)（多邊形、光柵化、RLE、貼上遮罩）。

## Detector

```mermaid
flowchart LR
  I["圖片 [B,3,H,W]<br/>BGR 0-255"] --> N[正規化<br/>InputSpec]
  N --> G[GraphModel]
  G -->|訓練，有標準答案| C[criterion] --> L["loss 字典<br/>loss = 總和"]
  G -->|預測| P[postprocess] --> D["Detections 清單<br/>網路輸入像素"]
```

- 輸入一律是 BGR、0–255，由[資料流程](data-and-training.md)產生。`InputSpec`（recipe 的 `input`）負責轉換：`color`（`bgr`／`rgb`）、`scale`、選填的 `mean`／`std`，以及 `resize`（`letterbox`；DETR 類模型用 `stretch`；FCOS 用 `keep_ratio`）。
- `Detector.forward(images, targets)` 在訓練時回傳 criterion 的 loss 字典（`loss` 是總和）；沒有 targets 時回傳模型圖的原始輸出。
- `Detector.predict(images)` 為每張圖片回傳一個 `Detections`：`boxes`（xyxy，網路像素）、`scores`、`labels`（連續的類別索引），分割另有 `masks`（`mask_stride` 解析度的機率，網路座標）。`unresize(ratio)` 把框對回原圖；`image_masks(ratio, orig_size)` 把遮罩貼到原圖上。
- postprocess 提供匯出用的 `deploy(...)`：放進 ONNX 圖的那部分解碼（見[推論、匯出與權重](inference-export-weights.md)）。

## 實例分割（YOLOX-Seg）

- YOLOX 偵測加上 YOLACT 風格的遮罩：`MaskProto` 在 stride 4 預測 K 個原型遮罩，`YOLOXSegHead` 為每個 anchor 預測每個原型的係數；偵測的遮罩是係數加權總和的 sigmoid，再裁切到框內。
- 遮罩 loss 是在原型格點上的 BCE，對象是以 pycocotools 光柵化的遮罩（與 COCO 評估相同）。只標了框的實例沒有遮罩 loss，並在遮罩評估中成為忽略區域。
- YOLOX 偵測檢查點可以作為 YOLOX-Seg 的起點：除了原型與係數層之外全部載入。
- 任務規則（criterion、postprocess、`seg` 增強流程、head）在 [`cvlib/tasks.py`](../../../cvlib/tasks.py)，見[模型圖](model-graph.md#任務)。
- 限制：遮罩不能搭配 mosaic／mixup／multi-scale；遮罩轉回多邊形時，有洞或分成幾塊的只保留最大的一塊。

## 實例分割（Mask R-CNN）

`mask_rcnn_r50_fpn_coco` 是 Mask R-CNN（He et al., 2017），結構依照 GluonCV 的 `mask_rcnn_fpn_resnet50_v1b_coco`，其權重（Apache-2.0）能完整載入：在 COCO val2017 公布的框 AP 為 39.2，遮罩 AP 為 35.4。

- `MaskRCNNHead` 接收 P2–P6。同一個 region proposal network 在每一層執行；RoIAlign 依候選框的大小從合適的層（P2–P5）取出 14×14 的特徵，供框 head 與遮罩 head 使用。
- 訓練時 head 從候選框與標準答案中為每張圖片取樣 512 個 RoI（最多四分之一為正樣本）；`MaskRCNNCriterion` 加總 RPN、框與遮罩的 loss。`seg` 增強流程為它產生完整解析度的遮罩。
- 推論時 `MaskRCNNPostprocess` 先選出框，只為它們計算遮罩。遮罩是每個框內的 28×28（`Detections.roi_masks`），由 `image_masks` 放到原圖上。
- `mask_rcnn_synthetic_smoke` 在 CPU 上以合成資料訓練較窄的版本。它的 ONNX 檔只有一種輸入大小，且固定輸出 `max_det` 列。

```bash
cvlib predict configs/recipes/mask_rcnn_r50_fpn_coco.yaml photo.jpg --weights mask_rcnn_r50_fpn_coco --output out
```

## 範例

```python
import cv2
import torch

from cvlib.api import detector_from_recipe, load_pretrained
from cvlib.core.config import load_recipe
from cvlib.data.transforms import resize_image

recipe = load_recipe("configs/recipes/yolox_s_coco.yaml")
det = detector_from_recipe(recipe, with_criterion=False).eval()
print(load_pretrained(det, "yolox_s").summary())   # 下載並轉換官方檢查點

img = cv2.imread("image.jpg")                       # BGR
x, ratio = resize_image(img, (640, 640), "letterbox")
out = det.predict(torch.from_numpy(x).permute(2, 0, 1).float()[None])[0].unresize(ratio)
print(out.boxes, out.scores, out.labels)
```

平常使用時，[`Predictor`](inference-export-weights.md) 會替你處理縮放與類別名稱。

## 測試

[`tests/test_yolox.py`](../../../tests/test_yolox.py)、[`tests/test_rtdetr.py`](../../../tests/test_rtdetr.py)、[`tests/test_dfine.py`](../../../tests/test_dfine.py)、[`tests/test_fcos.py`](../../../tests/test_fcos.py)（以隨機權重與 torchvision 的數值一致）、[`tests/test_rtmdet.py`](../../../tests/test_rtmdet.py)、[`tests/test_instance_seg.py`](../../../tests/test_instance_seg.py)，以及 [`tests/test_train_smoke.py`](../../../tests/test_train_smoke.py) 的 CPU 試跑訓練。

Mask R-CNN：[`tests/test_mask_rcnn.py`](../../../tests/test_mask_rcnn.py)。

## 擴充：新的偵測模型系列

1. 元件寫在 `cvlib/modules/<family>.py`，登記在 `MODULES`（見[模型圖](model-graph.md#擴充)）。
2. criterion 與 postprocess 寫在 `cvlib/detectors/<family>.py`，登記在 `CRITERIA` 與 `POSTPROCESS`；從 `cvlib/detectors/__init__.py` 匯入該檔案。postprocess 回傳 `list[Detections]`；模型要匯出時應提供 `deploy`。
3. `configs/models/` 的模型圖與 `configs/recipes/` 的 recipe（其中一份 `*_synthetic_smoke.yaml` 能在 CPU 上訓練）。
4. 官方權重：在 `cvlib/weights/download.py` 加一個 `WeightSource`，在 `cvlib/weights/convert.py` 加一個轉換器。
5. 測試：forward 的形狀、小批次上 loss 會下降、轉換器來回一次；論文目標寫在 [`benchmarks/paper.yaml`](../../../benchmarks/paper.yaml)。
6. 只移植 Apache-2.0、MIT 或 BSD 授權的程式碼（見 [PLAN.md](../PLAN.md) 的授權規則）。

## 相關文件

[模型圖](model-graph.md) · [訓練](data-and-training.md) · [評估與基準](evaluation-and-benchmarks.md) · [推論、匯出與權重](inference-export-weights.md)
