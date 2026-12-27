# 模型圖、元件與 recipe

cvlib 如何描述模型：登記過的**元件**接成一張**圖**（YAML），再加上一份 **recipe**（YAML）補足結構以外的一切。其他功能（訓練、元件編輯器、推論、pipeline）都透過這一層建立模型。

## 用途與範圍

- 模型結構是資料，不是程式碼：一份具名節點的清單，每個節點是一個登記過的元件，引數經過檢查。介面的元件編輯器修改的是同一份 YAML。
- 檢查是靜態的。每個元件宣告輸出形狀如何由輸入形狀得出，所以在配置任何張量之前就能檢查整張圖（接線、引數型別、通道與 stride 是否相容、是否適合任務），每個錯誤都會指出節點。
- 參數放在 `nodes.<node_id>.*` 之下，所以官方檢查點只要更改前綴就能對應（見[推論、匯出與權重](inference-export-weights.md)）。
- 不包含：loss、標籤分配與後處理不是圖的節點。它們由 recipe 指定（見[偵測模型](detectors.md)）。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/core/registry.py`](../../../cvlib/core/registry.py) | `Registry` 與全域註冊表：`MODULES`, `CRITERIA`, `POSTPROCESS`, `TRANSFORMS`, `DATASETS`, `TRACKERS`, `PIPELINE_NODES` |
| [`cvlib/core/schema.py`](../../../cvlib/core/schema.py) | `Args`（元件引數的 pydantic 基底）與供縮放使用的 `width_field`／`depth_field` |
| [`cvlib/core/config.py`](../../../cvlib/core/config.py) | `load_recipe`, `parse_overrides`, `set_by_path` |
| [`cvlib/graph/spec.py`](../../../cvlib/graph/spec.py) | `GraphSpec`, `NodeSpec`, `Scale`, `load_graph_spec` |
| [`cvlib/graph/shapes.py`](../../../cvlib/graph/shapes.py) | `Shape`：通道數 + stride（`Fraction`） + 種類 |
| [`cvlib/graph/validate.py`](../../../cvlib/graph/validate.py) | `resolve` → `ResolvedGraph`；附 `Issue(node, message)` 的 `GraphError` |
| [`cvlib/graph/model.py`](../../../cvlib/graph/model.py) | `GraphModel`, `build_graph_model` |
| [`cvlib/tasks.py`](../../../cvlib/tasks.py) | `TASKS`, `check_graph`, `check_compatibility`, `check_recipe` |
| [`cvlib/modules/`](../../../cvlib/modules/) | 元件；匯入 `cvlib.modules` 會全部登記 |
| [`cvlib/api.py`](../../../cvlib/api.py) | `graph_spec_from_recipe`, `detector_from_recipe`, `load_pretrained` |
| [`configs/models/`](../../../configs/models/)、[`configs/recipes/`](../../../configs/recipes/) | 內建模型圖與 recipe |

## 從檔案到模型

```mermaid
flowchart LR
  R[recipe YAML] -->|load_recipe| RC[recipe 字典]
  RC -->|model, scale, num_classes, graph_overrides| GS[GraphSpec]
  G[模型圖 YAML] -->|load_graph_spec| GS
  GS -->|resolve| RG[ResolvedGraph<br/>檢查過的引數、形狀、順序]
  RG -->|GraphModel| M[nn.Module]
  RC -->|criterion, postprocess, input| D[Detector]
  M --> D
```

`graph_spec_from_recipe` 載入 `recipe["model"]`，套用 `scale` 預設，在 head（`head_node`，否則為圖的第一個輸出）設定 `num_classes`，並合併 `graph_overrides`（`{node_id: {arg: value}}`）。

## 模型圖檔案

```yaml
name: yolox
task: detect                      # cvlib.tasks.TASKS 的鍵
scale: {depth: 0.33, width: 0.50} # 預設倍率
scales: {tiny: {depth: 0.33, width: 0.375}, s: {depth: 0.33, width: 0.50}}
inputs: [{id: image, channels: 3}]
nodes:
  - {id: stem, type: Focus, in: [image], args: {out_ch: 64, k: 3}, group: backbone}
  - {id: head, type: YOLOXHead, in: [C3_p3, C3_n3, C3_n4], args: {num_classes: 80}, group: head}
outputs: [head]
layout: {}                        # 只有編輯器的位置；不影響模型
```

- 節點以編號指向輸入，從不依位置，所以插入一個節點不會改變其他節點的接線。
- 以 `width_field`／`depth_field` 宣告的引數，寫的是寬度 = 深度 = 1.0 時的值，解析時乘上目前的倍率。
- `group` 供編輯器與訓練器使用（`optim.group_lr_mult`、`train.freeze_nodes` 接受節點編號；群組的倍率套用到整組）。

## 元件

元件是登記在 `MODULES` 的 `nn.Module`：

```python
@MODULES.register("Conv", category="layer")
class Conv(nn.Module):
    Args = ConvArgs        # Args 的子類別；不認得的鍵會被拒絕
    ports_in = 1           # 或 "*"，表示一個以上的輸入
    ports_out = 1

    @staticmethod
    def infer_shape(in_shapes: list[Shape], args: ConvArgs) -> list[Shape]:
        check_kernel(args.k, args.s)  # stride 1 的偶數 kernel 會讓特徵圖縮小
        return [Shape(args.out_ch, in_shapes[0].stride * args.s)]

    def __init__(self, in_shapes: list[Shape], args: ConvArgs): ...
```

- `Shape` 保存通道數與相對於輸入圖片的 stride，所以檢查不受輸入解析度影響。head 回傳另一種 `kind` 的形狀（例如 `head_output`、`proto`）；`GlobalPool` 回傳 `vector`。
- 設定 `uses_targets = True` 的類別（DETR 解碼器，用於 denoising query）在 `forward` 另外收到 `targets` 與 `image_size`。
- 元件來自 [`cvlib/modules/`](../../../cvlib/modules/)：`layers.py`（Conv、Focus、CSPLayer、SPP、Upsample、Concat，以及從有多個輸出的元件取一個的 Pick）、`resnet.py`、`yolox.py`、`yolox_seg.py`、`rtdetr.py`、`dfine.py`、`fcos.py`、`rtmdet.py`、`temporal.py`（關鍵點序列用的 `SkeletonEmbed`、`TemporalConv`）。

- 使用者自己檔案中的類別也是元件：[自己的模組](own-modules.md)。

## 任務

[`cvlib/tasks.py`](../../../cvlib/tasks.py) 的 `TASKS` 是唯一說明各任務需要什麼的地方：

| 任務 | IoU 類型 | 主要指標（`best.pt`） | 專屬元件 |
|---|---|---|---|
| `detect` | `bbox` | `AP` | 沒有被其他任務登記的任何 criterion／postprocess／head |
| `instance_seg` | `bbox`, `segm` | `mask_AP` | `YOLOXSegCriterion` 或 `MaskRCNNCriterion`、`YOLOXSegPostprocess` 或 `MaskRCNNPostprocess`、增強流程 `seg`、head `YOLOXSegHead` 或 `MaskRCNNHead` |
| `classify` | 無（整張圖片） | `top1` | `ClassificationCriterion`、`ClassificationPostprocess`、增強流程 `classify`、head `ClassifierHead`（[詳細說明](classification.md)） |
| `semantic_seg` | 無（逐像素） | `mIoU` | `SegmentationCriterion`、`SegmentationPostprocess`、增強流程 `semseg`、head `SegHead`（[詳細說明](semantic-segmentation.md)） |
| `keypoint` | 無（top-down，逐實例） | `PCK` | `KeypointCriterion`、`KeypointPostprocess`、增強流程 `keypoint`、head `KeypointHead` 或 `DeconvKeypointHead`（`num_keypoints` 來自骨架）；不能多尺度訓練（[詳細說明](keypoint-estimation.md)） |
| `action` | 無（軌跡的視窗） | `macro_f1` | 增強流程 `action`、輸入層 `SkeletonEmbed`；與 `classify` 共用 `ClassificationCriterion`、`ClassificationPostprocess` 與 `ClassifierHead`；需要 `sequence` 區段（[詳細說明](action-recognition.md)） |

較新的任務也在 `TASKS` 中，各自帶有套件（[任務套件](task-kits.md#任務)）。

- `check_graph(spec)` 檢查圖的輸出節點是否符合任務。
- `check_compatibility(task, recipe)` 檢查 criterion、postprocess 與增強。
- `check_head(spec, recipe)` 拒絕為同任務的另一種 head 而寫的 criterion 或 postprocess（例如 `MaskRCNNCriterion` 搭配 `YOLOXSegHead`）；在介面衍生 recipe 與排入工作時都會執行。
- `check_recipe(recipe, kind)` 再加上資料檢查（例如實例分割的多邊形涵蓋程度，或把偵測資料集給了分類器，反之亦然），排程器在排入工作前執行它。

## Recipe

recipe 保存資料、增強、criterion、postprocess、優化器、學習率排程與訓練設定（範例：[`configs/recipes/yolox_synthetic_smoke.yaml`](../../../configs/recipes/yolox_synthetic_smoke.yaml)）。

- `load_recipe(path, overrides)` 套用 `key.path=value` 覆寫（值以 YAML 解析），把路徑鍵 `model`、`ann_file`、`img_dir`、`path` 相對於 recipe 的資料夾解析，展開 `${VAR}`（`${CVLIB_HOME}` 預設為 `~/.cvlib`），並存入 `_recipe_path`。
- 指令（`--set`）、排程器、參數掃描與介面都使用相同的覆寫語法。
- 清單中的項目以位置或名稱指定：`losses.focal.weight=0`（[自己的 loss](own-training.md)）。`args` 之下的值絕不當作路徑。

## 範例

```python
import torch

import cvlib.modules  # noqa: F401  (registers the components)
from cvlib.api import detector_from_recipe
from cvlib.core.config import load_recipe
from cvlib.graph import GraphError, build_graph_model, load_graph_spec, resolve

spec = load_graph_spec("configs/models/yolox.yaml").with_scale("tiny")
print(resolve(spec).node("head").in_shapes)        # head 三個輸入的通道數與 stride
model = build_graph_model(spec)                     # GraphModel；參數在 nodes.<id>.* 之下

try:
    resolve(spec.override_args({"head": {"hidden": "x"}}))
except GraphError as e:
    print(e.issues[0])                              # [head] argument 'hidden': Input should be a valid integer ...

recipe = load_recipe("configs/recipes/yolox_synthetic_smoke.yaml", ["train.batch=4"])
detector = detector_from_recipe(recipe).eval()
print(detector.predict(torch.zeros(1, 3, 256, 256))[0].boxes.shape)
```

從指令列：`cvlib graph configs/models/yolox.yaml --scale s --summary`。

## 錯誤

- `resolve` 產生的 `GraphError(issues)`：找到的每個問題，能指出節點時附上節點編號（重複的編號、不認得的元件類型、不存在的輸入或輸出編號、循環、輸入數量不對、引數錯誤、元件的 `infer_shape` 拒絕的形狀）。
- 任務不符不是 `GraphError`：`check_graph` 以 `(node id, message)` 回傳，由編輯器（`POST /api/graph/validate`）與 `check_recipe` 回報。
- `GraphSpec.with_scale`（不認得的預設）與 `override_args`（不認得的節點編號）產生 `KeyError`。
- 檔案不是模型圖時（不是 YAML、沒有 `nodes`、鍵寫錯），`load_graph_spec` 產生 `ValueError`。
- 檔案不是 recipe，或覆寫沒有 `=` 時，`load_recipe` 產生 `ValueError`；路徑穿過不是 mapping 的值時產生 `KeyError`。沒有 `model` 區段的 recipe 在需要模型時產生 `ValueError`。

## 測試

[`tests/test_graph.py`](../../../tests/test_graph.py)、[`tests/test_recipes.py`](../../../tests/test_recipes.py)（所有內建 recipe 都能解析）、[`tests/test_editor_api.py`](../../../tests/test_editor_api.py)（編輯器的端點），以及[偵測模型](detectors.md)列出的各模型測試。

## 擴充

- **新元件：** 在 `cvlib/modules/` 的檔案中加入 `Args` 子類別與具有 `ports_in`、`ports_out`、`infer_shape` 的模組類別，登記在 `MODULES`，並從 `cvlib/modules/__init__.py` 匯入該檔案。它就會出現在編輯器的元件清單（`GET /api/components`）。
- **新任務：** 在 `TASKS` 加入 `Task`，並登記它專屬的 criterion、postprocess、增強流程與 head。

## 相關文件

[偵測模型](detectors.md) · [訓練](data-and-training.md) · [伺服器與介面](server-and-gui.md)（元件編輯器） · [架構](../architecture.md)
