# 全景分割

每個像素都有類別，可數物件（人、車）的像素還屬於某一個物件；不可數的背景（天空、道路）每個類別是一個區域。模型是 Panoptic-DeepLab（Cheng et al., *Panoptic-DeepLab: A Simple, Strong, and Fast Baseline for Bottom-Up Panoptic Segmentation*, CVPR 2020）。這是名為 `panoptic` 的[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/panoptic.py`](../../../cvlib/modules/panoptic.py) | `ASPP`，以及有兩個解碼器的 `PanopticDeepLabHead` |
| [`cvlib/kits/panoptic.py`](../../../cvlib/kits/panoptic.py) | 資料、訓練目標、`PanopticDeepLabCriterion`、合併、PQ |
| [`panoptic_deeplab_r50_coco.yaml`](../../../configs/recipes/panoptic_deeplab_r50_coco.yaml) | COCO panoptic，133 類 |
| [`panoptic_deeplab_synthetic_smoke.yaml`](../../../configs/recipes/panoptic_deeplab_synthetic_smoke.yaml) | CPU 試跑 |

## 資料

使用 COCO panoptic 格式：`ann_file`（JSON）、`img_dir`，以及每張圖片一個 PNG 的 `ann_dir`，顏色就是區段編號（R + 256 G + 65536 B）。類別的 `isthing` 區分可數物件與背景。編號 0 的像素與 crowd 區域會忽略。想標註自己的圖片，請用任務為「全景分割」的專案（[標註](annotation.md)）；快照會寫出這個格式。

## 輸出

head 輸出類別 logits、物件中心的熱圖，以及每個像素到所屬中心的位移。recipe 的 `panoptic` 決定如何合併：`center_thr`、`kernel` 與 `topk` 選出中心，每個可數物件像素歸給最近的中心，物件取多數像素的類別，面積小於 `stuff_area` 像素（以模型輸入大小計）的背景留作未知。

`PQ` 用來挑檢查點；報告另有可數物件與背景各自的 PQ、SQ、RQ，以及各類別的數字。預測會列出各區段與它們占圖片的比例，並把 `segment_ids` 存成 `.npz`。
