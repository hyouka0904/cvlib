# 旋轉框物件偵測

帶有角度的框，適合朝向任意方向的物件：空拍的船與車、包裹、輸送帶上的零件。模型是 Rotated FCOS：FCOS（Tian et al., ICCV 2019）加上角度輸出與 KLD loss（Yang et al., *Learning High-Precision Bounding Box for Rotated Object Detection via Kullback-Leibler Divergence*, NeurIPS 2021）。這是名為 `rotated` 的[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/ops/rotated.py`](../../../cvlib/ops/rotated.py) | 框的格式、角點、旋轉 IoU 與 NMS |
| [`cvlib/modules/rotated.py`](../../../cvlib/modules/rotated.py) | `RotatedFCOSHead` |
| [`cvlib/kits/rotated.py`](../../../cvlib/kits/rotated.py) | 資料、切塊、`RotatedFCOSCriterion`、AP |
| [`rotated_fcos_r50_dota.yaml`](../../../configs/recipes/rotated_fcos_r50_dota.yaml) | DOTA v1.0，1x 設定 |
| [`rotated_fcos_synthetic_smoke.yaml`](../../../configs/recipes/rotated_fcos_synthetic_smoke.yaml) | CPU 試跑 |

## 資料

- **COCO JSON**（`ann_file`、`img_dir`）。框取自 `obb: [cx, cy, w, h, 以度為單位的角度]`；沒有時取包住 `segmentation` 多邊形的最小矩形；再沒有就是直立的 `bbox`。所以介面的偵測專案也能訓練這個模型：把物件畫成多邊形，再到專案頁選擇旋轉框 recipe。
- **DOTA 文字檔**（`ann_dir`、`img_dir`）：`x1 y1 x2 y2 x3 y3 x4 y4 class difficult`。`classes` 固定類別名稱的順序；沒有設定時依名稱排序。標為 difficult 的框會用於訓練，但不計入評估。

角度讓寬邊在畫面上順時針旋轉；框以較長的邊為寬、角度在 [-90, 90) 度之間儲存。

`data.tile: {size, overlap}` 把大圖切成視窗。視窗保留至少 70 % 可見的框。評估與預測會跑過每個視窗，再對整張圖片去除重複。

## 設定與指標

`nms`：`score_thr`（0.05，只用於評估；預測使用你選的信心門檻）、`iou`（0.1）、每個視窗的 `topk`、每張圖片的 `max_det`。`augment`：`hflip`、`vflip`、`rotate`（機率）搭配 `degrees`、`hsv`。

`AP50`（用來挑檢查點）與 `AP75` 是旋轉 IoU 門檻 0.5 與 0.75 下各類別的平均。`eval: {ap: voc07}` 會用 DOTA 採用的 11 個召回點計算。DOTA 公布的數字來自官方伺服器在測試集上的結果，所以驗證集的結果不能直接相比。

預測會列出 `obb`（與資料相同）以及作為 `polygon` 的四個角點。[匯出的檔案](inference-export-weights.md#onnx-匯出)會給出相同的框。

用任務為「旋轉框偵測」的專案標註圖片（[標註](annotation.md)）；它的快照可以訓練這個模型，模型也能為新圖片預標註。
