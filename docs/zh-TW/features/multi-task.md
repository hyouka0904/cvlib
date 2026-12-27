# 一個模型同時做分割與深度

一個骨幹、兩個輸出：每個像素的類別與距離。兩個 loss 的權重由各自的不確定度學得（Kendall et al., *Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics*, CVPR 2018）。這是名為 `multitask` 的[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/kits/multitask.py`](../../../cvlib/kits/multitask.py) | 資料、`UncertaintyWeightedLoss`、指標 |
| [`multitask_r50.yaml`](../../../configs/models/multitask_r50.yaml) | 共用的 ResNet-50 與 `ASPP`，每個任務一個小 head |
| [`multitask_r50_nyu.yaml`](../../../configs/recipes/multitask_r50_nyu.yaml) | NYU Depth v2 |
| [`multitask_synthetic_smoke.yaml`](../../../configs/recipes/multitask_synthetic_smoke.yaml) | CPU 試跑 |

模型圖的 `outputs` 有兩項：先是分割，再是反深度。任何具有這兩個輸出且大小與輸入相同的模型圖都能使用。

**資料。** 一個[語意分割](semantic-segmentation.md)資料集，再加上 `depth_dir`，每張圖片在裡面有相對路徑相同的深度圖（格式、`depth_scale` 與 `max_depth` 同[單圖深度](depth.md)）。沒有深度圖的圖片只訓練分割。增強把圖片放大時，深度會以相同倍率縮小。

**Loss。** `exp(-s1) CE + s1/2 + exp(-s2)/2 L1 + s2/2`，其中 `s1`、`s2` 由學習得到；目前的權重寫在訓練紀錄裡（`weight_segmentation`、`weight_depth`）。`learned: false` 會固定它們，供比較使用。

**指標。** `mIoU` 用來挑檢查點；`abs_rel`、`rmse`（公尺）與 `delta1` 直接比較深度，不做相對深度模型的對齊。

論文的第三個任務「實例分割」沒有包含在內。論文的結果是三個任務都有的 Cityscapes，所以不能當作這個 recipe 的對照。
