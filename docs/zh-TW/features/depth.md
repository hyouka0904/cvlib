# 單圖深度估計

用 MiDaS v2.1 small（Ranftl et al., *Towards Robust Monocular Depth Estimation*, TPAMI 2022）從一張圖片估計相對的反深度（越近數值越大）。這是一個[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/efficientnet.py`](../../../cvlib/modules/efficientnet.py) | EfficientNet-Lite 各階段 |
| [`cvlib/modules/depth.py`](../../../cvlib/modules/depth.py) | 解碼器 `RefineDepthHead` |
| [`cvlib/kits/depth.py`](../../../cvlib/kits/depth.py) | 資料、`AffineInvariantDepthLoss`、指標、預測 |
| [`cvlib/kits/dense.py`](../../../cvlib/kits/dense.py) | 逐像素任務套件共用的增強 |
| [`midas_small_nyu.yaml`](../../../configs/recipes/midas_small_nyu.yaml) | 從公開權重出發的 NYU Depth v2 |
| [`midas_small_synthetic_smoke.yaml`](../../../configs/recipes/midas_small_synthetic_smoke.yaml) | CPU 試跑 |

公開權重登記為 `midas_v21_small`（MIT），所以不必訓練就能預測：

```bash
cvlib predict configs/recipes/midas_small_nyu.yaml photo.jpg --weights midas_v21_small --output depth.jpg --save depth.json
```

`depth.npz` 會存有與照片同大小的 `inverse_depth`。這些數字沒有單位：MiDaS 預測的深度只確定到一個比例與一個位移。

## 資料

`data.train` 與 `data.val` 可以是檔名相同的 `img_dir` + `depth_dir`，或是每行寫 `<image> <depth map>` 的 `ann_file`（`root` 是路徑的起點資料夾）。深度圖可以是 PNG 檔，數值會除以 `depth_scale`（1000：公釐，預設；256：KITTI），或是以公尺為單位的 `.npy` 檔。0 代表未知。`max_depth` 排除更遠的部分。

## Loss 與指標

- loss 比較反深度：先移除每張圖的中位數與平均絕對偏差，忽略最大的 20 % 殘差，再加上四種尺度的梯度比對項。
- 評估時對每張圖片以最小平方法把預測的比例與位移對齊到真實反深度，再取倒數，報告 `abs_rel`（用來挑檢查點，越低越好）、以公尺為單位的 `rmse`，以及 `delta1`。
- 評估與預測都保持長寬比：圖片會縮放到 `data.img_size` 之內，邊長為 32 的倍數。

論文的混合資料集訓練（它的多個資料集與多目標最佳化）沒有包含在內。
