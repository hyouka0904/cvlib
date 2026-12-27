# 影片物件分割

把第一格的遮罩傳遍整部影片：標出一或多個物件一次，就得到它們在每一格的遮罩。模型是 STCN（Cheng et al., *Rethinking Space-Time Networks with Improved Memory Coverage for Efficient Video Object Segmentation*, NeurIPS 2021）。這是名為 `vos` 的[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/stcn.py`](../../../cvlib/modules/stcn.py) | `STCN`：key 與 value 編碼器、讀取記憶、解碼器 |
| [`cvlib/kits/vos.py`](../../../cvlib/kits/vos.py) | 資料、`PropagationLoss`、`Propagator`、J 與 F |
| [`stcn_davis.yaml`](../../../configs/recipes/stcn_davis.yaml) | DAVIS 2017：評估公開權重、微調 |
| [`stcn_synthetic_smoke.yaml`](../../../configs/recipes/stcn_synthetic_smoke.yaml) | CPU 試跑 |

作者的權重登記為 `stcn`（MIT）：

```bash
cvlib predict configs/recipes/stcn_davis.yaml clip.mp4 --weights stcn --mask first_frame.png --output out.mp4 --save out.json
```

在介面中，為影片選擇這類 recipe 時，「推論」頁會要求提供遮罩。

## 遮罩

與影片同大小的 PNG。調色盤或灰階圖片中，每個像素的值是物件編號（1 到 254）；0 是背景，255 會忽略。黑白或彩色圖片視為單一物件：所有不是黑色的部分。JSON 結果逐格列出每個物件的 `area`、`box` 與 `segmentation`（COCO RLE）。

## 資料

使用 DAVIS 的配置：`img_dir` 與 `mask_dir` 裡每部影片一個資料夾、檔名相同，`list` 是列出要用哪些影片的文字檔（預設全部）。訓練依序取三格，彼此最多相隔 `augment.max_skip`，最多兩個物件；`repeat` 設定每部影片在一個 epoch 使用幾次。只追蹤第一格出現的物件。

想標註自己的影片，請用任務為「影片物件遮罩」的專案（[標註](annotation.md)）：標一格，讓這個模型把遮罩往後傳，再修正。快照會寫出這個配置。

## 設定與指標

`propagation`：`size`（短邊，480）、`every`（每 n 格記住一格）、`top_k`（每個像素比對的位置數）、`max_frames`（記住的格數；0 代表不限）。有上限時，第一格會保留，它之後最舊的先移除。預設 64 讓長影片的記憶體用量有上限。

`J` 是區域的重疊程度，`F` 是輪廓在對角線 0.8 % 以內的吻合程度，`JF` 是兩者平均，用來挑檢查點。與 DAVIS 評估相同，第一格與最後一格不計，並對物件取平均。
