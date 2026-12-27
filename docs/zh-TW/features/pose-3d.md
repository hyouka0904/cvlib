# 3D 人體姿態

把人的 2D 關鍵點提升成空間中的位置，以相對於髖部的公釐表示。模型是 Martinez et al., *A simple yet effective baseline for 3d human pose estimation*（ICCV 2017）的全連接網路。這是名為 `pose3d` 的[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/lifting.py`](../../../cvlib/modules/lifting.py) | `LiftingMLP`：線性層組成的殘差區塊、權重範數上限 |
| [`cvlib/kits/pose3d.py`](../../../cvlib/kits/pose3d.py) | 資料集檔案、正規化、MPJPE、提升一張圖片 |
| [`scripts/convert_human36m.py`](../../../scripts/convert_human36m.py) | Human3.6M → 資料集檔案 |
| [`lifting_mlp_h36m.yaml`](../../../configs/recipes/lifting_mlp_h36m.yaml) | 以真實 2D 位置為輸入的 Human3.6M |
| [`lifting_mlp_synthetic_smoke.yaml`](../../../configs/recipes/lifting_mlp_synthetic_smoke.yaml) | CPU 試跑 |

沒有 cvlib 能直接使用的公開權重：模型要先訓練才能預測。

## 資料

`ann_file` 是只含純陣列的 `.npz`（沒有 pickle 物件）；關鍵點 0 是根節點。

| 陣列 | 形狀 | 內容 |
|---|---|---|
| `pose2d` | N, K, 2 | 像素 |
| `pose3d` | N, K, 3 | 相機座標軸下的公釐：x 向右、y 向下、z 向遠處 |
| `size` | N, 2 | 圖片的寬與高 |
| `action`, `actions` | N; A | 編號與名稱；指標依動作平均 |
| `keypoints`, `edges`, `flip_pairs` | K; E, 2; P, 2 | 骨架 |

Human3.6M 只提供給註冊的研究者。把它的 `D2_Positions` 與 `D3_Positions_mono` 壓縮檔解開後執行：

```bash
python scripts/convert_human36m.py /data/h36m "$CVLIB_HOME/datasets/human36m"
```

受試者 1、5、6、7、8 用於訓練，9、11 用於驗證。轉換程式需要 `pip install cdflib`。它以相同配置寫出的檔案測試過，沒有用原始錄影測試。

## 圖片與影片

`person` 指定一個偵測模型與一個 2D 關鍵點模型（各有 `recipe` 與 `weights`）、偵測的最低 `score`、人的類別（`class`，0），以及每張圖片最多幾人（`max`，20）。沒有這個區段時，使用 RT-DETR-R18 與 SimplePose-R18 和它們的公開權重。每個人各自提升；影片逐格讀取，不做平滑。2D 模型是 COCO 關鍵點、3D 模型是 Human3.6M 關鍵點時，髖部與胸部取中點，脊椎與頭頂由它們估計。

JSON 結果列出 `people`，各有 `box`、`score` 與 `keypoints`（`x`、`y` 為像素，`position` 為公釐）。圖片從相機方向與轉 60 度的方向顯示前兩個人。

## 指標

`MPJPE` 是根節點對齊後的平均關節距離，以公釐為單位（protocol 1），用來挑檢查點；`P_MPJPE` 是再經過最佳旋轉、縮放與位移後的距離（protocol 2）。越低越好。
