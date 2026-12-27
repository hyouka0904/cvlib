# 雙人互動

從兩個人的關鍵點判斷他們一起在做什麼（握手、推人、擁抱）。模型是 ST-GCN（Yan et al., *Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition*, AAAI 2018），兩個人共用權重再取平均。這是名為 `interaction` 的[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/stgcn.py`](../../../cvlib/modules/stgcn.py) | 使用論文空間分割方式的 `STGCN` |
| [`cvlib/kits/interaction.py`](../../../cvlib/kits/interaction.py) | 從標籤組成配對、共用正規化、指標 |
| [`cvlib/pipeline/person_nodes.py`](../../../cvlib/pipeline/person_nodes.py) | `interaction_model`：每條軌跡的互動 |
| [`scripts/convert_ntu_skeletons.py`](../../../scripts/convert_ntu_skeletons.py) | NTU RGB+D 的 11 個雙人類別 |
| [`stgcn_interaction.yaml`](../../../configs/recipes/stgcn_interaction.yaml) | 訓練 recipe |
| [`stgcn_interaction_synthetic_smoke.yaml`](../../../configs/recipes/stgcn_interaction_synthetic_smoke.yaml) | CPU 試跑 |

## 標籤

使用[動作專案](action-recognition.md)，並在同一段時間**把互動的兩個人都標成相同的類別**。同一部影片中，兩個區段類別相同、在不同軌跡上，且共同時間至少占較短區段的一半，就組成一對；樣本就是它們的共同時間。每個區段只有一個對象。沒有對象的區段會排除並計入報告（`segments_without_partner`）。只是靠近彼此的人，請另加「無互動」之類的類別，否則模型只能從現有互動中選一個給他們。

## 輸入

`sequence` 的用法與骨架動作模型相同（`fps`、`window`、`stride`、`min_point_score`、`min_valid`）。樣本是 `[3, window, 2 K]`；兩個人共用一個中心與一個比例，所以保留了彼此的距離與方向。圖的關鍵點與連線來自資料集，並存進檢查點。

## 辨識

在骨架追蹤工作上按「辨識動作」也會列出互動模型（節點 `interaction_model`）。每一對距離小於 `max_distance`（以較大的人的身長為單位）的軌跡都會判斷。每一格中，一個人取分數最高的那一對；區段會寫明對象 `partner`。附近沒有人的影格是未知，理由為 `alone`。

## NTU RGB+D

`python scripts/convert_ntu_skeletons.py SKELETONS OUT` 把雙人類別寫成快照，使用關節在彩色影像中的位置。論文報告的準確率涵蓋全部 60 類且使用 3D 關節，所以不能當作這個 2D 雙人子集的對照。
