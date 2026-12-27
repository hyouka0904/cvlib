# 光流

用 RAFT（Teed & Deng, *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow*, ECCV 2020）估計兩張圖片之間每個像素的移動。這是一個[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/raft.py`](../../../cvlib/modules/raft.py) | `RAFTEncoder`（特徵、上下文）、`RAFTUpdate`（相關性、GRU、上採樣） |
| [`cvlib/kits/flow.py`](../../../cvlib/kits/flow.py) | 資料集、`.flo`／`.pfm`／KITTI 檔、增強、`SequenceFlowLoss`、指標 |
| [`raft_chairs.yaml`](../../../configs/recipes/raft_chairs.yaml)、[`raft_things.yaml`](../../../configs/recipes/raft_things.yaml) | C+T 訓練流程的兩個階段 |
| [`raft_synthetic_smoke.yaml`](../../../configs/recipes/raft_synthetic_smoke.yaml) | CPU 試跑 |

模型把一對圖片當成片段 `[B, 3, 2, H, W]` 讀入。

## 使用

`raft_things`（BSD-3-Clause）是訓練過 FlyingChairs 與 FlyingThings3D 的權重：

```bash
cvlib predict configs/recipes/raft_things.yaml a.png --second b.png --weights raft_things --output flow.jpg --save flow.json
cvlib predict configs/recipes/raft_things.yaml clip.mp4 --weights raft_things --output flow.mp4
```

`flow.npz` 存有以像素為單位的 `flow` `[H, W, 2]`。對影片而言，某一格的結果是它到下一格的移動。在「推論」頁，一對圖片需要指定第二張。

## 資料

`data.train.root` 搭配 `format`：`chairs`（預設；自己的資料命名為 `<name>_img1.png`、`<name>_img2.png`、`<name>_flow.flo`）、`things`、`sintel` 或 `kitti`；檔案配置寫在 `cvlib/kits/flow.py`。`render` 選擇 Sintel 或 FlyingThings3D 的版本（或 KITTI 的 `flow_noc`），`split_file` 是 FlyingChairs 公開的切分檔，`repeat` 讓小資料集在每個 epoch 出現多次。一次只能訓練一個資料集，所以沒有提供 Sintel 排行榜的最後階段（混合四個資料集）。

## 指標與設定

- `EPE`（用來挑檢查點）：以像素為單位的平均端點誤差。`Fl`：誤差超過 3 px 且超過 5 % 的像素比例。
- `graph_overrides.refine.iters`／`test_iters`：訓練／預測時的更新次數（論文：12；Sintel 為 32，KITTI 為 24）。
- `graph_overrides.cnet.freeze_norm`：固定 batch norm 的統計值，FlyingChairs 之後的每個階段都使用。
- 訓練的裁切大小是 8 的倍數，且至少 128 像素；其他圖片會補邊。
- 相關性張量所需的記憶體隨圖片邊長的四次方成長。裝置記憶體不足時，請用較小的圖片。
