# 異常偵測

只從良品圖片學習，找出不一樣的圖片與區域。模型是 PatchCore（Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022）。這是一個[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/patchcore.py`](../../../cvlib/modules/patchcore.py) | `PatchCoreHead`（patch 特徵、記憶庫、距離）、`coreset` |
| [`cvlib/kits/anomaly.py`](../../../cvlib/kits/anomaly.py) | `AnomalyKit`, `AnomalyDataset`, `auroc`, `best_threshold` |
| [`patchcore_wrn50_mvtec.yaml`](../../../configs/recipes/patchcore_wrn50_mvtec.yaml) | 在一個 MVTec AD 類別上的 PatchCore-10% |
| [`patchcore_r18_synthetic_smoke.yaml`](../../../configs/recipes/patchcore_r18_synthetic_smoke.yaml) | CPU 試跑 |

## 運作方式

1. ImageNet 骨幹的第二與第三階段輸出兩張特徵圖。每個位置用它的 3x3 鄰域描述，池化成 1024 個數值。
2. 「訓練」就是把正常圖片跑過一遍：先做隨機投影，再用貪婪式 coreset 保留 10 % 的 patch 特徵，使每個 patch 附近都有一個被保留的特徵。不會改變任何權重。
3. patch 的分數是它到最近保留特徵的距離。圖片的分數是其中最大的 patch 分數；分數圖會放大並平滑（`sigma`）。

和作者的程式一樣，圖片分數沒有依最近特徵的鄰域重新加權（論文的式 7）。

## 資料

使用 MVTec AD 的配置，設定為 `data.train.root` 與 `data.val.root`：

```text
bottle/train/good/*.png
bottle/test/good/*.png
bottle/test/<defect>/*.png
bottle/ground_truth/<defect>/<name>_mask.png    （選用：計算像素 AUROC 時需要）
```

想標註自己的圖片，請用任務為「異常偵測」的專案（[標註](annotation.md)）；快照會寫出這些資料夾。

## 設定、指標、輸出

| 設定 | 意義 |
|---|---|
| `anomaly.resize`, `data.img_size` | 圖片縮放成 `resize` 的正方形，分析中央 `img_size` 的部分 |
| `anomaly.coreset` | 保留的 patch 特徵比例 |
| `anomaly.sigma` | 分數圖的平滑程度，以像素為單位 |

`image_AUROC` 用來挑檢查點，`pixel_AUROC` 評判分數圖。在測試集上圖片 F1 最高的門檻存進檢查點，並決定預測中的 `anomaly: true / false`；實際上線時，請用不屬於報告測試集的圖片設定門檻。`cvlib predict --save x.json` 也會把分數圖寫到 `x.npz`。

```bash
python scripts/make_synthetic_kits.py "$CVLIB_HOME/datasets" --only anomaly
cvlib train configs/recipes/patchcore_r18_synthetic_smoke.yaml --work-dir runs/anomaly
cvlib predict configs/recipes/patchcore_r18_synthetic_smoke.yaml part.png --weights runs/anomaly/best.pt --output out.jpg
```

MVTec AD 公布的數字是 15 個類別各自訓練後的平均。`wide_resnet50_2_imagenet_tv` 是論文使用的骨幹；`wide_resnet50_2_racm_in1k` 結構相同，但使用另一組 ImageNet 權重。
