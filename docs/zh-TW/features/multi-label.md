# 多標籤分類

每張圖片可以有任意數量的類別，在 ResNet 上使用 Ben-Baruch et al., *Asymmetric Loss For Multi-Label Classification*（ICCV 2021）的非對稱 loss。這是一個[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/kits/multilabel.py`](../../../cvlib/kits/multilabel.py) | `MultiLabelKit`, `MultiLabelDataset`, `AsymmetricLoss`, `multilabel_metrics` |
| [`resnet101_multilabel_coco.yaml`](../../../configs/recipes/resnet101_multilabel_coco.yaml) | MS-COCO 2014，448 px |
| [`resnet18_multilabel_synthetic_smoke.yaml`](../../../configs/recipes/resnet18_multilabel_synthetic_smoke.yaml) | 用合成圖形在 CPU 試跑 |

## 資料

COCO 偵測檔本身就是多標籤資料集：一張圖片的標籤就是它所有框的類別。沒有 `bbox` 的標註是整張圖片的標籤。沒有標註的圖片對每個類別都是負樣本。

所以**偵測專案**可以直接訓練它：資料集頁 → 「拿來訓練」→ 選擇多標籤 recipe。

```bash
python scripts/make_synthetic.py "$CVLIB_HOME/datasets/synthetic"
cvlib train configs/recipes/resnet18_multilabel_synthetic_smoke.yaml --work-dir runs/multilabel
cvlib predict configs/recipes/resnet18_multilabel_synthetic_smoke.yaml photo.jpg --weights runs/multilabel/best.pt
```

## Loss 與指標

- `AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05)`：負樣本與正樣本的 focusing 指數；機率低於 `clip` 的負樣本不計 loss。對類別加總、對批次平均。三者都設為 0 就是 binary cross-entropy。
- `mAP` 用來挑 `best.pt`：各類別 average precision 的平均（在每個正樣本處取精確率，不內插）。沒有正樣本圖片的類別不計入。
- `CF1` 與 `OF1`：分數門檻 0.5 的 F1，分別按類別平均與對所有標籤計算。

## 與論文的差異

沒有實作 RandAugment、Cutout 與 one-cycle 學習率；recipe 使用 cvlib 的裁切、翻轉與顏色增強，搭配 cosine 學習率。沒有實際跑過 COCO 訓練。
