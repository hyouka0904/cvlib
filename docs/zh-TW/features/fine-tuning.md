# 微調：ViT 骨幹、LoRA 與蒸餾

從大型預訓練模型出發，而不是從零開始：把公開骨幹接到任何 head 之下、只訓練旁邊的一小部分，或讓小模型向大模型學習。一切都在 recipe 中設定，並可用於實驗組、比較與匯出。

## 用途與範圍

| 工具 | 適用 | 不適用 |
|---|---|---|
| 使用 DINO 與 DINOv2 權重的 ViT 元件 | 所有有模型圖的任務：附有分類、分割與偵測的 recipe | — |
| LoRA | 所有以 loss 訓練的內建任務，以及[你自己的實驗](own-training.md) | 異常偵測（沒有東西要訓練） |
| 以輸出蒸餾 | 輸出為類別或數值的任務，以及偵測模型 YOLOX、RTMDet、FCOS | 以一組物件回答的模型（RT-DETR、D-FINE）：請對應節點 |
| 以節點蒸餾 | 任何模型圖，只要兩個節點的種類相同 | 影片物件分割、異常偵測 |

還沒有量過實際訓練後的準確率；那需要 GPU。檢查過的是：骨幹的數值與官方程式相同，而且每條路徑都能訓練、接續、評估與匯出。

## ViT 骨幹

| 節點 | 輸出 |
|---|---|
| `ViTEmbed` | patch、class token、register 與位置編碼組成的 token；位置編碼會縮放到輸入大小 |
| `ViTBlocks` | `n` 個 transformer 區塊；接連使用多個，就能逐一凍結或對應各部分 |
| `TokenNorm` | 最後的 norm |
| `TokensToMap` | 把 patch token 變成特徵圖，供分割與偵測使用 |
| `TokensToVector` | class token、平均，或兩者，供分類使用 |
| `MapPyramid` | 從 ViT 唯一的特徵圖產生金字塔的一層（依 ViTDet, Li et al., 2022） |

| 權重 | 骨幹 | 授權 |
|---|---|---|
| `dino_vits16`, `dino_vits8`, `dino_vitb16` | DINO (Caron et al., 2021) | Apache-2.0 |
| `dinov2_vits14`, `dinov2_vitb14`，兩者都有 `_reg` 版（register） | DINOv2 (Oquab et al., 2023) | Apache-2.0 |

DINOv3 與 DINOv2 的醫學版本使用其他授權，所以不提供。

| 模型圖 | Recipe |
|---|---|
| [`dinov2_vit14_cls.yaml`](../../../configs/models/dinov2_vit14_cls.yaml) | [`dinov2_vits14_cls.yaml`](../../../configs/recipes/dinov2_vits14_cls.yaml)，搭配 LoRA |
| [`dinov2_vit14_seg.yaml`](../../../configs/models/dinov2_vit14_seg.yaml) | [`dinov2_vits14_seg.yaml`](../../../configs/recipes/dinov2_vits14_seg.yaml) |
| [`dino_vit16_fcos.yaml`](../../../configs/models/dino_vit16_fcos.yaml) | [`dino_vits16_fcos_coco.yaml`](../../../configs/recipes/dino_vits16_fcos_coco.yaml) |
| [`dino_vit16_cls.yaml`](../../../configs/models/dino_vit16_cls.yaml) | — |

輸入大小必須是 patch 大小（14 或 16）的倍數。這些 recipe 不是論文的復現：沒有對應的公布數字。

## LoRA

LoRA（Hu et al., 2021）保留預訓練權重，並在每個權重旁學習一個小的乘積：`W + alpha / rank * B @ A`。需要訓練的數值較少，優化器用的記憶體較少，模型原本學到的東西也較少流失。

```yaml
pretrained: {source: dinov2_vits14}
lora: {rank: 8}                          # 骨幹的各層；neck 與 head 完整訓練
```

| 設定 | 預設 | 意義 |
|---|---|---|
| `rank` | 8 | 乘積的大小；0 會關閉 LoRA，例如在實驗組中使用 |
| `alpha` | 與 rank 相同 | 強度：乘積會乘上 `alpha / rank` |
| `layers` | 骨幹；自訂實驗則為全部 | 名稱或樣式，例如 `["blocks*.attn.qkv"]` |
| `train` | 無 | 位於凍結部分、但要完整訓練的參數 |

- 它作用在權重上，而不是層上：所有 `nn.Linear`、卷積與 `nn.MultiheadAttention`，自己的模組裡的也包括在內。乘積不會比權重小的層（depthwise 卷積）會略過並保持凍結。
- 日誌會寫明訓練了多少層與多少參數。
- `best.pt` 與 `last.pt` 保存兩個部分，所以可以接續訓練。**評估、預測與匯出會自動把它們相加。** 要取得一般權重的檔案：`cvlib weights merge runs/x/best.pt merged.pt`。

## 蒸餾

```yaml
distill:
  teacher: {recipe: runs/big/recipe.yaml, path: runs/big/best.pt}   # 或 {recipe: ..., source: <公開權重>}
  output: 1.0                                  # 對應教師輸出的權重；0：不使用
  temperature: 4                               # 軟化類別機率
  nodes:                                       # 兩個模型內部的特徵
    - {student: res5, teacher: norm, weight: 1.0, how: cosine}      # 或 how: mse（預設）
```

- 這些項目會加到 recipe 自己的 loss，並各自畫成曲線（`distill`、`distill_<node>`）。只想向教師學習時，把一般 loss 的權重設為 0：`losses: [{type: criterion, weight: 0}]`。
- 以輸出蒸餾：分類與分割使用軟化的類別（Hinton et al., 2015），深度、關鍵點與特徵向量使用數值差異。偵測模型逐位置比較，並依教師的把握程度加權；兩者需要相同的類別與 stride。
- 以節點蒸餾：以學習得到的線性映射把學生的通道轉成教師的通道；特徵圖會縮放。兩張特徵圖、兩列 token 或兩個向量可以對應，特徵圖和向量不行。
- 教師看到相同的增強圖片並使用自己的正規化，絕不會被更新，也不在學生的任何檢查點中。訓練會多花教師 forward 一次的時間。

自訂實驗自己呼叫教師：

```python
import torch
from torch import nn

from cvlib.distill import FeatureMatch, Teacher


class Small(nn.Module):
    def __init__(self, recipe: str, weights: str):
        super().__init__()
        self.net = nn.Conv2d(3, 32, 3, stride=16, padding=1)
        self.teacher = Teacher(recipe, weights, nodes=["res5"], output=False)  # 不屬於這個模組
        self.match = FeatureMatch(32, 512, "cosine")  # 學生與教師的通道數

    def training_step(self, batch):
        images = batch["images"]  # [B, 3, H, W]，BGR，0 到 255
        self.teacher(images)
        return self.match(self.net(images / 255), self.teacher.nodes["res5"])
```

`soft_targets(student, teacher, temperature)` 對類別分數做相同的事。

## 在介面中

「新實驗」→「微調方式」提供 LoRA 的 rank，以及選擇已完成的訓練作為教師；其他設定寫在覆寫欄。比較報告會列出兩者，因為有教師的模型若不說明就不能相提並論。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/vit.py`](../../../cvlib/modules/vit.py) | ViT 元件 |
| [`cvlib/weights/convert.py`](../../../cvlib/weights/convert.py)、[`download.py`](../../../cvlib/weights/download.py) | 官方權重的名稱；它們的來源 |
| [`cvlib/weights/lora.py`](../../../cvlib/weights/lora.py) | LoRA：加入、合併、檢查 |
| [`cvlib/distill.py`](../../../cvlib/distill.py) | 教師、各項目、檢查 |
| [`FineTune.tsx`](../../../web/src/components/FineTune.tsx) | 視窗中的這一部分 |

測試：[`tests/test_vit.py`](../../../tests/test_vit.py)；`tests/data/vit_reference.json` 保存官方程式對極小模型的輸出。為什麼這樣設計：[D44](../design/decisions.md)。
