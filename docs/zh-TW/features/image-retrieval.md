# 影像檢索

找出與查詢圖片同類別（商品、物種、地點）的圖片。模型是 Proxy-Anchor（Kim et al., *Proxy Anchor Loss for Deep Metric Learning*, CVPR 2020）：ResNet、平均 + 最大池化與一層線性層輸出長度為 1 的特徵向量；訓練時把它拉向所屬類別的代理向量。這是一個[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/kits/retrieval.py`](../../../cvlib/kits/retrieval.py) | `RetrievalKit`, `ProxyAnchorLoss`, `ranking_metrics` |
| [`cvlib/modules/embed.py`](../../../cvlib/modules/embed.py) | `EmbeddingHead`（池化方式 `avg`、`max`、`avg+max` 或 `gem`） |
| [`proxy_anchor_r50_cub.yaml`](../../../configs/recipes/proxy_anchor_r50_cub.yaml) | CUB-200-2011，ResNet-50，512 維 |
| [`resnet18_embed_synthetic_smoke.yaml`](../../../configs/recipes/resnet18_embed_synthetic_smoke.yaml) | CPU 試跑 |

## 資料

使用分類資料集：每張圖片一個類別的檔案，或每個類別一個資料夾（`data.train.root`）。**分類專案**可以從它的資料集頁訓練。驗證的類別可以和訓練的類別不同，如 CUB-200、Cars-196 與 SOP 常用的做法。

`data.gallery`（形式與 `data.val` 相同）是選填的搜尋對象。沒有設定時，每張驗證圖片在其他驗證圖片中搜尋。

## 指標

`R@1`、`R@2`、`R@4`、`R@8`：最近的 K 張裡有同類別圖片的查詢比例；`R@1` 用來挑 `best.pt`。`mAP`：對整個排序計算的 mean average precision。沒有同類別對象的查詢不計入（報告中的 `left_out`）。

## 搜尋

```bash
cvlib predict configs/recipes/proxy_anchor_r50_cub.yaml query.jpg --weights runs/cub/best.pt --output nearest.jpg \
  --set data.gallery.root=/data/products
```

輸出列出最近的十張圖片，並顯示前五張。在「推論」頁，把要搜尋的圖片寫進「覆寫 recipe 設定」（`data.gallery.root=/data/products`）。模型載入期間會保留這些圖片的特徵；每次執行 `cvlib predict` 都會重新計算。

## 設定與限制

- `optim.group_lr_mult.criterion` 設定代理向量相對於模型的學習率倍率（論文為 100）。
- 論文在第一個 epoch 凍結骨幹、先暖身新的層；這裡沒有實作。
- 搜尋是精確比對，且在記憶體中進行。沒有存在磁碟上的索引。
