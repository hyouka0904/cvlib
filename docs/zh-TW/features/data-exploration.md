# 訓練之前：預覽、資料探索與速度

在訓練花掉一整晚之前先看三件事：什麼進了模型、資料裡有什麼、時間花在哪裡。

## 用途與範圍

| 工具 | 回答的問題 | 適用於 |
|---|---|---|
| 預覽 | 模型實際收到哪些圖片與標籤？ | 所有內建任務與[自己的實驗](own-training.md) |
| 探索 | 驗證圖片有沒有出現在訓練資料裡？哪些不尋常？接下來該標哪些？ | 讀取圖片的 recipe、資料夾、標註頁面的資料集、樣本含有圖片的自訂實驗 |
| 剖析 | 一步訓練的時間與記憶體用在哪裡？ | 所有以步驟訓練的任務；不包括一次擬合完成的 PatchCore |

## 使用方式

```bash
cvlib preview configs/recipes/yolox_s_voc.yaml --count 16 --output sheet.png
cvlib analyze explore configs/recipes/yolox_s_voc.yaml                 # 比對訓練與驗證資料
cvlib analyze explore photos/ --pool unlabelled/ --suggest 50 --features dinov2
cvlib analyze explore dataset:3 --like cat.jpg                         # 標註頁面的資料集
cvlib analyze profile configs/recipes/yolox_s_voc.yaml --steps 50 --queue
```

在圖形介面中：新實驗視窗的「訓練前」一列，以及資料集頁的「探索資料」。在終端介面中：`/preview RECIPE` 與 `/analyze explore|profile …`。探索與剖析會成為種類為 `analyze` 的工作。

## 預覽

建立 recipe 的訓練器，由它自己的 loader 給出最前面的批次，所以圖片呈現的增強、大小與標籤和訓練時完全相同；這段程式沒有第二個版本。不會訓練或儲存任何東西。沒有圖片的樣本（骨架、自己的資料）以文字描述。看起來有問題的地方會有提示，例如某個樣本沒有任何標籤。

## 探索

| 部分 | 做法 | 限制 |
|---|---|---|
| 重複 | 一律用像素：縮成 32 x 32 後相關係數至少為 `--same`（0.98）的圖片 | 找得到重新存檔、改大小或調亮的副本，以及影片的相鄰影格；找不到鏡像或大幅裁切的 |
| 同時出現在兩邊 | 跨訓練與驗證資料的重複 | — |
| 圖片相同但標籤不同 | 標籤不同的重複圖片 | 需要標籤 |
| 和其他圖片不像 | 依特徵，連最近的鄰居都很遠 | 用 `pixels` 時只看顏色與大致形狀：找不到雜訊圖片，用 `dinov2` 可以 |
| 沒有內容 | 只有一種顏色的圖片 | — |
| 接下來值得標註 | 離所有已標註或已選圖片最遠的未標註圖片（k-center greedy, Sener and Savarese, 2018） | 著重涵蓋資料；不知道模型會答錯什麼，也偏好不尋常的圖片。副本與空白圖片不列入 |

- `--features`：`pixels`（預設，不需下載）、`dinov2`（88 MB，只下載一次），或訓練好的模型：工作編號、訓練的資料夾，或 `recipe.yaml=weights.pt`；`--node` 選擇其中哪個部分。
- 最多 20,000 張圖片；更多時或使用 `--limit` 時，會平均間隔取樣。被略過的圖片，其副本就找不到。
- **它只產生清單**：不會刪除、移動或改變任何東西。

## 剖析

照原本的設定訓練幾步（recipe 的批次大小、worker 與精度），並為每個階段計時：讀檔、準備樣本、搬到裝置、forward、loss、backward、優化器、儲存，以及其餘部分。

- **一般訓練不含計時程式**，速度和以前一樣。
- 使用多個 worker 時，計入的是訓練「等待」資料的時間，再依單一程序的測量分成讀檔與準備。它也會指出多少 worker 就足夠，以及哪些函式最花時間。
- 儲存的時間平均分攤到 recipe 兩次存檔之間的步數。評估不測量。
- 記憶體：權重、梯度、優化器的狀態、一個批次，以及模型各部分為計算梯度保留的內容。這是由張量加總得出；只有在 GPU 上執行時才有 GPU 的峰值。
- 在 CPU 上，模型所占的時間遠比在 GPU 上多。請在實際訓練的機器上測量。GPU 的測量還沒有在真正的 GPU 上試過。

## 檔案

| 工作資料夾中的檔案 | 內容 |
|---|---|
| `explore.json`, `sheetNN.jpg` | 項目、鄰居、群組、`leaked`、`outliers`、`blank`、`suggested`、提示；小圖 |
| `duplicates.csv`, `suggested.txt` | 相同內容的清單，供其他程式使用 |
| `profile.json` | 階段、資料、記憶體、各部分 |

| API | |
|---|---|
| `POST /api/preview` `{recipe, overrides, count}` | 以 base64 PNG 表示的小圖與各自的文字、形狀與提示；失敗時回傳 422 與原因 |
| `POST /api/analysis` `{analysis: "explore", jobs?, models?, options}` | `options` 含 `recipe` 與 `set`，或 `folders`，或 `dataset`；另有 `pool`、`features`、`like`、`suggest`……；特徵由工作或模型提供 |
| `POST /api/analysis` `{analysis: "profile", options: {recipe, set, steps}}` | |
| `GET /api/analysis/{job}` | 說明與結果 |

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/engine/preview.py`](../../../cvlib/engine/preview.py) | 預覽 |
| [`cvlib/analysis/explore.py`](../../../cvlib/analysis/explore.py) | 探索 |
| [`cvlib/analysis/profile.py`](../../../cvlib/analysis/profile.py) | 計時與記憶體 |
| [`PreviewResult.tsx`](../../../web/src/components/PreviewResult.tsx)、[`ExploreDialog.tsx`](../../../web/src/components/ExploreDialog.tsx)、[`DataViews.tsx`](../../../web/src/components/DataViews.tsx) | 頁面 |

測試：[`tests/test_preview.py`](../../../tests/test_preview.py)、[`tests/test_explore.py`](../../../tests/test_explore.py)、[`tests/test_profile.py`](../../../tests/test_profile.py)、[`DataViews.test.tsx`](../../../web/src/components/DataViews.test.tsx)。為什麼這樣設計：[D44](../design/decisions.md)。
