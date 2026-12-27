# 模型分析

除了一個分數之外，看模型表現如何：哪些樣本變好、能承受多少雜訊、把什麼看成相似、看著哪裡，以及製作論文用的圖。適用於內建任務與[你自己的實驗](own-training.md)。

## 用途與範圍

| 工具 | 回答的問題 | 需要 |
|---|---|---|
| 逐樣本比較 | 這個改動幫助了哪些樣本，又傷害了哪些？ | 兩次在相同資料上完成的執行 |
| 抗干擾 | 圖片變差時，分數還剩多少？ | 訓練好的模型 |
| 特徵分布圖 | 模型把哪些樣本看成相似？ | 訓練好的模型、至少 3 個樣本 |
| 熱力圖 | 模型的某個部分對圖片的哪裡有反應？ | 訓練好的模型與一張圖片 |
| 圖片與圖表 | 結果並排起來如何？ | 同一個任務的一到六個模型 |

不適用時會說明原因，而不是畫出空白的東西：

- 讀取骨架的模型（骨架動作、2D 到 3D 提升）沒有圖片可以干擾，也沒有熱力圖；讀取影片的模型沒有熱力圖。
- 影片物件分割不提供各樣本的特徵。
- 使用者自己的資料集只有在圖片經過 [`as_input`](own-training.md#分析實驗) 時才能加上干擾。

## 使用方式

以下的「模型」是已完成的訓練或評估的編號、訓練的資料夾，或 `recipe.yaml=weights.pt`。

```bash
cvlib analyze compare 12 15 --save changes.csv           # 逐樣本比較
cvlib analyze robust 12 15 --queue                       # 作為工作；沒有 --queue 時在這裡執行
cvlib analyze robust 12 --corruptions fog jpeg --strengths 1 3 5 --limit 500
cvlib analyze features 12 15 --node res5
cvlib analyze pictures 12 15 --count 6 --out analysis/figure2
cvlib analyze figure analysis/figure2 figure2.pdf --label 0=Baseline 1=Ours --crop 0.2 0.2 0.5 0.5
cvlib analyze explain 12 cat.jpg --class cat --output heat.png
cvlib analyze explain 12 cat.jpg --list                  # 模型的每個部分，以及各自可用的方法
cvlib analyze corruptions cat.jpg --output sheet.png     # 各種干擾的樣子
```

在圖形介面中：已完成的訓練或評估頁上的「分析…」，多個模型則在比較頁。比較頁會列出樣本，工作頁顯示結果，「模型對哪裡有反應」在推論頁。在終端介面中：`/analyze …`，用詞相同；耗時較久的一律成為工作。

分析是種類為 `analyze`、優先順序為 10 的工作，與評估相同。它可以暫停；抗干擾測試會從停下的地方繼續。

## 逐樣本比較

分數來自每次評估都會寫出的 `scores.json`。清單從變化最大的開始；正的變化代表變好，誤差類指標也是如此。樣本或指標不同的兩次執行會被拒絕。偵測中，一張圖片的分數是只用該圖片計算的 AP：它用來找出值得看的圖片，平均起來並不是整個資料集的 AP。

## 抗干擾

13 種干擾，各有 5 個強度：`gaussian_noise`、`shot_noise`、`impulse_noise`；`defocus_blur`、`motion_blur`；`fog`、`rain`、`snow`、`darkness`、`brightness`；`contrast`、`jpeg`、`low_resolution`。它們是 cvlib 自己的版本，大小相對於圖片，所以**數字不能和 ImageNet-C 或 COCO-C 相比**。標籤維持不變，因為沒有東西移動。

- 相同的種子讓每個模型看到相同的干擾圖片。
- 「保留」是各強度的平均除以乾淨時的分數；對誤差則是乾淨時的誤差除以平均。
- 一次執行會為每個模型、干擾與強度各評估一次（一個模型跑完全部是 66 次）。先看大概時，請減少強度或使用 `--limit`。

自己的干擾是[載入的檔案](own-modules.md)中具有下列引數的函式；它會以 `<file>.<function>` 出現在清單中：

```python
def dead_lines(image, strength):          # RGB 或 BGR 位元組，[H, W, 3]；強度 1 到 5；第三個引數會得到亂數產生器
    image[::12 - 2 * strength] = 0
    return image                          # 大小相同：標籤仍必須吻合
```

## 特徵分布圖

取出模型某個部分對每個樣本的輸出（最多 2000 個，平均間隔取樣），對圖片的各位置取平均，再以 PCA 與 t-SNE 畫在平面上。兩者都是精確計算，每次結果都相同。

- **這張圖是近似。** t-SNE 中只有「靠近」有意義：群之間的距離、大小與密度都沒有意義。
- 「最近的鄰居中同類別的比例」用全部數值計算，不是在圖上量的；請用這個數字比較模型。
- 預設的部分：輸出之前的那一個。可以指定模型圖的任何節點，自己的模組也可以。
- 頁面一次最多為三個類別上色，因為再多就不是每個人都能分辨；其他類別為灰色。

## 熱力圖

| 方法 | 顯示 | 需要 |
|---|---|---|
| Grad-CAM | 依「提高答案多少」加權的特徵 (Selvaraju et al., 2017) | 保留圖片位置的部分 |
| activation | 特徵的強度，與答案無關 | 同上 |
| attention | 注意力取自哪裡，對各 head 與 query 平均，或取自 class token | 對位置做注意力的層 |

模型得到的圖片與預測時完全相同。沒有指定節點時，Grad-CAM 取答案所依賴、且保留位置的最後一個部分（以 class token 回答的 ViT 取倒數第二組區塊）；有多個層級的偵測模型取把握最高的偵測所在的層級。答案是預測的類別、把握最高的偵測，或你指定的類別。

**熱力圖是線索，不是證明。** 它顯示網路中某一處的相關性，而不是答案的理由；看起來合理的圖也可能對應錯誤的答案。它的精細度取決於所選的部分（旁邊會寫出格點大小）。幾乎沒訓練過的模型常常給出空白的圖。

## 圖片與圖表

沒有 `--samples` 時，一半樣本是最後一個模型比第一個進步最多的，一半是退步最多的；只有一個模型時取它最差的。**這是挑選極端的例子：請在論文中說明，或自己指定樣本。** 自訂實驗只能顯示 `evaluate` 有回傳圖片的樣本；沒有給出各樣本分數時，取最前面的圖片。

圖表（PNG、SVG 或 PDF）每個樣本一列，欄位是輸入、標準答案與各模型。同一列的每一格以相同比例顯示圖片的同一個部分，可以所有列共用一個裁切範圍，也可以每列各一個。圖片形狀不同而無法裁切時會有提示。標題在 SVG 與 PDF 中保持為文字；在 PDF 中，Latin-1 以外的字元畫成圖。

## 檔案

| 工作資料夾中的檔案 | 內容 |
|---|---|
| `robustness.json` | 乾淨時的分數、每種干擾與強度的值、平均與保留比例 |
| `features.json`, `sheetNN.jpg` | 座標、標籤、分數、`neighbours`；樣本的小圖 |
| `pictures.json`, `pictures/*.png` | 各格圖片，可以反覆用來製作圖表 |

| API | |
|---|---|
| `GET /api/analysis/options` | 干擾、強度與上限 |
| `POST /api/analysis` `{analysis, jobs, models?, options?, gpus?, priority?}` | 排入 `robust`、`features` 或 `pictures`；失敗時 422 與原因 |
| `GET /api/analysis/{job}` | `{spec, data}`：說明與目前已有的結果 |
| `POST /api/analysis/{job}/figure` `{format, options}` | 檔案；提示在標頭 `X-Cvlib-Notes` |
| `GET /api/compare/samples?a=&b=&limit=`, `/api/compare/samples.csv?a=&b=` | 兩個工作逐樣本比較 |
| `POST /api/explain/parts`, `POST /api/explain`（表單，含 `file`、`recipe`、`weights`……） | 模型的各部分；熱力圖 |

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/analysis/corruptions.py`](../../../cvlib/analysis/corruptions.py)、[`robust.py`](../../../cvlib/analysis/robust.py) | 干擾；加上干擾的評估 |
| [`cvlib/analysis/samples.py`](../../../cvlib/analysis/samples.py) | 逐樣本比較；要畫哪些樣本 |
| [`cvlib/analysis/features.py`](../../../cvlib/analysis/features.py) | 特徵、PCA、t-SNE、鄰居 |
| [`cvlib/analysis/explain.py`](../../../cvlib/analysis/explain.py) | 熱力圖 |
| [`cvlib/analysis/pictures.py`](../../../cvlib/analysis/pictures.py)、[`figure.py`](../../../cvlib/analysis/figure.py) | 各格圖片；排版與三種格式 |
| [`cvlib/analysis/jobs.py`](../../../cvlib/analysis/jobs.py)、[`evaluating.py`](../../../cvlib/analysis/evaluating.py) | 說明檔與工作；評估一個模型 |
| [`cvlib/engine/probe.py`](../../../cvlib/engine/probe.py) | 分析如何取得評估的過程 |
| [`cvlib/cli/analyze.py`](../../../cvlib/cli/analyze.py)、[`cvlib/server/analysis_api.py`](../../../cvlib/server/analysis_api.py) | 指令、HTTP |
| [`AnalysisViews.tsx`](../../../web/src/components/AnalysisViews.tsx)、[`AnalyzeDialog.tsx`](../../../web/src/components/AnalyzeDialog.tsx)、[`HeatCard.tsx`](../../../web/src/components/HeatCard.tsx)、[`SampleChanges.tsx`](../../../web/src/components/SampleChanges.tsx) | 頁面 |

測試：[`tests/test_analysis.py`](../../../tests/test_analysis.py)、[`tests/test_analysis_api.py`](../../../tests/test_analysis_api.py)。為什麼這樣設計：[D42](../design/decisions.md)。

## 擴充

新任務需要在它的[套件](task-kits.md)中提供 `Sample.panels`（輸入、標準答案、結果）以製作圖片，並透過 `cvlib.imageio.as_input` 讀取圖片以測試抗干擾。各樣本的分數來自它的評估。新的干擾加進 `CORRUPTIONS`。
