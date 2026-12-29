# 語意分割

逐像素分類：圖片的每個像素屬於一個類別，或被忽略。它與偵測和分類使用相同的模型圖、recipe、訓練器、排程器、標註工具與 pipeline，另外加上類別編號遮罩、每個階段都會檢查的固定編號對應、遮罩編輯器、含錯誤像素的 mIoU 報告，以及寫出遮罩與疊圖的 pipeline 節點。

## 用途與範圍

- 在語意分割專案中標註像素：多邊形、筆刷、智慧選取（Segment Anything）、清除，以及接受或拒絕模型的預測。
- 以原始解析度匯入與匯出遮罩及其類別對照表。
- 從指令或介面以分割模型訓練、評估、預測與預標註。
- 在 pipeline 中執行分割模型，寫出類別遮罩、彩色疊圖與類別對照表。
- 只處理靜態圖片，每個像素一個類別。[全景分割](panoptic-segmentation.md)（個別物件與區域）與[影片物件分割](video-object-segmentation.md)是獨立的任務。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/segment.py`](../../../cvlib/modules/segment.py) | `SegHead`：輕量 FPN 解碼器，logits 縮放到輸入大小 |
| [`cvlib/detectors/segmenter.py`](../../../cvlib/detectors/segmenter.py) | `SegScores`、`SegmentationCriterion`（對有標籤像素計算 cross-entropy）、`SegmentationPostprocess` |
| [`cvlib/data/segmentation.py`](../../../cvlib/data/segmentation.py) | 遮罩編碼、類別對照表（`seg_class_map`、`id_lut`、`index_to_id`）、`scan_masks`、`SegmentationDataset`、圖片與遮罩一起縮放、轉換 |
| [`cvlib/engine/segment.py`](../../../cvlib/engine/segment.py) | `SegmentationTrainer`、`evaluate_segmenter`、混淆矩陣指標、`segmentation.json`、`render_sample` |
| [`cvlib/engine/predictor.py`](../../../cvlib/engine/predictor.py) | `SegmentationPredictor`（原圖大小的機率、原始編號的遮罩） |
| [`cvlib/annotate/semseg.py`](../../../cvlib/annotate/semseg.py) | `ClassMasks`、`SegmentationStore`：標籤與待確認遮罩、可用數量、快照、遮罩匯出與匯入 |
| [`cvlib/annotate/prelabel.py`](../../../cvlib/annotate/prelabel.py) | `prelabel_segment` |
| [`cvlib/pipeline/seg_nodes.py`](../../../cvlib/pipeline/seg_nodes.py) | 節點 `segmentation_model` 與 `mask_output` |
| [`configs/models/resnet18_seg.yaml`](../../../configs/models/resnet18_seg.yaml) | 基準模型圖 |
| [`configs/recipes/resnet18_seg.yaml`](../../../configs/recipes/resnet18_seg.yaml)、[`resnet18_seg_synthetic_smoke.yaml`](../../../configs/recipes/resnet18_seg_synthetic_smoke.yaml) | 以 ImageNet 初始化的 recipe 與 CPU 試跑 recipe（96 px） |
| [`scripts/make_synthetic_seg.py`](../../../scripts/make_synthetic_seg.py) | 可重現的資料集：非正方形圖片、背景／方形／圓盤（編號 1、2、5）、未標註的條帶、空白遮罩 |
| [`cvlib/assist/sam.py`](../../../cvlib/assist/sam.py) | `Sam`：Segment Anything 的網路；[`assistant.py`](../../../cvlib/assist/assistant.py) 的 `SamAssistant` 在編輯器第一次點選時載入它 |
| [`web/src/pages/MaskAnnotate.tsx`](../../../web/src/pages/MaskAnnotate.tsx)、[`web/src/lib/semseg.ts`](../../../web/src/lib/semseg.ts) | 遮罩編輯器；多邊形填滿、填色規則、接受／拒絕、遮罩傳輸 |
| [`web/src/components/SegmentationReport.tsx`](../../../web/src/components/SegmentationReport.tsx)、[`MaskResults.tsx`](../../../web/src/components/MaskResults.tsx) | 實驗報告與樣本檢視；pipeline 的遮罩結果 |

## 遮罩與編號對應

標籤遮罩是與圖片同大小的單通道 8 位元 PNG。像素的值就是類別的原始編號。

| 層級 | 數值 |
|---|---|
| 遮罩值（檔案、標註資料庫、匯出） | `1`…`254` = 類別編號；`0` = 未標註（忽略）；`255` 保留 |
| 模型輸出索引 | `0`…`C-1` = 類別在類別對照表中的位置（編號由小到大） |
| 模型與 loss 內部 | 忽略、補邊或無效的像素為 `IGNORE_INDEX = 255` |
| 調色盤 | 各類別的 `color`（`#rrggbb` 或 `#rgb`；其他寫法使用備用顏色）；忽略的像素為透明或黑色 |

「背景」是標註者要塗上的一般類別。未標註的像素不是背景；它不計入 loss 與指標。VOC 式的 `255`（"void"，物件邊緣）視同 `0`：匯入時轉為 `0`，訓練與遮罩掃描會忽略它。其他不屬於專案類別的值算作*無效*：會忽略並回報。

遮罩可以是 8 位元灰階、調色盤 PNG（模式 `P`，如 VOC 提供的：調色盤索引就是類別編號）、帶 alpha 的灰階（讀取灰階通道），或數值不超過 255 的 16 位元灰階。彩色 PNG（RGB/RGBA）會被拒絕：它們是預覽圖，不是類別編號。

類別對照表 `[{id, name, color}]` 寫在五個地方：

- 快照的資料集檔案
- 檢查點
- 執行的 `recipe.yaml`
- `segmentation.json`
- pipeline 的 `classes.json`

兩份對照表相遇時，`check_class_map` 都會比較它們：接續訓練、`cvlib eval`、pipeline 節點與預標註；不符時會指出第一個不同的索引。

## 基準模型

`resnet18_seg` 使用 `resnet18_cls` 的 ResNet-18 節點（`stem`、`res2`–`res5`，torchvision 的結構，所以能載入 `resnet18_imagenet_tv` 權重）。它的 `head` 是 `SegHead`，依序：

1. 把 `res2`…`res5` 投影到 `width` 個通道，
2. 由上而下在 stride 4 合併，
3. 預測逐像素 logits，並以雙線性縮放到輸入大小。

recipe 依資料設定 `num_classes`。模型圖在模型編輯器中以任務 `semantic_seg` 開啟；`SegHead` 在元件清單的「頭部」。儲存的模型圖會從分割的基準 recipe 衍生新的 recipe。

## 論文模型：FCN 與 DeepLabV3

| Recipe 與權重 | 網路 | 公開的 mIoU |
|---|---|---|
| `deeplabv3_r50_ade20k` | DeepLabV3 (Chen et al., 2017), ResNet-50 | ADE20K val 42.5 |
| `deeplabv3_r101_voc` | DeepLabV3, ResNet-101 | VOC 2012 測試伺服器 86.2 |
| `fcn_r101_voc` | FCN (Long et al., 2015), ResNet-101 | VOC 2012 測試伺服器 83.6 |

權重來自 GluonCV（Apache-2.0），能完整載入。三者都使用輸出 stride 8 的 ResNet：`res4` 與 `res5` 的 stride 為 1，`dilation` 為 2 與 4。`DeepLabV3Head` 與 `FCNSegHead` 接受可選的第二個輸入（`res4`）；它供輔助 head 使用，訓練時以 `criterion.aux_weight` 加入其 loss。在 VOC 驗證集上得到的數字不是論文的測量方式，所以[跑分表](evaluation-and-benchmarks.md#跑分表)絕不會標示為已驗證。

`eval.scales` 與 `eval.flip` 對多種輸入尺度與鏡像圖片的類別機率取平均，與這些數字的測量方式相同；沒有設定時只評估一次。cvlib 平均的是整張圖片，GluonCV 則是滑動視窗。

```bash
python scripts/seg_dataset.py ade20k ADEChallengeData2016 "$CVLIB_HOME/datasets/ade20k"
python scripts/seg_dataset.py voc VOCdevkit/VOC2012 "$CVLIB_HOME/datasets/voc-seg"
cvlib eval configs/recipes/deeplabv3_r50_ade20k.yaml --weights deeplabv3_r50_ade20k --limit 20
```

## 資料、縮放與 loss

資料集是快照檔案或資料夾：

- **快照檔案：** `{"task": "semantic_seg", "ignore_value": 0, "categories": [...], "images": [{..., "mask_file"}]}`。
- **資料夾**（匯出寫出的形式）：`images/`、`masks/<stem>.png` 與 `classes.json`。

圖片與遮罩一律一起縮放：

- 圖片使用雙線性內插；遮罩使用最近鄰，所以不會出現新的編號。
- `letterbox`（預設）以補邊顏色補圖片、以 `IGNORE_INDEX` 補遮罩。
- 也接受 `stretch`；拒絕 `center_crop` 與 `keep_ratio`。

訓練使用隨機尺度、翻轉與可選的 HSV 擾動（`augment.pipeline: semseg`）。criterion 是 `ignore_index=255` 的 cross-entropy；整批沒有任何有標籤像素時 loss 為零，但計算圖仍保持連接。

## 訓練、指標與 best.pt

模型圖的任務是 `semantic_seg` 時，`cvlib train` 使用 `SegmentationTrainer`。驗證在原圖大小上進行：機率去掉 letterbox 補邊後縮放回去。忽略的像素不計入任何指標。

| 指標 | 定義 |
|---|---|
| `pixel_acc` | 正確的有標籤像素 / 有標籤像素 |
| `mean_acc` | 標準答案中出現的類別的平均像素 recall |
| `mIoU` | IoU = TP / (TP + FP + FN) 的平均，由整個驗證集累積的混淆矩陣計算 |
| `val_loss` | 在網路輸入大小上，對有標籤像素的 cross-entropy |

標準答案中沒有**且**從未被預測的類別沒有 IoU（0/0），不列入平均。沒有出現卻被預測的類別 IoU 為 0，會拉低平均。`per_class[i].present` 說明哪些類別列入計算，實驗頁也在表格旁解釋這個規則。`best.pt` 是 mIoU 最高的 epoch；相同時取驗證 loss 較低的。

工作資料夾另外有：

- `segmentation.json`：指標、各類別 IoU 與準確率、混淆矩陣、兩邊資料的遮罩掃描，以及每張驗證圖片一項。
- `seg_preds/<image_id>.png`：預測的遮罩，最多 `train.seg_samples` 張圖片（預設 200）。

工作資訊會列出存在的報告檔（`artifacts`），實驗頁只要求這些檔案。它顯示：

- val loss、mIoU、像素準確率與各類別 IoU；
- 依 mIoU 排序的驗證樣本，每個可開啟圖片、標準答案、預測與錯誤像素，由 `GET /api/jobs/{id}/segmentation/samples/{index}/{kind}` 產生。

## 標註

任務為 `semantic_seg` 的專案以類別標籤作為類別（編號 1…254，各有顏色）。每張圖片在 `<files_dir>/masks/` 下最多有兩個遮罩：

- `<item_id>.png`：已確認的標籤，尚未標註處為 `0`。
- `<item_id>.pending.png`：模型的預測，只在未標註的像素上。

儲存標籤會清除它覆蓋到的待確認像素。接受會把待確認像素複製到未標註處，拒絕則刪除它們。預標註之後才刪除的類別，其待確認像素在接受時會捨棄。

只要還有遮罩含有已刪除類別的編號，該編號就絕不會給新類別使用，所以舊像素會維持*無效*，而不會變成新類別。

**遮罩編輯器。** 選擇一個類別（1–9）、選取像素的方式，以及要做什麼。封閉的多邊形與智慧選取會先顯示將改變的像素與數量；筆刷在放開滑鼠時生效。每個動作都是一個復原步驟。

| 選取方式 | 操作 |
|---|---|
| 多邊形 (P) | 點選各個角；點第一個點、按兩下或 Enter 封閉 |
| 筆刷 (B) | 拖曳；直徑 1–200 個圖片像素（滑桿、`[` 與 `]`） |
| 智慧選取 (G) | 點選物件或在它周圍拖出框；再點可以加入部分，右鍵或 Alt+點選排除部分 |

| 工具或設定 | 效果 |
|---|---|
| 塗上 (F) | 以所選類別塗上選取範圍 |
| 清除 (E) | 把選取範圍恢復為未標註（忽略） |
| 接受 (A) / 拒絕 (X) | 接受或拒絕選取範圍內的預測 |
| 重疊規則 | *replace* 會蓋過其他類別；*keep* 只填未標註的像素 |
| 不透明度、縮放、切換預測 (H) | 只改變顯示 |
| 復原／重做 | 30 步 |
| 儲存 | 1.5 秒後自動儲存，或 Ctrl+S |
| 快速動作 | 全部接受／全部拒絕、以某個類別填滿未標註處、清空 |

**智慧選取**使用 Segment Anything（[`cvlib/assist/sam.py`](../../../cvlib/assist/sam.py)，ViT-B）。以 `{"points": [[x, y, 1 | 0], …], "box": [x1, y1, x2, y2] | null}`（圖片像素）呼叫 `POST /api/annotate/items/{id}/assist`，會回傳下述格式的 0/1 遮罩與 `X-Score`，也就是模型對自己 IoU 的估計（沒有截斷，所以可能略高於 1）；不會儲存任何東西。「套用」標註這些像素，「留作預測」把它們放進待確認層，之後再審核。圖片只編碼一次（4 核心 CPU 約 6 秒），之後的點選只需幾分之一秒；最近八張圖片保留在記憶體中。官方權重（375 MB）在第一次使用時下載；`cvlib serve --sam-weights <file>` 使用本機檔案，`--sam sam_vit_l | sam_vit_h` 使用較大的模型。使用相同權重時，網路的數值與 Meta 的套件相同。

遮罩以完整解析度、zlib 壓縮傳輸（`GET/PUT /api/annotate/items/{id}/mask?layer=label|pending`）。

**可用數量。** 資料集頁計算處於下列狀態的圖片：

| 狀態 | 意義 |
|---|---|
| 可用 | 已完成，有標籤像素 |
| 全部忽略 | 已完成但沒有標註任何東西；不用於訓練 |
| 部分標註 | 未完成，有標籤像素；快照使用 *include partial* 時，只以已標註的像素訓練 |
| 未標註 | 還沒有標註 |
| 待確認 | 有等待審核的預測 |
| 無效 | 含有不屬於專案類別的值 |

它也顯示各類別的像素數，並提醒沒有任何像素的類別。

**預標註。** `prelabel_segment` 寫出原圖大小的待確認遮罩。規則：

- 已確認的像素絕不改變：預測只寫到未標註的像素，重新執行會取代先前的待確認遮罩。
- 最高機率低於 `conf` 的像素維持未標註。
- `mode` 是 `unlabeled` 或 `all`（all 包含標註中的圖片）。已完成的圖片絕不更動。
- 無法讀取的圖片，以及檔案大小已和加入時的紀錄不同的圖片，會略過並計數（`unreadable`、`size_changed`），而不會中止執行。

**匯入與匯出。** `coco`（只能匯入）把 COCO 檔的輪廓（多邊形或 RLE）塗上：每個物件塗它的類別，小物件蓋在大物件上，其餘為 `background`，缺少這個類別時會新增。只有框的檔案會被拒絕。另一種格式是 `masks`：一個 ZIP，內含 `classes.json`（類別、`ignore_value`、編碼、圖片清單）、`masks/<image name>.png`，以及 `color/` 下的彩色預覽。匯入時檢查：

- 每個 PNG 都必須是與圖片同大小的類別編號遮罩（見上），否則拒絕；
- `255` 視為 `0`；
- `classes.json` 的類別編號必須是 `1`…`254`；
- 類別依名稱對應，所以匯入的編號會換成專案的編號；
- `classes.json` 中沒有的值會被拒絕；
- 寫入任何東西之前會先檢查所有遮罩，所以被拒絕的匯入不會改變任何東西。

## 推論與 pipeline

`cvlib predict <recipe> <image or folder> --weights best.pt --output out/` 寫出：

- `out/masks/*.png`（原始編號、原圖大小；主檔名相同的圖片，例如 `a.jpg` 與 `a.png`，得到 `a.png` 與 `a-2.png`）
- `out/overlay/*`（彩色預覽）
- `out/classes.json`

加上 `--save` 時還會寫出 JSON 摘要。介面的推論頁顯示彩色疊圖與各類別的像素比例。

| 節點 | 輸入 → 輸出 | 說明 |
|---|---|---|
| `segmentation_model`（模型） | `image` → `mask` | `recipe` + `weights`，或 `job`；`conf`（低於它的像素維持 0）；檢查 recipe 的任務與檢查點的類別對照表 |
| `mask_output`（輸出） | `mask`, `image` → 檔案 | `masks/<stem>.png`、`overlay/<stem>.jpg`、可選的彩色遮罩、`masks/classes.json`（`ignore_value: 0`）；`alpha` |

範本 `segment-images`（圖片 → 分割模型 → 遮罩輸出）可在 pipeline 編輯器中開啟。執行的結果頁顯示每張圖片的疊圖、彩色與編號檢視，以及類別對照表。

## 使用方式

```bash
python scripts/make_synthetic_seg.py $CVLIB_HOME/datasets/synthetic_seg
cvlib train configs/recipes/resnet18_seg_synthetic_smoke.yaml
cvlib eval configs/recipes/resnet18_seg_synthetic_smoke.yaml --weights runs/<run>/best.pt --save
cvlib predict runs/<run>/recipe.yaml images/ --weights runs/<run>/best.pt --output seg_out/
cvlib annotate new shapes --task semantic_seg --labels background square disc
cvlib annotate import 1 instances.json --format coco   # 輪廓變成類別遮罩
cvlib annotate import 1 masks.zip --format masks   # 以及：cvlib annotate export 1 out.zip --format masks
cvlib pipeline template segment-images -o seg.yaml --images images/ --recipe runs/<run>/recipe.yaml \
  --weights runs/<run>/best.pt
cvlib pipeline run seg.yaml
```

## 測試

- [`tests/test_semantic_seg.py`](../../../tests/test_semantic_seg.py)：手算的 IoU／mIoU、編號對應、忽略、縮放與補邊、全部忽略的批次、指令。
- [`tests/test_semseg_annotate.py`](../../../tests/test_semseg_annotate.py)：儲存、可用數量、快照、匯入匯出往返、重複預標註。
- [`tests/test_semseg_api.py`](../../../tests/test_semseg_api.py)：完整的伺服器流程。
- [`tests/test_pipeline_semseg.py`](../../../tests/test_pipeline_semseg.py)。
- 網頁：`web/src/lib/semseg.test.ts`、`web/src/components/SegmentationReport.test.tsx`、`web/src/pages/MaskAnnotate.test.tsx`。

## 相關文件

[模型圖與任務](model-graph.md) · [資料與訓練](data-and-training.md) · [標註](annotation.md) · [Pipeline](pipelines.md) · [影像分類](classification.md) · [決策 D14–D15](../design/decisions.md)
