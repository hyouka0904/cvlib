# 關鍵點估計

2D 關鍵點估計，top-down。一個實例是一個框加上一組固定順序、有名稱的點（骨架）。模型依框裁切每個實例，並為每個點預測一張熱圖。點透過裁切的反變換精確對回原圖。

關鍵點與其他任務使用相同的模型圖、recipe、訓練器、排程器、標註工具與 pipeline，另外加上：
- 每個階段都會檢查的骨架；
- 逐點的可見性，以及對預測逐點審核；
- PCK／OKS 報告與逐圖的錯誤檢視；
- 偵測 → 裁切 → 關鍵點的 pipeline。

## 用途與範圍

- **骨架。** 每個專案定義一個骨架，從範本（人體 COCO-17、簡單的 5 點）或從頭開始。骨架有固定順序的名稱、顯示用的連線、左右翻轉配對，以及可選的 OKS sigma。
- **標註。** 在介面中，每張圖片可標註多個實例。對每個實例：
  - 畫出它的框；
  - 放置並拖曳它的點；
  - 把每個點標為可見、被遮住或未標註。
- **交換。** 匯入與匯出 COCO keypoints。匯入時檢查點數、順序與骨架。
- **訓練。** 訓練輕量的 CPU 基準模型（ResNet-18 + 熱圖 head）。水平翻轉會交換左右的點。
- **評估。** 以明確的正規化與門檻計算 PCK，包含整體與各關鍵點，可用標準答案的框或偵測到的框。骨架有設定 sigma 時才回報 OKS AP。
- **預標註。** 在你畫好的框中填入*待確認*的點，再逐點接受、拒絕或修正。重新執行會保留你審核過的一切。
- **Pipeline。** `detect-keypoints` 範本使用權重分開的偵測模型與關鍵點模型。它寫出骨架疊圖與 JSON，保留每個偵測，點以原圖像素表示。
- **影片。** 依影格與 Track ID 標註或修正關鍵點，從骨架追蹤的結果開始（[見下](#影片)）。
- **狀態。** 每個專案一個骨架（一個類別）。**尚未實作：**
  - bottom-up（多人、不需要框）模型；
  - 一個專案中有多個使用不同骨架的類別。

  由 2D 點得到空間位置：[3D 人體姿態](pose-3d.md)。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/data/keypoints.py`](../../../cvlib/data/keypoints.py) | `Skeleton` 與範本、`compare_skeletons`、裁切幾何（`crop_region`、`crop_matrix`、`invert_affine`、`warp_crop`）、熱圖目標與解碼、`KeypointDataset`、`KptTransform`、PCK／OKS 指標 |
| [`cvlib/modules/keypoint.py`](../../../cvlib/modules/keypoint.py) | `KeypointHead`：FPN 到 stride 4（可選額外上取樣），每個關鍵點一張熱圖；`DeconvKeypointHead`：官方人體權重使用的 SimpleBaseline head（C5 上三層反卷積） |
| [`cvlib/detectors/keypoint.py`](../../../cvlib/detectors/keypoint.py) | `KeypointCriterion`（逐點加權的 MSE）、`KeypointPostprocess` |
| [`cvlib/engine/keypoint.py`](../../../cvlib/engine/keypoint.py) | `KeypointTrainer`、`evaluate_keypoints`、`keypoint_report`（`keypoints.json`）、`match_detections` |
| [`cvlib/engine/predictor.py`](../../../cvlib/engine/predictor.py) | `KeypointPredictor`：輸入框，輸出原圖像素的點；骨架與裁切設定來自檢查點 |
| [`cvlib/annotate/keypoints.py`](../../../cvlib/annotate/keypoints.py) | `Keypoints`、`KeypointStore`：實例驗證、可用數量、COCO keypoints 匯出／匯入、快照、逐點審核 |
| [`cvlib/annotate/posevideo.py`](../../../cvlib/annotate/posevideo.py) | `PoseVideoStore`：影片中被追蹤物件的關鍵點，骨架軌跡的匯入與匯出 |
| [`cvlib/annotate/prelabel.py`](../../../cvlib/annotate/prelabel.py) | `prelabel_keypoints` |
| [`cvlib/pipeline/kpt_nodes.py`](../../../cvlib/pipeline/kpt_nodes.py)、[`types.py`](../../../cvlib/pipeline/types.py) | 節點 `keypoint_model`、值 `KeypointResult` |
| [`configs/models/resnet18_kpt.yaml`](../../../configs/models/resnet18_kpt.yaml) | 基準模型圖 |
| [`simplepose_r18.yaml`](../../../configs/models/simplepose_r18.yaml)、[`simplepose_r50.yaml`](../../../configs/models/simplepose_r50.yaml)，recipe [`simplepose_r18_coco.yaml`](../../../configs/recipes/simplepose_r18_coco.yaml)、[`simplepose_r50_coco.yaml`](../../../configs/recipes/simplepose_r50_coco.yaml) | 使用官方權重的人體關鍵點（COCO-17） |
| [`configs/recipes/resnet18_kpt.yaml`](../../../configs/recipes/resnet18_kpt.yaml)、[`resnet18_kpt_synthetic_smoke.yaml`](../../../configs/recipes/resnet18_kpt_synthetic_smoke.yaml) | 以 ImageNet 初始化的 recipe（256×192）與 CPU 試跑 recipe（64×64） |
| [`scripts/make_synthetic_kpt.py`](../../../scripts/make_synthetic_kpt.py) | 可重現的資料集（kite5 骨架）：每張圖 1–3 個實例、左右顏色不對稱、遮擋物、超出圖片的點、非正方形圖片 |
| [`web/src/pages/KeypointAnnotate.tsx`](../../../web/src/pages/KeypointAnnotate.tsx)、[`web/src/lib/keypoints.ts`](../../../web/src/lib/keypoints.ts) | 關鍵點編輯器；逐點編輯與審核規則 |
| [`web/src/components/KeypointVideo.tsx`](../../../web/src/components/KeypointVideo.tsx) | 影片編輯器的影格列與軌跡面板 |
| [`web/src/components/SkeletonEditor.tsx`](../../../web/src/components/SkeletonEditor.tsx) | 骨架編輯器（範本、順序、連線、翻轉配對、sigma） |
| [`web/src/components/KeypointReport.tsx`](../../../web/src/components/KeypointReport.tsx)、[`KeypointOverlay.tsx`](../../../web/src/components/KeypointOverlay.tsx) | 實驗報告與錯誤檢視；推論的骨架疊圖 |

## 骨架與標籤格式

骨架保存在兩個地方：專案（唯一標籤的 `skeleton`），以及每個快照與匯出的 COCO 類別。關鍵點的**順序就是標籤格式**：第 `#k` 點是每個實例的第 `k` 組 `[x, y, v]`。

```json
{"id": 1, "name": "kite", "keypoints": ["top", "left", "right", "bottom", "centre"],
 "skeleton": [[1, 2], [1, 3], [2, 4], [3, 4], [1, 5], [5, 4]],
 "flip_pairs": [[2, 3]], "sigmas": null}
```

- 檔案中的 `skeleton`（連線）與 `flip_pairs` 從 1 起算，與 COCO 相同。記憶體與專案中從 0 起算。
- `flip_pairs` 是 cvlib 增加的。沒有它時依名稱找出翻轉配對（`left_*`／`right_*`、`l_`／`r_`、`*_left`／`*_right`）。
- `sigmas` 是各關鍵點的 OKS 常數，依骨架順序排列，可以省略。沒有它就不回報 OKS AP；不會自行猜測。唯一的例外：沒有 `sigmas` 鍵、名稱與順序和 COCO 的 17 個完全相同的類別，會使用 COCO 公布的數值，因為 COCO 自己的檔案不含它們。

**座標。** 所有框與點都是原圖的連續像素座標：
- `(0, 0)` 是左上角像素的左上角，所以像素 `(i, j)` 的中心是 `(i + 0.5, j + 0.5)`；
- 框 `[x, y, w, h]` 涵蓋 `x ≤ X < x + w`。

點可以在圖片之外（保留座標）。

**可見性**（COCO `v`）：

| v | 意義 | 訓練與指標 |
|---|---|---|
| 0 | 未標註（沒有座標，存為 `0, 0, 0`） | 忽略 |
| 1 | 已標註但被遮住：位置已知或估計得出 | 預設與 `2` 相同；`keypoints.use_occluded: false` 時全部忽略（loss、PCK、OKS） |
| 2 | 已標註、可見 | 使用 |

報告另有 `PCK_visible`（只計可見的點）。

**標註實例。** 在標註資料庫中，實例是 `shape_type: "keypoints"`，以框為幾何，並有這些屬性：
- `keypoints`：平面清單 `[x, y, v] × K`；
- `kp_state`：每個點一個狀態；
- `kp_conf`：模型對每個點的信心（人放置的點為 `null`）。

點的狀態：

| `kp_state` | 意義 | 用於訓練 | 重新預標註 |
|---|---|---|---|
| `""` | 已確認（畫的、匯入的或接受的） | 是 | 保留 |
| `"manual"` | 人移動或修改過的預測 | 是 | 保留 |
| `"pending"` | 待審核的預測 | 否 | 取代 |
| `"rejected"` | 被拒絕的預測（沒有座標） | 否 | 保持空白 |

信心絕不改變可見性：預測的點為 `v = 2`，信心分開保存。

**修改骨架。** 專案還沒有實例時可以任意修改。之後只允許：
- 就地重新命名點；
- 在最後加入點（既有實例的該點為 `v = 0`）；
- 修改連線、翻轉配對與 sigma。

移動或刪除點會打亂已保存的標籤。伺服器會拒絕並指出改變，例如 `'left' would move from #1 to #2`。

**相容性。** `compare_skeletons` 把資料集、recipe、檢查點或預標註模型和預期的骨架比較。下列錯誤會中止執行：
- 點數不同；
- 缺少名稱（`lacks 'centre'`）；
- 順序不同（`another order (left is #1 vs #2)`）；
- 翻轉配對不同。

連線不同只是警告。相同的檢查在這些時候執行：
- 訓練開始時；
- 為 `eval`、`predict` 或預標註載入檢查點時；
- pipeline 檢查時。

## 基準模型

`resnet18_kpt` 是 ResNet-18 骨幹加上 `KeypointHead`。這個 head：
- 在 C3–C5 上執行 FPN；
- 輸出 stride 4、每個關鍵點一個通道的特徵圖；
- 可以再加 2 倍上取樣（`upsample`）。

loss 是對高斯熱圖的逐點 MSE，以該點的可見性權重加權，再乘上 `loss_weight`（1000）。

| Recipe | 輸入（寬×高） | 初始化 | Epoch | 用途 |
|---|---|---|---|---|
| `resnet18_kpt` | 192×256 | ImageNet（`resnet18_imagenet_tv`） | 140 | 真實資料（人體姿態） |
| `resnet18_kpt_synthetic_smoke` | 64×64 | 從頭 | 10 | 在合成風箏上的 CPU 試跑 |

在模型編輯器中，模型圖宣告 `task: keypoint`。`num_keypoints` 由資料集的骨架設定；head 不是 `KeypointHead` 或 `DeconvKeypointHead` 的模型圖不能用於這個任務。

## 使用官方權重的人體關鍵點

`simplepose_r18_coco` 與 `simplepose_r50_coco` 是 GluonCV 在 COCO keypoints 上訓練的 SimpleBaseline 網路 (Xiao et al., 2018)。它們不需要訓練就能使用：`--weights simplepose_r18_coco` 會下載並轉換檔案。

| | `simplepose_r18_coco` | `simplepose_r50_coco` |
|---|---|---|
| 發布的檔案 | `simple_pose_resnet18_v1b-f63d42ac.zip` | `simple_pose_resnet50_v1b-e2c7b1ad.zip` |
| 轉換的張量（沒有缺少，也沒有剩餘） | 117 | 282 |
| OKS AP / 圖片數，標準答案的框，沒有翻轉測試 | 0.637 / 300 | 0.680 / 180 |

AP 來自 COCO val2017 含人圖片的隨機子集（種子 0；未用於測量下述位移的圖片）。它們用來檢查轉換，不是基準數字。兩者的 AP50 約為 0.90。

- **發布者與授權。** GluonCV model zoo（Apache-2.0）。網址與 SHA-256 在 [`cvlib/weights/download.py`](../../../cvlib/weights/download.py)。
- **輸入。** 人物框放大 1.25 倍的 192×256（寬×高）RGB 裁切，縮放到 [0, 1]，使用 ImageNet 的平均與標準差。
- **輸出。** 17 張 stride 4 的熱圖 → 原圖像素的點。分數是熱圖的峰值。
- **骨架。** COCO-17，依 COCO 的順序，名稱寫在 recipe 中：鼻子、眼睛、耳朵、肩膀、手肘、手腕、髖部、膝蓋、腳踝，一律先左後右。*左*是人自己的左邊，面向鏡頭時在圖片右側。在 COCO 上（ResNet-18），5211 組左右點在正確的一側，288 組相反。
- **位移。** GluonCV 把熱圖格子放在與 cvlib 不同的網格點上。用 cvlib 的規則解碼時，點偏右、偏下 2.75 個輸入像素（誤差中位數），兩個模型與兩個軸都相同。`postprocess.shift: -2.75`（輸入像素）把它們移回來。在未用於測量它的圖片上，AP 從 0.552 提高到 0.637（ResNet-18），從 0.589 提高到 0.680（ResNet-50）。訓練目標則往反方向移動，所以微調會保持相同慣例，檢查點也把這個值保存在 `keypoint_config`。

```bash
cvlib predict configs/recipes/simplepose_r18_coco.yaml photo.jpg --weights simplepose_r18_coco \
    --det-recipe configs/recipes/yolox_s_coco.yaml --det-weights yolox_s --kpt-conf 0.2
cvlib eval configs/recipes/simplepose_r18_coco.yaml --weights simplepose_r18_coco   # 需要 COCO val2017
```

公開的 AP 是 68.4（ResNet-18）與 72.2（ResNet-50），以偵測到的框與翻轉測試測量：`--protocol coco`，見[評估與基準](evaluation-and-benchmarks.md#論文的關鍵點評估方式)。

在 pipeline 中，請在「關鍵點模型」節點選擇 recipe 與權重。YOLOX 會找出 80 個類別，所以請把偵測模型的 `classes` 設為 `[0]`（人）；檢查會提醒你。

## 裁切、增強與解碼

- **裁切。** 實例框以中心放大 `keypoints.padding`（1.25）倍，再加寬或加高到輸入的長寬比（絕不壓扁）。一個仿射矩陣 `M` 把圖片對應到輸入。它包含訓練的旋轉、縮放、位移與水平翻轉（`x → W − x`）。圖片以外的部分（位於或超出邊緣的框、補邊）以平均顏色填滿。
- **翻轉。** 水平翻轉也會交換每組翻轉配對的座標與目標，所以翻轉後 `left_*` 仍在圖片的左側。
- **目標。** 熱圖第 `u` 格的中心在輸入像素 `(u + 0.5) · stride`。每個有標籤的點得到 `keypoints.sigma` 格的高斯。落在裁切之外的點權重為 0。
- **解碼。** 解碼器取 argmax，往較高的鄰居移動四分之一格，加上 `postprocess.shift`（輸入像素，預設 0），再以 `M⁻¹` 把點對回原圖。信心是截斷到 [0, 1] 的峰值。
- **設定隨模型走。** 檢查點保存 `skeleton` 與 `keypoint_config`（輸入大小、邊界、sigma、`use_occluded`、熱圖 stride、`shift`）。預測器、預標註與 pipeline 都使用它們，絕不猜測。

增強的鍵（`augment.pipeline: keypoint`）：

| 鍵 | 意義 |
|---|---|
| `scale` | `[min, max]`，裁切範圍的隨機縮放 |
| `rot` | 最大旋轉角度 |
| `rot_prob` | 旋轉的機率 |
| `shift` | 中心的最大位移，以範圍大小的比例表示 |
| `hflip` | 水平翻轉的機率（會交換左右） |
| `hsv` | 顏色擾動（`true`／`false`） |

## 訓練、指標與 best.pt

`cvlib train <recipe>`（或介面的「拿來訓練」）使用 `KeypointTrainer`。它的迴圈與分類器相同（AMP、EMA、梯度累積、接續、DDP），只是以裁切的目標取代標籤。

**指標**（在 `keypoints.json` 與 `metrics.jsonl`）：

| 指標 | 定義 |
|---|---|
| `PCK` / `PCK@t` | 計入的點中，誤差 ≤ `t × max(w, h)` 的比例，w、h 為**標準答案**的框；`t = eval.pck_thr`（預設 0.1），另有 0.05 與 0.2 |
| `PCK_visible` | 只計 `v = 2` 的點的 PCK |
| `mean_error_px`, `NME` | 平均像素誤差；平均誤差除以正規化長度 |
| `OKS_AP`, `OKS_AP50`, `OKS_AP75` | COCO OKS AP（pycocotools），使用骨架的 sigma 與標準答案的框面積；**只在設定 sigma 時才有** |
| `val_loss` | 驗證的熱圖 loss |

- **計入的點。** `v = 2` 的點，`use_occluded` 為真時加上 `v = 1`。`v = 0` 的點絕不計入。
- **各關鍵點的數值。** 報告給出每個關鍵點的 PCK 與平均誤差，以及計入的點數。
- **漏失。** 框來自偵測模型時，沒有對應偵測的標準答案，其所有點都算錯。
- **`best.pt`。** 在 `eval.pck_thr` 上 PCK 最高的 epoch；相同時取 `val_loss` 較低的。
- **框的來源。** 報告的 `box_source` 為 `"gt"`（只看關鍵點模型）或 `"detections"`。後者由 `cvlib eval --det-boxes results.json --iou 0.5` 產生：把每個標準答案配給 IoU ≥ 0.5、分數最高且尚未使用的偵測，並在 `detections` 記錄檔案、IoU 與配對數。
- **OKS 的來源。** 報告的 `oks` 區塊把 sigma *連同*關鍵點順序一起保存。
- **手算過的測試。** 指標測試核對手算的答案：計入與忽略被遮住的點時的 PCK、漏失、精確的 OKS 值，以及手工案例的 OKS AP。

實驗頁顯示：
- 指標方塊；
- 以文字說明的規則（門檻、正規化、計入的點、框的來源、漏失如何計算、best.pt 的規則、OKS 或沒有它的原因）；
- 各關鍵點的 PCK 與誤差；
- 驗證圖片，最差的在前。

開啟圖片會畫出標準答案（空心，被遮住時為虛線）與預測（實心），並從每個標準答案的點連線到它的預測：超出容許範圍為紅色，範圍內為白色。表格給出每個點的誤差、信心與是否計入。

## 標註

**建立專案。** 在新增專案中選擇「關鍵點估計」，為類別命名（每個專案一個），並在骨架編輯器中建立骨架：
- 從範本開始；
- 依順序每行列出一個名稱；
- 以名稱或編號加入連線與翻轉配對（「依名稱找出」會填入左右配對）；
- 可選擇加上 sigma。

從指令列：`cvlib annotate new kites --task keypoint --labels kite --skeleton kite5`（或骨架的 JSON 檔）。

**編輯器。**
- 「框」模式 (B)：拖曳畫出實例框；拖曳框或角來修正。
- 「點」模式 (P)：每次點選放置標示中的點，並移到下一個空的點。
  - 點可以拖曳。
  - 側面板列出每個點的可見性（「見」／「遮」／—）、狀態與信心。
  - 按鍵：V 切換可見／被遮住，Delete 移除點，↑/↓ 切換作用中的點，Tab 移到下一個實例。
- 待確認的點以虛線畫出並附信心。
  - ✓ 或 A 接受一個點；✗ 或 X 拒絕它。
  - 移動或切換待確認的點會使它成為 `manual`。
  - 全部接受／全部拒絕作用於整張圖片。
- 編輯會自動儲存。圖片在有第一個實例時標為「標註中」，按 Enter 標為「完成」。

**可用數量**（資料集頁，排程前也會顯示）。它列出：
- 有多少實例會進入快照；
- 每個被排除的實例，依原因分類並附可開啟的例子：沒有框、只有框（沒有確認的點）、只有待確認的點、點數錯誤、類別已移除；
- 未標為完成的圖片，以及影片（使用其有標籤的影格）；
- 仍在等待的待確認點；
- 各關鍵點的點數（可見／被遮住／未標註），並指出從未標註的關鍵點。

**快照與匯入／匯出。**
- 快照寫出帶有骨架類別的 COCO keypoints（`train.json`、`val.json`）。只收已確認的點（包含 `manual`）。
- 匯出（COCO）寫出 `<category>_keypoints.json`（COCO 的命名方式，例如 `person_keypoints.json`）。
- 匯入（COCO keypoints）會拒絕類別與專案骨架不符的檔案，並指出確切差異。匯入的點為已確認，圖片標為完成。
- 關鍵點專案不接受 YOLO、VOC 與 MOT 格式。
- 含影片的資料集匯出為 zip：COCO 檔與它的影格，命名為 `<video name>/<frame>.jpg`；標註帶有 `track_id`。匯入時能再找到這些影格。快照中同一部影片的所有影格都在同一邊。

**預標註。** 預標 → 一個訓練好的關鍵點工作。
- 模型的骨架必須與專案相符。
- 對每個已畫好的實例框，模型預測各點。它們成為 `pending`（`v = 2`，信心在 `kp_conf`）。
- 低於信心門檻的點維持未標註。
- 只寫入空的（未標註且未被拒絕）或仍待確認的點。已確認、手動與被拒絕的點會保留，所以重新執行絕不會抹掉審核結果。
- 模式：`unlabeled`（沒有任何確認點的未完成圖片）與 `all`（也包含有部分確認點的）。不提供錯誤分析。
- 影片中，每個有實例框的影格都會填入。

### 影片

影片中每個物件每個影格有一個實例，附 Track ID。不做內插：沒有實例的影格就是沒有標註。

1. 在骨架追蹤執行的頁面選擇「送到標註」→「包含關鍵點」，再選一個骨架相同的關鍵點專案（或新建）。每個影格的點都成為待審核的預測。指令：`cvlib annotate import <dataset> poses.jsonl --format pose [--conf 0.2]`；API：`POST /api/annotate/datasets/{id}/poses`，內容為 `{"job_id": 7, "node": null, "sequences": null, "conf": 0.2}`。
2. 編輯器的操作與圖片相同，逐格進行（`/annotate/<item>?frame=120`）。影片下方的長條標出有標籤的影格。`,` `.` 移動一格並保留所選的軌跡與點，`N` 跳到下一個要審核的影格，`C` 從上一個有標籤的影格複製目前影格缺少的軌跡（作為待檢查的預測）。
3. 軌跡面板可以改變 Track ID，範圍是這個影格、從這裡開始，或整部影片。在該範圍已使用新編號的軌跡會得到舊編號，所以一個步驟就能修復 ID 互換，也能接起從未同時出現的兩條軌跡。
4. 再次送出軌跡（例如用另一個模型執行之後）會在每個影格以框的 IoU（0.5 以上）配對新舊實例。已確認、修正與拒絕的點、你改過的框、Track ID 與刪除都會保留；沒有人動過的預測則跟隨新的執行。標為完成的影片不會更動。
5. 以「骨架軌跡」匯出（`cvlib annotate export <dataset> out.zip --format pose [--all] [--pending]`）：zip 內有 `poses.jsonl` 與 `poses.meta.json`，格式與骨架追蹤的執行相同（[欄位](video-pose-tracking.md#輸出posesjsonl)）。已確認的點分數為 1，待確認的（使用 `--pending` 時）為模型的分數，未標註的為 0。`cvlib pipeline template recognize-actions --poses poses.jsonl …` 可以讀取它。

## 推論與 pipeline

- **指令。** `cvlib predict <recipe> --weights best.pt image.jpg` 在下列框中估計點：
  - `--boxes` 指定的框（COCO 檔、結果清單或 `{file: [[x, y, w, h], ...]}`）；
  - 或偵測模型找到的框（`--det-recipe`、`--det-weights`）。

  `--kpt-conf` 在繪圖中隱藏信心低的點。影片會被拒絕：請使用 `track-keypoints` pipeline。
- **介面的推論頁。** 可以用 JSON 提供實例框。沒有框時整張圖片是一個實例，結果會說明這一點。它顯示骨架疊圖，以及每個點的原圖像素座標與信心。
- **Pipeline 範本 `detect-keypoints`：**

  ```text
  images → detector → crop → keypoints → visualization → image output
                                       └→ JSON output (keypoints.jsonl)
  ```

  偵測模型與關鍵點模型各有自己的 recipe 與權重，或一個訓練工作。

  `keypoint_model` 在每個偵測**未裁到圖內**的框中估計點，所以部分超出圖片的框也能正確對回。JSON 每個影格一筆，含 `width`、`height`、`skeleton`（名稱）、`skeleton_edges` 與 `keypoints`：依偵測順序列出**每個**偵測，包含：
  - `index`、`det_box`（`[x1, y1, x2, y2]`）、`det_label`、`det_name`、`det_score`；
  - `box`（裁切使用的 `[x, y, w, h]`）；
  - `keypoints`（`[{name, x, y, score}]`，原圖像素）；
  - `score`（各點信心的平均）；
  - 沒有有效裁切的偵測則是 `skip_reason`。

  沒有偵測的影格寫出空清單。執行的來源紀錄包含兩個模型、骨架與裁切設定。Pipeline 結果頁列出每張圖片的偵測與其點，並把每一列連到疊圖上的框。

  從指令列：

  ```bash
  cvlib pipeline template detect-keypoints --images DIR --recipe DET.yaml --weights det.pt \
      --keypoint-recipe KPT.yaml --keypoint-weights kpt.pt -o kites.yaml
  ```

## 使用方式

```bash
python scripts/make_synthetic_kpt.py $CVLIB_HOME/datasets/synthetic_kpt
cvlib train configs/recipes/resnet18_kpt_synthetic_smoke.yaml --set schedule.epochs=15
cvlib eval configs/recipes/resnet18_kpt_synthetic_smoke.yaml --weights runs/<run>/best.pt
cvlib eval configs/recipes/resnet18_kpt_synthetic_smoke.yaml --weights runs/<run>/best.pt --det-boxes dets.json
cvlib predict configs/recipes/resnet18_kpt_synthetic_smoke.yaml --weights runs/<run>/best.pt img.png --boxes boxes.json
```

在合成資料集上（120 張訓練圖片），15 個 epoch 在 CPU 上約需 30 秒，PCK@0.1 約為 0.92。

## 測試

| 檔案 | 涵蓋 |
|---|---|
| `tests/test_keypoint.py` | 骨架驗證與差異；裁切與反變換往返（非正方形、圖片之外、補邊）；交換左右的翻轉；熱圖編碼與解碼；可見性規則；手算的 PCK、OKS 與 OKS AP；偵測配對；在合成資料集上訓練、評估與預測 |
| `tests/test_simplepose.py` | 官方人體權重：MXNet 讀取器（拒絕損壞的檔案）、轉換後的網路等於參考網路、目標與解碼之間位移互相抵銷、一般的 COCO 類別、pipeline 檢查 |
| `tests/test_keypoint_annotate.py` | 關鍵點專案、修改骨架、COCO keypoints 匯入／匯出、可用數量、快照、重新預標註時保留審核過的點 |
| `tests/test_pipeline_keypoint.py` | `keypoint_model` 節點：多個框、略過與超出圖片的框、沒有偵測的影格、JSON 紀錄 |
| `tests/test_keypoint_api.py` | 伺服器端到端：專案、標籤、快照、訓練工作、報告、樣本圖片 |
| `web/src/lib/keypoints.test.ts`, `web/src/components/KeypointReport.test.tsx` | 編輯與審核規則、骨架檢查；報告、檢視、pipeline JSON |

## 相關文件

- [video-pose-tracking.md](video-pose-tracking.md)（影片中各軌跡的關鍵點）、[annotation.md](annotation.md)、[pipelines.md](pipelines.md)、[model-graph.md](model-graph.md)、[server-and-gui.md](server-and-gui.md)
- [../design/decisions.md](../design/decisions.md)：為什麼採用 top-down、座標慣例，以及 PCK 的正規化
