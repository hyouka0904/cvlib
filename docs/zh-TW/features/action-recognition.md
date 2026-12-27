# 骨架動作辨識

每個被追蹤的物件在做什麼動作，以及何時做。輸入是[影片骨架追蹤](video-pose-tracking.md)的關鍵點序列；一個小型時序網路對單一軌跡的滑動視窗分類，再把視窗接成時間區段。模型不會讀取影片本身。

## 用途與範圍

- **用途。**
  - 找出影片中每個人、動物或物件何時做出一組已知動作之一。
  - 區分姿態相同但順序不同的動作（坐下／站起、左／右）。
  - 匯出每個 ID 的動作區段，供計數、計時或檢視。
- **第一版：**
  - 在追蹤頁標註軌跡的時間區段；
  - 依來源影片切分的快照；
  - 能在 CPU 上訓練、可在模型編輯器中修改的時序 CNN；
  - 分錯的視窗能在影片中開啟的報告；
  - 對已完成的骨架追蹤工作做離線辨識，結果依軌跡顯示在影片上並存成檔案。
- **尚未實作：** 即時推論、同時多個標籤。由像素辨識動作：[影片分類](video-classification.md)；兩人的動作：[互動](interaction.md)。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/data/action.py`](../../../cvlib/data/action.py) | `SequenceConfig`、`track_windows`（訓練與推論共用）、`ActionDataset`、增強、相容性檢查 |
| [`cvlib/modules/temporal.py`](../../../cvlib/modules/temporal.py) | 模型圖元件 `SkeletonEmbed` 與 `TemporalConv` |
| [`cvlib/engine/action.py`](../../../cvlib/engine/action.py) | `ActionTrainer`、`evaluate_actions`、報告 |
| [`cvlib/annotate/actions.py`](../../../cvlib/annotate/actions.py) | 動作專案的區段、來源、錄影、可用數量與快照 |
| [`cvlib/annotate/action_people.py`](../../../cvlib/annotate/action_people.py) | 影片的分配、第二份意見與定案（[多人標註](annotation.md#多人標註)） |
| [`cvlib/pipeline/action_nodes.py`](../../../cvlib/pipeline/action_nodes.py) | `pose_input`, `action_model`, `action_output`, `merge_windows`, `read_actions` |
| [`cvlib/pipeline/person_nodes.py`](../../../cvlib/pipeline/person_nodes.py) | [由像素辨識動作](video-classification.md)與[兩人互動](interaction.md)的節點，使用相同的專案與結果 |
| [`cvlib/pipeline/action_eval.py`](../../../cvlib/pipeline/action_eval.py)、[`scripts/real_action.py`](../../../scripts/real_action.py) | 以人為單位的標籤做端到端計分；真實影片的檢查 |
| [`cvlib/pipeline/pose.py`](../../../cvlib/pipeline/pose.py) | `job_poses`、`run_poses`、`open_poses`：已完成執行的骨架軌跡 |
| [`cvlib/tracking/synthetic_action.py`](../../../cvlib/tracking/synthetic_action.py)、[`scripts/make_synthetic_action.py`](../../../scripts/make_synthetic_action.py) | 固定種子的合成資料 |
| [`configs/models/pose_tcn.yaml`](../../../configs/models/pose_tcn.yaml)、[`configs/recipes/pose_tcn_action.yaml`](../../../configs/recipes/pose_tcn_action.yaml)、[`…_synthetic_smoke.yaml`](../../../configs/recipes/pose_tcn_action_synthetic_smoke.yaml) | 模型圖與 recipe |
| [`ActionPanels.tsx`](../../../web/src/components/ActionPanels.tsx)、[`ActionDataset.tsx`](../../../web/src/pages/ActionDataset.tsx)、[`lib/actions.ts`](../../../web/src/lib/actions.ts) | 介面 |

## 流程

```text
track-keypoints 工作（poses.jsonl） ─→ 標註區段 ─→ 快照（依影片切分） ─→ 訓練 ─→ classification.json
                │                                                                     │
                └────────→ pose_input → action_model (best.pt) → action_output ←──────┘
                                                   actions.jsonl / .csv / .meta.json
```

在圖形介面中：

1. **追蹤。** 對每部影片執行 `track-keypoints` pipeline。
2. **標註。** 資料與標註 →「新增專案」→「動作辨識」，填入類別名稱。資料集頁列出已完成骨架工作的影片。開啟一部，選取軌跡，設定開始與結束影格（或取目前影格），選擇類別並加入區段。追蹤頁也可以建立資料集。
3. **修改模型**（可選）。模型編輯器 → `pose_tcn` → 修改引數 → 儲存 → 訓練，會衍生出 recipe。
4. **訓練。** 資料集頁 →「拿來訓練」。佇列與實驗頁和其他任務相同。
5. **檢視。** 實驗頁列出分錯的視窗。「在影片中查看」會在追蹤頁開啟該視窗的軌跡與影格。
6. **辨識。** 開啟另一部影片的追蹤頁 →「辨識動作」→ 選擇訓練好的模型。工作完成後，頁面顯示所選軌跡在目前影格的動作、時間範圍與分數，並在影片上標示每條軌跡。

## 區段與標籤

- **影格**是來源影片中從 0 起算的影格，與 `poses.jsonl` 相同。`start_frame` 與 `end_frame` **都屬於**該區段：10 到 19 是 10 格，以秒表示則是 `[10 / fps, 20 / fps)`。
- **同一條軌跡不可重疊。** 區段可以相接（19 之後接 20）。重疊的會被拒絕，訊息會指出擋住的區段。不同軌跡互不影響。
- 區段必須在軌跡的第一與最後一格之間。沒有標籤的影格不用於訓練；它們不是「背景」類別。
- **來源**是一個骨架工作中的一部影片。資料集保存其骨架檔案的 SHA-256。工作的結果改變時，Track ID 可能代表別的物件：來源會標為「已變更」，不接受新標籤並擋住快照，直到你檢查過標籤並接受新結果，或移除該來源。有標籤的軌跡或影格範圍不在新結果中時，會拒絕接受。
- 短於 1.6 秒（內建骨架模型一次看的時間）的區段會有警告（`short`）：它可能產生不了視窗。
- 一個資料集的所有來源必須使用相同的骨架（名稱與順序）。

## 快照與切分

快照包含 `train.json`、`val.json`，有測試比例時另有 `test.json`（至少需要三段錄影），以及每條有標籤的軌跡的副本（`poses/<source>.json`），所以骨架工作即使被刪除或重做，訓練工作讀到的資料仍然相同。

```json
{"task": "action", "info": {"description": "kite actions", "frames": "0-based; start_frame and end_frame both belong to the segment"},
 "skeleton": {"name": "kite", "keypoints": ["top", "left", "right", "bottom", "centre"], "edges": [[0, 1], [0, 2]]},
 "categories": [{"id": 1, "name": "left_to_right"}, {"id": 2, "name": "right_to_left"}],
 "sources": [{"id": 3, "job": 12, "node": "json", "sequence": "clip", "video": "/videos/clip.mp4", "video_sha256": "…",
              "poses_sha256": "…", "group": "9f2c…", "fps": 15.0, "frames": 90, "step": 1, "poses": "poses/00003.json"}],
 "segments": [{"id": 7, "source": 3, "track_id": 2, "start_frame": 4, "end_frame": 39, "category_id": 2}]}
```

- **分組。** 影片內容相同（SHA-256）、路徑相同或「組別」文字相同的來源屬於同一段*錄影*。前兩者自動判斷。重新編碼或剪輯的副本內容不同，請在資料集頁給它們相同的組別文字；不同錄影的檔名相同時，頁面會提醒。
- 一段錄影完全屬於訓練或完全屬於驗證。它的所有軌跡、視窗與重複匯出也一樣。
- 至少需要兩段錄影。在 300 個固定種子的隨機選擇中，切分優先讓每個類別都出現在訓練中，其次涵蓋驗證中最多的類別，再來最接近要求的區段比例。快照數量中的 `missing_classes` 指出某一邊缺少的類別。
- 檔案中的 `group` 以錄影中一部影片的雜湊（或路徑）命名，所以在每個快照中意義相同。訓練會拒絕兩邊共用同一組的資料，檔案是手寫的也一樣。

## 從軌跡到視窗

`track_windows` 是唯一切視窗的程式碼；訓練與推論都以 recipe 的 `sequence` 區段呼叫它，該區段保存在檢查點中。

| 鍵 | 預設 | 意義 |
|---|---|---|
| `fps` | 10 | 每秒影片時間的取樣數，與影片的幀率無關 |
| `window` | 16 | 每個視窗的取樣數 |
| `stride` | 8 | 視窗之間的取樣數，最多為 `window`（`pose_tcn_action`：4） |
| `normalize` | `window` | `window`：相對於視窗中框中心的平均，所以保留在畫面中的移動；`frame`：相對於每個取樣自己的框中心，只看姿態 |
| `min_point_score` | 0.2 | 信心低於此值的點視為缺少 |
| `max_gap` | 0.5 | 沒有任何有效點超過多少秒時切斷軌跡 |
| `min_valid` | 0.5 | 視窗需要的有效點比例 |

1. **缺少的點。** 點在該影格有估計、是有限值且達到 `min_point_score` 時才有效。其他一律保持遮蔽。
2. **間隔。** 沒有任何有效點的一段超過 `max_gap` 時切斷軌跡；視窗不會跨越切點。較短的間隔中，取樣以缺少的狀態留在視窗裡。不會補上任何東西。
3. **幀率。** 每秒取樣 `fps` 次。兩格之間的點在兩格都有效時內插，否則較近的一格有效就取它，再不然就是缺少。
4. **視窗**絕不混合不同軌跡。一段的最後一個視窗會往前移，使它在該段結尾結束。比視窗短的一段得到一個有遮蔽補值的視窗。
5. **尺度**：除以視窗中關鍵點框 `max(w, h)` 的中位數。
6. **張量** `[3, window, K]`：x、y 與有效遮罩。缺少的點 x = y = 0 **且**遮罩為 0；真正位於中心的點遮罩為 1，所以兩者不同。

有效點少於 `min_valid` 的視窗（補值算缺少）不用於訓練，推論時為*未知*。訓練時只在有標籤的區段內切視窗。產生不了視窗的區段會計入報告。

Python：

```python
from cvlib.data.action import SequenceConfig, track_windows
from cvlib.pipeline.pose import read_pose_series

series = read_pose_series("runs/poses/outputs/poses.jsonl")["pose-000"][1]
windows = track_windows(series, 5, fps=10.0, cfg=SequenceConfig(window=12, stride=4, max_gap=0.4))
w = windows[0]
w.start_frame, w.end_frame, w.valid_ratio, w.x.shape     # x: [3, 12, 5]
```

## 模型

`pose_tcn` 是以一般模型圖寫成的一維時序 CNN：

```text
pose [3, T, K] → SkeletonEmbed（一個取樣的所有點，加上與前一個取樣的變化） → TemporalConv × 3 → GlobalPool → ClassifierHead
```

- `SkeletonEmbed` 之後的特徵圖是 `[C, T, 1]`，所以其他影像元件仍可使用。
- `num_keypoints` 與 `num_classes` 來自資料集。recipe 有寫 `num_classes` 時必須相符。
- 增強（`augment.pipeline: action`）：`scale`、`noise`（以物件大小為單位）、`drop`（隱藏的點的比例）與 `hflip`。`hflip` 預設為 0，因為鏡像會把「往左」變成「往右」；它需要翻轉配對。

## 訓練與指標

```bash
python scripts/make_synthetic_action.py $CVLIB_HOME/datasets/synthetic_action
cvlib train configs/recipes/pose_tcn_action_synthetic_smoke.yaml --work-dir runs/action
cvlib eval configs/recipes/pose_tcn_action_synthetic_smoke.yaml --weights runs/action/best.pt
```

- **單位。** top-1、macro F1、驗證 loss、混淆矩陣與類別數量都以**視窗**計算。長區段比短區段產生更多視窗，所以報告另有 `segment_top1`：每個有標籤的區段算一次，取其視窗機率的平均。
- **`best.pt`** 是驗證視窗 macro F1 最高的 epoch；相同時取驗證 loss 較低的。
- **`classification.json`** 的結構與[影像分類](classification.md)相同，`task: "action"`、`unit: "window"`，含各類別的區段與視窗數量、兩邊的來源影片數，以及每個預測的 `job`、`node`、`sequence`、`track_id`、`start_frame`、`end_frame`、`start_time`、`end_time` 與對應的有標籤區段。

**相容性。** 檢查點保存骨架、類別對照表與 `sequence` 區段。接續訓練、評估與推論會比較它們並指出差異：第一個名稱不同的關鍵點索引、第一個不同的類別，或例如 `sequence.fps is 10 in the checkpoint but 15 in the recipe`。`stride` 是唯一可以不同的序列鍵；它不會改變視窗的內容。

## 對骨架工作做辨識

```bash
cvlib pipeline template recognize-actions -o actions.yaml --poses runs/poses/outputs/poses.jsonl \
    --action-recipe runs/action/recipe.yaml --action-weights runs/action/best.pt      # 或 --pose-job 12
cvlib pipeline run actions.yaml --out runs/actions
```

| 節點 | 參數 |
|---|---|
| `pose_input` | `job`（已完成的骨架工作）或 `path`；`node`；`sequence`（預設：每部影片） |
| `action_model` | `recipe` + `weights`，或 `job`；`threshold`（0.6）；`stride`（預設為模型的；最多為視窗長度）；`min_duration`（0.3 s）；`batch`；`device` |
| `action_output` | `filename`（`actions.jsonl`） |

**把視窗合併成區段。** 對軌跡從第一格到最後一格的每個影格：

1. 對涵蓋它且判斷過的視窗，平均類別機率；
2. 最佳類別的平均達到 `threshold` 時勝出；
3. 否則該影格為**未知**，並附原因。

骨架工作每 n 格只讀一格時，中間的影格沿用前一個讀取影格的結果，所以區段總是從有軌跡的影格開始。結果相同的連續影格形成一個區段，因此軌跡的每個影格都剛好屬於一個區段。分數是區段各影格的平均。

| 原因 | 意義 |
|---|---|
| `low_score` | 最佳類別低於門檻（`candidate` 指出它） |
| `not_enough_data` | 這裡的視窗有效點少於 `min_valid` |
| `no_data` | 超過 `max_gap` 沒有關鍵點 |
| `too_short` | 動作短於 `min_duration` |

**檔案。** `actions.jsonl` 每條軌跡一行：`video`、`sequence`、`track_id`、`name`、`fps`、`first_frame`、`last_frame`、它的 `segments` 與來源的 `windows`。`actions.csv` 每個區段一列（有 `reason` 時 `action` 為 `unknown`）。`actions.meta.json` 保存上述規則、類別、骨架與序列設定、來源骨架檔與其 SHA-256，以及模型的來源。

```python
from cvlib.pipeline.action_nodes import read_actions

for track in read_actions("runs/actions/outputs/actions.jsonl"):
    for s in track["segments"]:
        print(track["track_id"], s["start_frame"], s["end_frame"], s["action"] or s["reason"], s["score"])
```

辨識之後骨架工作的檔案若有改變，頁面會說明 Track ID 可能不再相符。

## API

| 路由 | 用途 |
|---|---|
| `GET /api/pose-jobs` | 有軌跡關鍵點的已完成工作及其序列 |
| `GET /api/annotate/datasets/{id}/actions` | 來源及其狀態與錄影、各類別數量、警告 |
| `GET`, `POST /api/annotate/datasets/{id}/actions/segments` | 一部影片的區段（`job_id`、`sequence`、`node`）；新增區段 |
| `POST /api/annotate/datasets/{id}/actions/sources` | 把骨架工作的影片加入而不附標籤（`job_id`、`node`、`sequences`；沒有寫時為全部） |
| `PUT`, `DELETE /api/annotate/actions/segments/{id}` | 修改或刪除區段 |
| `PATCH`, `DELETE /api/annotate/actions/sources/{id}` | `group`、`finished`、以 `accept` 接受改變後的結果（也會採用影片新的內容、幀率與影格數）；移除來源與其標籤 |
| `GET /api/jobs/{pose job}/tracking/actions` | 對這個工作的辨識執行，含檔案與 `stale` |
| `GET /api/jobs/{action job}/actions` | 各軌跡的區段（`sequence`、`node`、`windows=false`） |

## 實測

### 真實影片

`walking`／`standing`，以六部公開影片訓練，在另一次錄影中兩台攝影機的一分鐘影片上測試（4 核心 CPU，沒有 GPU），使用官方的人物偵測模型與[人體關鍵點權重](keypoint-estimation.md#使用官方權重的人體關鍵點)：

| 測試影片的端到端結果 | |
|---|---|
| macro F1（漏掉的人算漏失） | 0.820 |
| 有標籤的人次影格：正確／錯誤／未知／沒有軌跡 | 1684 / 291 / 68 / 80，共 2123 |
| 正確的區段 | 28 個中的 25 個 |

這只是一輪小規模測試。設定、混淆矩陣、失敗案例與時間見 [`benchmarks/real_action/RESULTS.md`](../../../benchmarks/real_action/RESULTS.md)，步驟見[指南](../guides/real-action-check.md)。找到的主要弱點：`standing` 的訓練區段全是人的背面，而測試中從正面看的兩個 `standing` 區段都失敗。

`evaluate_action_runs`（[`cvlib/pipeline/action_eval.py`](../../../cvlib/pipeline/action_eval.py)）產生這些數字。它把辨識結果和以框（而不是 Track ID）指出人的標籤比較，所以從未被偵測到的人也計入：

```python
import json
from cvlib.pipeline.action_eval import evaluate_action_runs, format_scores

truth = json.load(open("benchmarks/real_action/test_truth.json"))
runs = [("G330/poses.jsonl", "G330/actions.jsonl"), ("G299/poses.jsonl", "G299/actions.jsonl")]
print(format_scores(evaluate_action_runs(runs, truth, iou=0.3)))
```

標準答案中的每部影片都需要剛好一次執行，且動作必須屬於該骨架檔（以 SHA-256 檢查）。

### 合成資料

這些數字（4 核心 CPU，沒有 GPU）說明各部分能配合運作，不代表模型對人的表現。

**資料。** 有五個關鍵點的風箏與兩對共四種動作：`left_to_right`／`right_to_left` 與 `grow`／`shrink`。一對中的兩個動作姿態相同、順序相反。影片長 6 秒，10、15 或 30 fps，每部三條軌跡、每條軌跡兩個動作；軌跡帶有雜訊、信心低的點、短暫缺漏，部分影片有 1 秒的間隔。

| 執行 | 訓練／驗證 | 結果 |
|---|---|---|
| A. 在產生的軌跡上執行試跑 recipe，15 個 epoch，約 20 秒 | 24 / 8 部來源影片，144 / 48 個區段，184 個驗證視窗 | top-1、macro F1 與 segment top-1 皆為 1.000 |
| B. 在介面中對真正 pipeline 產生的軌跡標註，修改過的模型圖（`conv3` 96 通道），30 個 epoch | 4 / 2 部影片，24 / 12 個區段，94 / 42 個視窗 | top-1 0.810，macro F1 0.744，segment top-1 0.750 |

**在兩部新影片上**（mp4 → 訓練好的 YOLOX-tiny → ByteTrack → ResNet-18 關鍵點 → 動作，門檻 0.6；15 與 30 fps，6 條軌跡）。對落在真實動作內的 609 個被追蹤影格計算：

| 模型 | 正確 | 錯誤 | 未知 |
|---|---|---|---|
| A | 599 | 0 | 10 |
| B | 381 | 53 | 175 |

要以真正的影片檔重做：`python scripts/make_synthetic_action.py OUT --videos 400-407 --pose-train-seeds 500-511 --pose-val-seeds 520-521 --every 6` 會寫出影片，以及給偵測模型（`yolox_tiny_pose_synthetic`，16 個 epoch）與關鍵點模型（`resnet18_kpt_synthetic_smoke`，14 個 epoch）的影格。影片 400–405 有標註，406 與 407 只用於辨識。

兩列使用相同的 pipeline 與影片，所以差異來自模型：B 只看過四部短片。

## 限制

- 模型會學到訓練影片中任何能區分類別的東西，包括攝影機的視角。請讓每個動作從各個方向都出現過。
- 只看得到骨架：差別在手中物件或場景的動作看起來相同。
- 品質取決於軌跡。ID 切換之後，區段分屬兩個 ID，不會有東西把它們接起來。
- 每個影格與軌跡只有一個動作。兩個動作之間的影格可能是未知，或歸到任一邊。
- 區段的精確度不會超過視窗所能達到的：在邊緣，兩個動作的視窗會被平均。
- 每個視窗都會得到一個已知類別，所以沒看過的動作可能超過門檻。這種動作重要時，請為它建立自己的類別。
