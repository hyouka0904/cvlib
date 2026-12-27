# 影片骨架追蹤

隨時間變化的各軌跡關鍵點：影片先經過偵測模型與追蹤器（ByteTrack 或 SORT）。每個在該影格有對應偵測的軌跡會被裁切出來，由 top-down 關鍵點模型估計骨架，結果是每個 Track ID 一條關鍵點時間序列。它建立在[多物件追蹤](tracking.md)、[關鍵點估計](keypoint-estimation.md)與 [pipeline](pipelines.md) 之上。不需要訓練新東西：任何偵測模型與任何關鍵點檢查點都可以組合。

## 用途與範圍

- **用途。**
  - 在影片中追蹤每隻動物、每個人或物件及其姿態。
  - 匯出每個 ID 的關鍵點序列，供下游模型使用（步態、行為），或供 cvlib 自己的[動作辨識](action-recognition.md)使用。
  - 在影片上檢查關鍵點模型，並看出追蹤在哪裡中斷。
- **第一版：** 推論、檢視與匯出：
  - `track-keypoints` 範本（以框關聯）與 `track-keypoints-pose`（框加骨架，並平滑）；
  - 附中繼檔的 JSON Lines 輸出；
  - 顯示骨架與 Track ID 的結果頁；
  - 每條軌跡的 CSV / JSON / zip 下載；
  - 供 Python 使用的 `read_pose_series`。
- **尚未實作：** 在沒有偵測的影格補上關鍵點。空間中的位置是另一個任務（[3D 人體姿態](pose-3d.md)）。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/pipeline/classify_nodes.py`](../../../cvlib/pipeline/classify_nodes.py) | `crop` 接收 `tracks`（或 `detections`）：`track_crops` 裁切該影格有對應偵測的每條軌跡 |
| [`cvlib/tracking/bytetrack_pose.py`](../../../cvlib/tracking/bytetrack_pose.py) | 另外比較骨架的 ByteTrack |
| [`cvlib/pipeline/kpt_nodes.py`](../../../cvlib/pipeline/kpt_nodes.py) | `keypoint_model`、`keypoint_smoothing`；檢查關鍵點與軌跡來自同一個追蹤器 |
| [`cvlib/pipeline/types.py`](../../../cvlib/pipeline/types.py) | `KeypointResult.objects()`：每條軌跡一筆紀錄，含關鍵點或 `skip_reason` |
| [`cvlib/pipeline/nodes.py`](../../../cvlib/pipeline/nodes.py) | `visualization`（以軌跡顏色繪製骨架）、`json_output`（透過 `Node.finish` 寫中繼檔） |
| [`cvlib/pipeline/pose.py`](../../../cvlib/pipeline/pose.py) | `pose_meta`, `iter_frames`, `read_pose_series`, `series_array`, `series_csv`, `evaluate_pose` |
| [`cvlib/pipeline/templates.py`](../../../cvlib/pipeline/templates.py) | `track-keypoints` 範本 |
| [`cvlib/tracking/synthetic_pose.py`](../../../cvlib/tracking/synthetic_pose.py)、[`scripts/make_synthetic_pose.py`](../../../scripts/make_synthetic_pose.py) | 固定種子、附關鍵點標準答案的合成影片，以及來自其他種子的訓練影格 |
| [`cvlib/server/pipeline_api.py`](../../../cvlib/server/pipeline_api.py) | `/jobs/{id}/tracking/poses`, `/poses/series`, `/poses/export` |
| [`web/src/pages/Tracking.tsx`](../../../web/src/pages/Tracking.tsx)、[`web/src/lib/tracking.ts`](../../../web/src/lib/tracking.ts) | 骨架疊圖、選取軌跡、關鍵點面板、下載 |

## Pipeline

```text
video → detector → tracker (ByteTrack / SORT) → crop (tracks) → keypoints → visualization → video output
                                     │                                  └→ JSON output (poses.jsonl + poses.meta.json)
                                     └→ MOT output (tracks, metrics when given a ground truth)
```

- **兩個模型。** 偵測模型與關鍵點模型各有自己的 recipe 與權重，或一個訓練工作。執行紀錄會保存兩者的來源。
- **給 ByteTrack 的偵測。** 範本把偵測模型的 `conf` 設為 0.05，所以 ByteTrack 第二次關聯仍能得到低分框。模型濾掉追蹤器會用到的分數時，檢查會提醒。
- **裁切。** `crop` 接收追蹤器的 `tracks`，只裁切**在該影格有對應偵測**的軌跡。遺失的軌跡會列出，但沒有關鍵點。裁切用的框由 `track_box` 決定：
  - `detection`（預設）：對應偵測的框。Kalman 的框會落後物件。
  - `track`：追蹤器的框。

  框不會裁到圖內，所以離開畫面的風箏保有原本的幾何，仿射裁切會把點對回原圖像素。裁切依關鍵點節點的 `batch` 分批（記憶體有上限）。裁切索引會對回軌跡，有框被略過時也一樣。`classes` 限制只裁切某些類別；使用多類別偵測模型而沒有設定時，檢查會提醒。
- **檢查**會指出節點、權重或骨架：
  - 關鍵點來自與疊圖或 JSON 輸出的軌跡不同的追蹤器（錯誤）；
  - 偵測的關鍵點與軌跡並用（警告）；
  - 同時接收偵測與軌跡的裁切；
  - 關鍵點檢查點的骨架與 recipe 是否相符（深入檢查）。
- **顯示門檻。** `keypoint_model.min_score`（範本：0.3）在輸出影片中隱藏信心低的點。JSON 保留每個點與分數。`visualization.show_keypoints` 可關閉骨架。
- **串流處理。** 與其他 pipeline 一樣逐格處理，有進度、可取消，也保留部分輸出。每部影片都重新啟動追蹤器，ID 從 1 開始。

從指令列：

```bash
cvlib pipeline template track-keypoints -o poses.yaml --video clip.mp4 \
    --recipe DET.yaml --weights det.pt --keypoint-recipe KPT.yaml --keypoint-weights kpt.pt \
    [--tracker sort] [--ground-truth gt/gt.txt]
cvlib pipeline run poses.yaml --device cpu
```

在圖形介面中：
1. Pipeline →「追蹤影片中的物件及其骨架」。
2. 在輸入節點上傳影片，選擇兩個 recipe 與權重（或工作），然後檢查、儲存、執行。
3. 執行會開啟它的結果頁。

## 以骨架輔助關聯

`track-keypoints-pose` 先估計關鍵點再追蹤，讓骨架在框重疊時提供協助：

```text
video → detector → crop (detections) → keypoints → bytetrack_pose → keypoint_smoothing → visualization, JSON, MOT
```

`bytetrack_pose` 是使用 `similarity = (1 - pose_weight) · IoU + pose_weight · OKS` 的 ByteTrack。OKS（COCO 的關鍵點相似度，使用骨架的 sigma）比較偵測與軌跡的上一個姿態，後者會隨預測的框移動與縮放（[Simple Baselines](https://arxiv.org/abs/1804.06208) 第 3 節則以光流搭配 OKS）。

| 參數 | 預設 | 效果 |
|---|---|---|
| `pose_weight` | 0.5 | OKS 的比重；0 就是 ByteTrack |
| `keypoint_thresh` | 0.3 | 信心低於此值的點不比較 |
| `min_keypoints` | 3 | 共同的點比這個少時，只看框 |

其他參數與 ByteTrack 相同。每個偵測都會估計關鍵點，包括永遠不會成為軌跡的，所以執行成本高於 `track-keypoints`。要在影片上比較兩種關聯，請給兩個範本相同的 `--ground-truth`，再看結果頁的 IDF1 與 IDSW。

## 平滑

`keypoint_smoothing` 接收任一範本的軌跡關鍵點，對每個點套用 [One Euro filter](https://gery.casiez.net/1euro/)：靜止時去除抖動，快速移動時延遲很小。它只往回看，絕不往前看。在 `track-keypoints` 中，請把節點加在關鍵點模型與疊圖、JSON 節點之間；`track-keypoints-pose` 已包含它。

| 參數 | 預設 | 效果 |
|---|---|---|
| `min_cutoff` | 1.0 Hz | 越低：抖動越少，延遲越大 |
| `beta` | 5.0 | 越高：快速移動時延遲越小。速度以每秒幾個物件大小計算 |
| `d_cutoff` | 1.0 Hz | 速度估計的平滑程度 |
| `min_score` | 0.1 | 低於此值的點原樣通過 |
| `max_gap` | 0.5 s | 間隔更長時，濾波器重新開始 |

估計的點以 `keypoints_raw` 留在 JSON 中；`keypoints` 是平滑後的點，影片、動作辨識與標註使用的都是它。結果頁的「平滑前的原始點」切換檢視與軌跡的 CSV。在 Python 中：`read_pose_series(path, raw=True)`；API：在 `/tracking/poses` 與 `/poses/series` 使用 `raw=true`。

## 輸出：`poses.jsonl`

每個影格一行 JSON，沒有任何軌跡的影格也有。每行包含 `sequence`、`frame`、`time`、`source`、`width`、`height`、`skeleton`（名稱）、`skeleton_edges` 與 `tracks`（追蹤器的原始列）。`keypoints` 清單對追蹤器在該影格回報的每條軌跡各有一筆：

```json
{"sequence": "pose-000", "frame": 22, "time": 2.2, "width": 320, "height": 192,
 "skeleton": ["top", "left", "right", "bottom", "centre"], "skeleton_edges": [[0, 1], [0, 2], [1, 3], [2, 3], [0, 4], [4, 3]],
 "keypoints": [
  {"track_id": 1, "state": "lost", "class": 0, "name": "kite", "track_box": [100.25, 38.47, 127.31, 84.17],
   "det_index": -1, "det_box": null, "box": null, "keypoints": null, "score": null, "skip_reason": "no_detection"},
  {"track_id": 2, "state": "tracked", "class": 0, "name": "kite", "track_box": [93.25, 33.69, 119.52, 77.82],
   "det_index": 2, "det_box": [94.29, 34.57, 119.56, 78.37], "det_score": 0.5118, "box": [94.29, 34.57, 25.27, 43.8],
   "keypoints": [{"name": "top", "x": 100.94, "y": 36.79, "score": 0.8034}, "…"], "score": 0.7056}]}
```

**慣例**（也寫在中繼檔裡）：

- `frame` 是影格在影片檔中從 0 起算的索引，從中間開始或每 n 格讀一格時也一樣。MOTChallenge 檔案從 1 起算（`frame + 1`）。`time = frame / fps`，單位為秒。
- 座標是連續的原圖像素：`(0, 0)` 是圖片左上角，像素 `(i, j)` 的中心是 `(i + 0.5, j + 0.5)`。框：
  - `track_box`、`det_box`：`[x1, y1, x2, y2]`；
  - `box`：`[x, y, w, h]`，估計關鍵點的範圍（未裁到圖內）。
- **追蹤中**：該影格有對應的偵測。它有依骨架順序排列的 `keypoints`，每個點都有 `score`，低於顯示門檻的也在內。`score` 是各點信心的平均。
- **沒有關鍵點**（`keypoints: null`，附 `skip_reason`）：
  - `no_detection`：軌跡為 `lost`。追蹤器保留它，但沒有偵測對應。`track_box` 是運動模型的預測，`det_box` 是 `null`。
  - 有對應偵測的軌跡則是裁切原因：`outside`、`empty`、`small`、`limit`、`class` 或 `invalid`。

  絕不從其他影格補上關鍵點。
- `keypoints_raw`：只在平滑之後才有，是該影格原本估計的點。
- 沒有軌跡的影格為 `keypoints: []`。仍在試探或已移除的軌跡不會列出。

**`poses.meta.json`** 包含：
- `format`（`cvlib-pose-tracks/1`）、`by_track`、完整的 `skeleton`（名稱、連線、翻轉配對、sigma）與 `conventions`；
- 各序列（路徑、fps、大小、影格數）；
- pipeline 的名稱與雜湊；
- 每個上游節點的類型、參數與來源（權重 SHA-256、recipe、追蹤器）；
- 執行環境。

## ID：保留、新的、缺少的

ID 由追蹤器管理。下表針對以框關聯的情況（`track-keypoints`）。

| 情況 | 結果 |
|---|---|
| 短暫完全遮蔽（在柱子後 3 格；ByteTrack 的 `track_buffer` 30 以 30 fps 計，在 10 fps 時為 10 格） | ID 保留；被遮住的影格為 `lost`，`keypoints: null` |
| 間隔超過緩衝（16 格） | 物件以**新的 ID** 回來 |
| 物件從邊緣離開 | 只要仍被偵測到就保留 ID；框可以超出圖片 |
| 兩個物件交錯 | 兩者都持續被偵測到時保留 ID。偵測模型把兩者合成一個框時會多出一條軌跡（以下方在 CPU 訓練的偵測模型觀察到） |
| 新物件 | 軌跡確認後得到 ID（與關鍵點）：從第二個有對應偵測的影格開始，影片的第一格除外 |
| 物件以細條狀從邊緣進入 | ByteTrack 的 Kalman filter（長寬比 + 高度）在它變寬時可能高估寬度。ID 可能切換一次（以準確的框觀察到） |
| 部分遮蔽後再出現 | 框縮小時運動模型可能漂移，物件可能以新的 ID 回來（以在 CPU 訓練的偵測模型觀察到） |

這些列來自 `tests/test_pose_tracking.py`（準確的框）與下方的 CPU 執行。

## 讀取序列

```python
from cvlib.pipeline.pose import read_pose_series, series_array, series_csv

series = read_pose_series("runs/pipeline-poses/outputs/poses.jsonl")   # {sequence: {track_id: track}}
track = series["pose-000"][2]
track["frames"], track["time"], track["state"]      # 對齊的清單，軌跡被回報的每個影格一項
track["keypoints"]                                  # 每個影格 [[x, y, score] * K] 或 None
frames, xyz = series_array(track, K=5)              # 連續影格；軌跡沒有關鍵點處為 NaN
csv = series_csv(track, ["top", "left", "right", "bottom", "centre"])
```

- `series_array` 回傳連續影格範圍的 `[T, K, 3]` 陣列。缺少的影格是 NaN，所以模型可以遮蔽它們，或由你決定內插。
- 送進序列模型之前，請依軌跡正規化（例如以框的大小，或以某個根關鍵點為中心）。`score` 請留作輸入通道或遮罩。
- 從伺服器：
  - `GET /api/jobs/{id}/tracking/poses?sequence=` 提供每個影格的所有軌跡；
  - `GET /api/jobs/{id}/tracking/poses/series?sequence=&track=&format=csv|json` 提供一條軌跡；
  - `GET /api/jobs/{id}/tracking/poses/export` 提供 zip，內含 JSON Lines 檔、中繼檔、`series/<sequence>.json` 與 `series/<sequence>/track-<id>.csv`。

## 結果頁

追蹤結果頁把骨架疊在原始影格上，使用各軌跡的顏色並標示 `#ID`。
- 逐格切換、滑桿與播放都會保留所選軌跡。
- 點選影片上的框或軌跡清單的一列即可選取軌跡。
- 「所選軌跡的關鍵點」面板顯示該軌跡在目前影格的點，讀自 `poses.jsonl`。它寫明檔案、序列、影格與 `track_id`，所以畫面與匯出可以直接對照。沒有關鍵點的影格會顯示原因。
- 「骨架」切換疊圖。「點信心 ≥」設定繪製門檻（初始值為節點的 `min_score`）。
- 下載：這條軌跡的 CSV，以及所有軌跡的 zip。
- 「送到標註」→「包含關鍵點」，會在關鍵點編輯器中開啟這些軌跡，以修正點與 Track ID；見[影片中的關鍵點](keypoint-estimation.md#影片)。修正後的軌跡以相同格式匯出。

## 評估

`evaluate_pose(poses, keypoints.json)` 在每個影格把有關鍵點的軌跡與標準答案的物件配對：
- 依 `det_box` 與標準答案框的 IoU 配對（Hungarian，IoU ≥ 0.5）；
- **coverage** 是配對到的實例 / 標準答案的實例；
- **PCK@thr** 對配對到的實例計算：點在標準答案框的 `thr × max(w, h)` 之內算正確；`PCK_visible` 只計可見的點；
- 它也列出每個物件得到的 Track ID。

pipeline 有標準答案時，IDF1／IDSW 來自 MOT 輸出（TrackEval）。

CPU 參考執行：
- 資料：`scripts/make_synthetic_pose.py`，種子 100–111 訓練，200–202 驗證。影片是種子 0：90 格，10 fps 共 9 秒，320×192。
- 模型：
  - YOLOX-tiny `yolox_tiny_pose_synthetic`：12 個 epoch，4 分 53 秒，val AP50 0.899；
  - ResNet-18 關鍵點：20 個 epoch，在標準答案的框上 val PCK@0.1 0.995。
- 硬體：4 核心 Xeon 2.1 GHz，沒有 GPU。

| 追蹤器 | IDF1 | IDSW | HOTA | MOTA | coverage | PCK@0.1（已配對） | PCK@0.05 | 平均誤差 | 端到端 FPS |
|---|---|---|---|---|---|---|---|---|---|
| ByteTrack | 0.775 | 4 | 0.677 | 0.842 | 0.898 (193 / 215) | 0.989 | 0.960 | 0.88 px | 15–20 |
| SORT | 0.581 | 6 | 0.542 | 0.805 | 0.828 (178 / 215) | 0.988 | — | 0.87 px | 19 |

這些只是合成資料的數字：它們檢查各部分能否配合，不代表模型在真實影片上的表現。

對人，請使用 `yolox_s` 偵測模型並設定 `classes: [0]`，搭配 [`simplepose_r18_coco` 關鍵點](keypoint-estimation.md#使用官方權重的人體關鍵點)。真實影片中的正面、側面與遮蔽案例，以及各階段的 CPU 時間，見 [`benchmarks/real_action/RESULTS.md`](../../../benchmarks/real_action/RESULTS.md)；該影片沒有軌跡或關鍵點的標準答案，所以沒有這兩者的準確率數字。

## 測試

| 檔案 | 涵蓋 |
|---|---|
| `tests/test_pose_tracking.py` | 範本與檢查。逐格：索引、時間、空白影格、由已知的框得到的精確座標、有略過與超出圖片的框時軌跡 ↔ 裁切的對應、遺失的影格保持空白、遮蔽與間隔後 ID 保留／更換、中繼檔、序列、CSV 與評估。另外：分批裁切等於逐一處理、每部影片重新編 ID、疊圖顏色與門檻，以及 API（影格、序列、CSV、zip） |
| `tests/test_pose_association.py` | `bytetrack_pose`：在只靠框做不到時保留 ID，沒有可用的點時等於 ByteTrack；One Euro filter；保留原始點的完整 `track-keypoints-pose` pipeline；檢查 |
| `web/src/lib/tracking.test.ts` | `drawPoses`（顏色、比例、門檻、遺失的軌跡）、`trackAt` |

## 相關文件

- [tracking.md](tracking.md)、[keypoint-estimation.md](keypoint-estimation.md)、[pipelines.md](pipelines.md)、[server-and-gui.md](server-and-gui.md)
