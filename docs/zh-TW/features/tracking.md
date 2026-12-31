# 多目標追蹤

先偵測再追蹤（tracking by detection）：SORT 或 ByteTrack 把任一 cvlib 偵測模型的逐格偵測接成有穩定編號的軌跡，寫成 MOTChallenge 檔，並以 HOTA、CLEAR MOT 與 Identity 指標評估。

## 用途與範圍

- 追蹤器是推論元件：有參數，沒有權重，不需要訓練。它們在 [pipeline](pipelines.md) 中執行；`cvlib track` 會替你建立那個 pipeline。
- 指標依照 TrackEval 的定義，並與它交叉比對。
- 錯誤分析依影格列出編號交換、跟丟的軌跡與其他失敗，介面因此能直接跳到該處，並把軌跡送到[標註工具](annotation.md)修正。
- 狀態：**只在 CPU 上以合成影片驗證過**。尚未實作：以外觀追蹤（DeepSORT、BoT-SORT）、以遮罩 IoU 配對（實例分割的軌跡用框配對）。沒有在 MOT17／MOT20／DanceTrack 上評估過。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/tracking/base.py`](../../../cvlib/tracking/base.py) | `Tracker` 的約定、`TrackState`、`FrameDetections`、`TrackOutput`、`build_tracker`、`tracker_schema` |
| [`cvlib/tracking/sort.py`](../../../cvlib/tracking/sort.py)、[`bytetrack.py`](../../../cvlib/tracking/bytetrack.py) | 兩個追蹤器與它們的 `Params` |
| [`cvlib/tracking/kalman.py`](../../../cvlib/tracking/kalman.py) | 等速 Kalman 濾波器（SORT 用 `xysr`，ByteTrack 用 `xyah`） |
| [`cvlib/tracking/matching.py`](../../../cvlib/tracking/matching.py) | `iou_matrix`, `gate_classes`, `linear_assignment` |
| [`cvlib/tracking/mot.py`](../../../cvlib/tracking/mot.py) | 讀寫 MOTChallenge、`SequenceTracks`、`from_outputs` |
| [`cvlib/tracking/metrics.py`](../../../cvlib/tracking/metrics.py) | `evaluate`：HOTA、CLEAR、Identity |
| [`cvlib/tracking/errors.py`](../../../cvlib/tracking/errors.py) | `analyze`：依類型與影格列出錯誤事件 |
| [`cvlib/tracking/synthetic.py`](../../../cvlib/tracking/synthetic.py) | 有精確標準答案的合成影片、模擬的偵測 |
| [`cvlib/tracking/annotation.py`](../../../cvlib/tracking/annotation.py) | `add_tracks`：把追蹤結果轉成標註用的關鍵影格軌跡，並存入資料集 |

## 追蹤器的約定

- `reset(frame_rate=30.0)` 開始一部新影片；編號從 1 重新開始。
- `update(dets: FrameDetections, frame: int) -> TrackOutput` 接收一格的偵測（xyxy，原圖像素）。影格編號必須遞增；中間有缺時，運動模型會推進到略過的影格之後。
- 狀態：`tentative` → `tracked` ↔ `lost` → `removed`。只有確認過的軌跡才有公開編號，所以編號不會跳號。
- 參數中的時間長度以每秒 30 格的格數表示，並依影片的影格率換算（`frames()`）。
- 追蹤器以 `Params` 結構登記在 `TRACKERS`；指令、pipeline 與介面表單都從那裡讀取。`DEFAULT_TRACKER` 是 `bytetrack`。

## 參數

| 追蹤器 | 參數（預設值） |
|---|---|
| `sort` | `det_thresh` 0.5, `iou_thresh` 0.3, `min_hits` 3, `max_age` 1, `class_aware` true |
| `bytetrack` | `track_thresh` 0.5, `track_low_thresh` 0.1, `new_track_thresh` 0.6, `match_thresh` 0.8, `second_match_thresh` 0.5, `unconfirmed_match_thresh` 0.7, `track_buffer` 30, `fuse_score` true, `class_aware` true |

偵測模型的最低信心必須低於 ByteTrack 的 `track_low_thresh`，否則第二次配對永遠看不到低分的偵測。pipeline 的預設下限是 0.05。

**與 ByteTrack 參考實作的差異**（寫在模組的說明字串）：不同類別絕不混合（`class_aware`）、確認後才給編號、略過的影格會推進濾波器。已知並保留的差異：跟丟的軌跡保留高度的變化速度（參考實作會歸零）。

## 指標與錯誤

- `evaluate(gts, preds, class_names)` 回傳 `{"all", "per_class", "per_sequence"}`，包含 `HOTA`、`DetA`、`AssA`、`LocA`、`MOTA`、`MOTP`、`IDF1`、`IDSW`、`Frag` 等（`SUMMARY`）。MOT 檔中的類別從 1 起編號。
- `errors.analyze(gt, pred)` 回報 `id_switch`、`lost_track`、`fragmentation`、`false_negative`、`false_positive` 與 `localization` 事件。
- [`scripts/check_trackeval.py`](../../../scripts/check_trackeval.py) 把指標與 TrackEval 比對；見[測試](../guides/testing.md)。

## 使用方式

Python，已在 CPU 上驗證（不需要模型）：

```python
from cvlib.tracking.base import build_tracker
from cvlib.tracking.metrics import evaluate
from cvlib.tracking.mot import from_outputs, from_synthetic
from cvlib.tracking.synthetic import CLASSES, SyntheticSequence, simulate_detections

seq = SyntheticSequence(seed=0, frames=120)
dets = simulate_detections(seq, seed=0)
tracker = build_tracker("bytetrack")
outputs = [tracker.update(d, i) for i, d in enumerate(dets)]
print(evaluate(from_synthetic(seq), from_outputs(outputs, seq.n), CLASSES)["all"]["HOTA"])  # 約 0.69
```

指令：

```bash
cvlib track synth runs/synth --seeds 0 1 2            # 影片 + MOTChallenge 標準答案
cvlib track run runs/synth/synth-000.mp4 --recipe <recipe> --weights <weights> --tracker bytetrack \
    --gt runs/synth/synth-000/gt/gt.txt --out runs/track
cvlib track eval <gt.txt or folder> <pred.txt or folder>
cvlib track compare <video> --model <recipe>=<weights> --tracker sort bytetrack --gt <gt.txt> --out runs/cmp
```

`cvlib track synth --detection-dataset <dir>` 也會用其他種子寫出一個 COCO 訓練集，用來訓練合成影片的偵測模型。

## 測試

[`tests/test_tracking.py`](../../../tests/test_tracking.py)、[`tests/test_tracking_metrics.py`](../../../tests/test_tracking_metrics.py)（測試資料 `tests/data/trackeval/`：由 TrackEval 產生的數值）、[`tests/test_tracking_errors.py`](../../../tests/test_tracking_errors.py)、[`tests/test_tracking_annotation.py`](../../../tests/test_tracking_annotation.py)。

## 擴充

新增追蹤器：繼承 `Tracker`，宣告 `Params`（`Args`）類別，實作 `reset`、`update` 與 `min_score`，並以 `@TRACKERS.register("name", category=..., paper=...)` 登記。外觀特徵由 `FrameDetections.features` 傳入。每個登記的追蹤器都會自動有一個 pipeline 節點（`cvlib/pipeline/nodes.py` 的 `_register_trackers`），所以 pipeline 與介面不需要其他修改。

## 相關文件

[Pipeline](pipelines.md) · [影片骨架追蹤](video-pose-tracking.md) · [標註](annotation.md) · [評估](evaluation-and-benchmarks.md) · [NOTICE](../../../NOTICE)（ByteTrack 參考實作，MIT）
