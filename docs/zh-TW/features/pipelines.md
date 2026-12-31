# 推論 pipeline

以 YAML 保存、有型別的節點圖（輸入 → 模型 → 追蹤器 → 視覺化 → 輸出）。執行前會先檢查，一次處理一格，並寫出附有時間與來源的執行紀錄。

## 用途與範圍

- 影片推論與[追蹤](tracking.md)都以 pipeline 執行，可以從指令（`cvlib pipeline`、`cvlib track`）、[排程器](scheduler.md)（`pipeline` 工作）與介面的 pipeline 編輯器啟動。
- 偵測快取保存每一格的偵測，所以比較與調整追蹤器時不必重跑模型。
- 狀態：每個 pipeline 只有一個輸入節點；節點依拓撲順序在一個裝置上執行，一次一格。**尚未實作**：跨影格的批次處理。要在一部影片上比較多個偵測模型與追蹤器，請用 `cvlib track compare`。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/pipeline/spec.py`](../../../cvlib/pipeline/spec.py) | `PipelineSpec`（YAML）、`validate`、`Issue`、`topo_order`、`check_pipeline_file` |
| [`cvlib/pipeline/types.py`](../../../cvlib/pipeline/types.py) | 連接埠的型別與值：`Frame`、`DetectionResult`、`TrackResult`、`compatible` |
| [`cvlib/pipeline/nodes.py`](../../../cvlib/pipeline/nodes.py) | `Node` 基底類別、`RecipeNode`（執行訓練好的模型的節點：recipe、權重、來源）與內建節點；每個登記的追蹤器一個節點 |
| [`cvlib/pipeline/classify_nodes.py`](../../../cvlib/pipeline/classify_nodes.py) | `crop`, `classification_model`, `image_output` |
| [`cvlib/pipeline/seg_nodes.py`](../../../cvlib/pipeline/seg_nodes.py) | `segmentation_model`, `mask_output` |
| [`cvlib/pipeline/runner.py`](../../../cvlib/pipeline/runner.py) | `run_pipeline`：逐格處理，寫出輸出與 `result.json` |
| [`cvlib/pipeline/results.py`](../../../cvlib/pipeline/results.py) | `PipelineRun`：已完成的執行留下的內容（影片、軌跡、關鍵點、動作、錯誤） |
| [`cvlib/pipeline/cache.py`](../../../cvlib/pipeline/cache.py) | `$CVLIB_HOME/cache/detections` 下的 `DetectionCache` |
| [`cvlib/pipeline/templates.py`](../../../cvlib/pipeline/templates.py) | `TEMPLATES`, `template(name, **fill)` |
| [`cvlib/server/pipeline_api.py`](../../../cvlib/server/pipeline_api.py) | REST 路由、追蹤結果的檢視 |
| [`web/src/pages/PipelineEditor.tsx`](../../../web/src/pages/PipelineEditor.tsx)、[`Tracking.tsx`](../../../web/src/pages/Tracking.tsx)、[`web/src/lib/pipeline.ts`](../../../web/src/lib/pipeline.ts) | 編輯器與結果檢視 |

## 檔案格式

```yaml
version: 1
name: track-video
nodes:
  video:    {type: video_input, params: {path: input.mp4}}
  detector: {type: detection_model, params: {recipe: yolox_s_coco, weights: yolox_s},
             inputs: {image: video.frame}}
  tracker:  {type: bytetrack, inputs: {detections: detector.detections}}
  mot:      {type: mot_output, inputs: {tracks: tracker.tracks}}
```

輸入以 `<node>.<port>` 指向來源。`position`（編輯器的版面）是選填。`--set` 覆寫使用 `nodes.tracker.params.track_thresh=0.6` 這樣的路徑。

## 節點

| 類型 | 分類 | 輸入 → 輸出 |
|---|---|---|
| `video_input`, `image_input` | 輸入 | → `frame`（VideoFrame）／`image`（Image） |
| `detection_model`, `instance_seg_model` | 模型 | `image` → `detections`（Detections／InstanceMasks） |
| `classification_model` | 模型 | `image` 或 `crops`（擇一） → `classifications` |
| `segmentation_model` | 模型 | `image` → `mask`（原圖大小的類別編號） |
| `keypoint_model` | 模型 | `image`, `crops` → `keypoints`（每個偵測或每條軌跡，原圖像素） |
| `mask_output` | 輸出 | `mask`, `image`? → `masks/*.png`, `overlay/*.jpg`, `classes.json` |
| `crop` | 轉換 | `image`，`detections` 或 `tracks` → `crops`（各自連到它的偵測；來源是追蹤器時連到軌跡：只有在該格配對到的軌跡） |
| `sort`, `bytetrack` | 追蹤器 | `detections` → `tracks` |
| `bytetrack_pose` | 追蹤器 | `keypoints`（偵測的） → `tracks`、`keypoints`（軌跡的） |
| `keypoint_smoothing` | 轉換 | `keypoints`（軌跡的） → `keypoints`，並保留原始的點 |
| `visualization` | 視覺化 | `image`, `detections`?, `tracks`?, `classifications`?, `keypoints`? → `rendered` |
| `video_output` | 輸出 | `frames` → `tracked.mp4` |
| `json_output` | 輸出 | `detections`?, `tracks`?, `classifications`?, `keypoints`? → JSON lines |
| `image_output` | 輸出 | `frames` → 每張輸入圖片一張圖（單張圖片的 pipeline） |
| `mot_output` | 輸出 | `tracks` → 每個序列一個 MOTChallenge `.txt` |
| `pose_input` | 輸入 | → `poses`（已完成的骨架執行中，每條軌跡一項） |
| `action_model` | 模型 | `poses` → `actions`（軌跡的視窗與時間區段） |
| `clip_action_model` | 模型 | `poses` → `actions`，取自影片中每條軌跡周圍的像素（[影片分類](video-classification.md)） |
| `interaction_model` | 模型 | `poses` → 成對軌跡的 `actions`（[雙人互動](interaction.md)） |
| `action_output` | 輸出 | `actions` → `actions.jsonl`, `.csv`, `.meta.json` |

`?` 代表選填的輸入。`cvlib pipeline nodes` 印出每種節點的連接埠與參數。模型節點接受 `recipe` 與 `weights`，或 `job`（已完成的訓練工作的 recipe 與 `best.pt`）。裁切與分類節點、`classify-images` 與 `detect-classify` 範本，以及框 ↔ 類別的 JSON 寫在[影像分類](classification.md)；分割節點與 `segment-images` 範本在[語意分割](semantic-segmentation.md)；關鍵點節點與 `detect-keypoints` 範本在[關鍵點估計](keypoint-estimation.md)；每條軌跡的關鍵點與 `track-keypoints` 範本在[影片骨架追蹤](video-pose-tracking.md)；`recognize-actions` 範本與它的三個節點在[骨架式動作辨識](action-recognition.md)。

節點類別設定 `unit`：`frame`（預設）或 `track`。`pose_input` 逐條送出軌跡，所以執行時計算並回報軌跡數（`result.json` 的 `tracks`），也不解碼影片；`frames` 仍是影片的格數。

節點可以定義 `finish(result, outputs)`：執行器在最後一格之後、寫出 `result.json` 之前呼叫它，讓輸出節點能寫一個附有本次執行來源的附屬檔（`json_output` 含有關鍵點時，就是這樣寫出 `<file>.meta.json`）。

## 檢查

`validate(spec, deep=True)` 以 `Issue(level, message, node, field)` 回傳所有問題：不認得的類型、不合法的節點編號、缺少或不相容的輸入、循環、無效的參數；`deep` 時還有缺少的檔案、讀不了的檢查點與模型任務不符。有錯誤就不能執行；警告會列出。介面把它們顯示在節點上；`cvlib pipeline validate --shallow` 略過檔案與模型的檢查。

## 執行與輸出

```mermaid
flowchart LR
  V[檢查] --> S["每個序列：影格依拓撲順序通過"] --> P[".partial/"] -->|成功| O["outputs/"] --> R[result.json]
  S -. "快取命中" .-> C[(偵測快取)]
```

- 輸出先寫到 `<out>/.partial`，執行成功才改名為 `<out>/outputs`；重跑時先移除上次留下的內容。
- `result.json` 保存 pipeline 與它的 SHA-256、各序列、每個節點與每組（`input`、`detector`、`tracker`、`visualization`、`output`；偵測模型另有 `frames_run` 與 `frames_cached`）的時間、警告與來源（環境、權重識別、模型簽章、追蹤器參數）。
- 只適用於影片。快取的鍵：影片內容雜湊、權重識別、`model_signature`、信心下限、類別、遮罩輸出、影格選取（`start`、`end`、`stride`）與 cvlib 版本。`--no-cache`（或模型節點的 `use_cache: false`）會停用它。已知限制：鍵不包含裝置。

## 使用方式

已在 CPU 上以 60 格的合成影片（`cvlib track synth`）與官方 `yolox_s` 權重驗證：

```bash
cvlib pipeline template                       # 列出所有範本（track-video、track-keypoints……）
cvlib pipeline template track-video -o track.yaml --video synth-000.mp4 --recipe yolox_s_coco --weights yolox_s
# 沒有 --recipe、--weights 與 --job 時，範本的偵測模型是 YOLOX-S 與它的公開權重；關鍵點模型同樣是
# SimplePose-R18，這時只偵測人
cvlib pipeline validate track.yaml
cvlib pipeline run track.yaml --out runs/track
# outputs/：tracked.mp4、tracks.jsonl、mot/synth-000.txt、tracks/<node>/…；result.json；preview.jpg
```

API：`GET /api/pipeline/nodes`、`GET /api/pipeline/templates`、`POST /api/pipeline/validate`、`GET|PUT|DELETE /api/pipelines/{name}`（存在 `$CVLIB_HOME/pipelines`）、`POST /api/pipeline/run`、`GET /api/jobs/{id}/tracking…`（軌跡、標準答案、錯誤、影格、骨架），以及 `POST /api/jobs/{id}/tracking/to-annotation`。

## 測試

[`tests/test_pipeline.py`](../../../tests/test_pipeline.py)、[`tests/test_pipeline_robustness.py`](../../../tests/test_pipeline_robustness.py)、[`tests/test_server_pipeline.py`](../../../tests/test_server_pipeline.py)、[`tests/test_pipeline_classify.py`](../../../tests/test_pipeline_classify.py)、[`tests/test_pipeline_semseg.py`](../../../tests/test_pipeline_semseg.py)；網頁：`web/src/lib/pipeline.test.ts`、`tracking.test.ts`。

## 擴充

新增節點：繼承 `Node`，設定 `type`、`category`、`timing`、`inputs`、`outputs` 與 `Params` 結構，實作 `process`（需要時加上 `check`、`start_sequence`、`end_sequence`、`close`、`provenance`），再加上 `@register`。新的連接埠型別寫在 `types.py`，並附一條 `compatible` 規則。編輯器依 `GET /api/pipeline/nodes` 產生節點清單與表單。

## 相關文件

[追蹤](tracking.md) · [推論](inference-export-weights.md) · [排程器](scheduler.md) · [伺服器與介面](server-and-gui.md)
