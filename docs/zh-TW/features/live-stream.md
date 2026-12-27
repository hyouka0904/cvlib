# 即時串流

在攝影機、網路串流或影片檔播放的同時執行模型，並在瀏覽器顯示標好結果的畫面。

| 檔案 | 職責 |
|---|---|
| [`cvlib/stream.py`](../../../cvlib/stream.py) | `FrameSource`, `LiveStream`, `StreamManager`, `VideoRecorder` |
| [`cvlib/engine/inference.py`](../../../cvlib/engine/inference.py) | `InferenceService.renderer`：畫面 → 標好結果的畫面與結果 |
| [`web/src/pages/Live.tsx`](../../../web/src/pages/Live.tsx) | **即時**頁 |

## 運作方式

一個執行緒讀取來源，只保留最新的一格；另一個執行緒對它執行模型。模型比來源慢時會略過影格，所以延遲維持在大約一次模型執行的時間，不會累積。延遲（`latency_ms`）從讀到影格的那一刻算到標好的畫面完成為止；不包含攝影機內部或網路上的延遲。

| 來源 | 寫法 | 中斷時 |
|---|---|---|
| 攝影機 | 數字（`0`），Linux 上也可用 `/dev/video0` | 重新開啟，最多連續五次 |
| 網路串流 | `rtsp://`, `rtmp://`, `http://`, `https://`, `udp://`, `tcp://` | 同上 |
| 影片檔 | 路徑；以原本的速度播放 | 結束；設定 `loop` 時從頭開始 |

攝影機是**伺服器**上的，不是顯示瀏覽器的那台裝置的。網址中的密碼在狀態裡會隱藏。所有讀取單張圖片的模型都能用，光流也可以（拿一格和前一格比較）。關鍵點模型把整個畫面當作一個實例。需要整部影片的模型（影片分類、影片物件分割）或需要骨架軌跡的模型會被拒絕；追蹤與動作辨識請用 [pipeline](pipelines.md)。

## 指令

```bash
cvlib stream 0 configs/recipes/dfine_s_coco.yaml --weights dfine_s --seconds 30 --output live.mp4 --save live.jsonl
```

`--output` 保持來源的時間：一個畫面會停留到下一個出現。`--save` 為每個處理過的畫面寫一個 JSON 物件。`--frames` 在處理指定數量的畫面後停止，`--loop` 重複播放檔案。最後輸出 JSON 格式的狀態。

## API

| 路由 | 作用 |
|---|---|
| `POST /api/streams` | `{source, recipe, weights, conf, overrides, loop}` → 狀態；最多同時四個（409） |
| `GET /api/streams`, `GET /api/streams/{id}` | 狀態；第二個附上最新的 `result` |
| `GET /api/streams/{id}/video` | 給 `<img>` 用的 Motion JPEG；畫面寬高最多 1280 像素 |
| `GET /api/streams/{id}/picture` | 最新的畫面 |
| `POST /api/streams/{id}/stop`, `DELETE /api/streams/{id}` | 停止；停止並移除 |

狀態包含 `state`（`starting`、`running`、`ended`、`failed`、`stopped`）、`error`、`frames`、`skipped`、`source_fps`、`fps`、`latency_ms`（`mean`、`p95`）與 `model_ms`；最後三項涵蓋最近 120 個畫面。串流在伺服器內執行，隨伺服器結束。擁有[伺服器金鑰](server-and-gui.md)的人都能開啟它的攝影機。

## 測試

[`tests/test_stream.py`](../../../tests/test_stream.py) 涵蓋檔案、會中斷再恢復的模擬攝影機、API 與指令；另有瀏覽器測試觀看一個檔案。測試時沒有實體攝影機或 RTSP 伺服器可用。
