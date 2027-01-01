# 伺服器與網頁介面

FastAPI 伺服器：REST API 在 `/api` 之下、即時更新在 `/api/ws`，React 介面在 `/`。

## 用途與範圍

- 介面只需要一個行程：API、在背景執行緒中執行的[排程器](scheduler.md)迴圈，以及圖片推論。工作是獨立的行程，所以重新啟動伺服器不會停止它們。
- 介面涵蓋整個流程：資料與標註、模型與模型圖編輯器、實驗與比較、推論、pipeline 與追蹤，有英文與繁體中文。
- 狀態：**單一使用者**。每個請求都需要伺服器的金鑰（[見下](#存取控制)）；`current_user` 是為日後多使用者支援保留的接口（使用者編號 1）。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/server/app.py`](../../../cvlib/server/app.py) | `create_app`、`ServerConfig`，工作／目錄／預測路由，WebSocket |
| [`cvlib/server/auth.py`](../../../cvlib/server/auth.py) | `TokenAuth`：伺服器的金鑰；`server_token()` |
| [`cvlib/server/files.py`](../../../cvlib/server/files.py) | `list_folder(path, kind)`：資料夾與檔案的名稱，供選擇檔案使用 |
| [`cvlib/server/annotate_api.py`](../../../cvlib/server/annotate_api.py) | `/api/annotate/...`（[標註](annotation.md)） |
| [`cvlib/server/pipeline_api.py`](../../../cvlib/server/pipeline_api.py) | `/api/pipeline...`、`/api/pipelines...`、`/api/jobs/{id}/tracking...`（[Pipeline](pipelines.md)） |
| [`cvlib/catalog.py`](../../../cvlib/catalog.py) | recipe、模型圖、元件、基準紀錄、權重、跑分表 |
| [`cvlib/server/gui.py`](../../../cvlib/server/gui.py) | `mount_gui`：把建置好的介面掛在 `/`，伺服器中唯一知道介面的部分 |
| [`cvlib/projects.py`](../../../cvlib/projects.py) | 每種專案提供什麼：格式、適用的模型、第一份 recipe；供指令使用，也透過 `GET /annotate/options` 供介面使用 |
| [`cvlib/server/system.py`](../../../cvlib/server/system.py) | GPU（nvidia-smi 或 torch）、CPU 與磁碟狀態 |
| [`cvlib/server/compress.py`](../../../cvlib/server/compress.py) | `Compress`：對已知長度的文字回應使用 gzip |
| [`cvlib/server/scenes_api.py`](../../../cvlib/server/scenes_api.py) | `/api/scenes...`、`/api/shape`（[3D 場景](scenes.md)） |
| [`web/`](../../../web/) | 介面（Vite、React、TypeScript）；[`src/lib/http.ts`](../../../web/src/lib/http.ts) 是它通往伺服器的唯一途徑 |

## API

| 範圍 | 路由 |
|---|---|
| 系統 | `GET /health`, `GET /system` |
| 目錄 | `GET /recipes`、`GET /recipes/{ref}`、`POST /recipes`（衍生）、`GET /graphs`、`GET /graphs/{ref}`、`POST /graphs`（儲存）、`POST /graph/validate`、`GET /components`、`GET /weights`、`GET /benchmarks`、`GET /leaderboard`、`POST /leaderboard/run`（排入多個模型的評估） |
| 比較 | `GET /compare`、`GET /compare/export`（[比較報告](comparison-report.md)） |
| 實驗組 | `GET /studies`、`POST /studies`、`GET /studies/parts`、`POST /studies/check`、`GET /studies/{id}`、`GET /studies/{id}/export`、`POST /studies/{id}/cancel`（[實驗設計](experiment-design.md)） |
| 分析 | `GET /analysis/options`、`POST /analysis`、`GET /analysis/{id}`、`POST /analysis/{id}/figure`、`GET /compare/samples`、`POST /explain`、`POST /explain/parts`（[模型分析](model-analysis.md)）；`POST /preview`（[資料探索](data-exploration.md)） |
| 外部模型 | `GET /external`、`POST /external`、`POST /external/check`、`GET /external/options`（各任務：`runs`、`formats`、`nms`、`resize`）、`GET /external/data`、`GET /external/template`（[外部模型](external-models.md)） |
| 3D 場景與檔案 | `/scenes…`、`/colmap`、`/shape`（[3D 場景](scenes.md#api)） |
| 工作 | `GET /jobs`、`POST /jobs`、`POST /sweeps`、`GET /jobs/{id}`（含 `command`、recipe 的模型任務 `task`，以及工作已寫出的報告檔 `artifacts`；訓練另有 `checkpoint`，即最佳或最後的權重）、`POST /jobs/{id}/{action}`（cancel / pause / resume）、`GET /jobs/{id}/log`、`/metrics`、`/result`、`/files/{name}`、`/pictures/{name}`（一項輸出的圖片；輸出是一張圖片或一個資料夾） |
| 分類報告 | `GET /jobs/{id}/classification`（混淆矩陣、各類別數量、每張驗證圖片的預測；`include_predictions=false` 省略預測）、`GET /jobs/{id}/classification/samples/{index}`（某個預測的圖片） |
| 分割報告 | `GET /jobs/{id}/segmentation`（指標、各類別 IoU、mIoU 規則、每張驗證圖片的分數；`include_samples=false` 省略各圖片）、`GET /jobs/{id}/segmentation/samples/{index}/{kind}`（PNG：`image`、`gt`、`pred`、`error`、`overlay`） |
| 關鍵點報告 | `GET /jobs/{id}/keypoints`（整體與各關鍵點的 PCK、PCK 規則、框的來源、有設定時的 OKS 與 sigma、每個驗證實例；`include_samples=false` 省略各實例）、`GET /jobs/{id}/keypoints/samples/{index}/image`（某個樣本的原圖） |
| 動作報告 | `GET /jobs/{id}/classification`，`task: "action"`：每個視窗一個預測，附骨架工作、軌跡與影格（[詳細說明](action-recognition.md#訓練與指標)） |
| 動作 | `GET /pose-jobs`、`/annotate/datasets/{id}/actions…`、`/annotate/actions/…`、`GET /jobs/{id}/tracking/actions`、`GET /jobs/{id}/actions`（[詳細說明](action-recognition.md#api)） |
| 推論 | `POST /predict`（分類器回覆 `classification`，分割模型回覆 `segmentation`：類別的像素比例與彩色遮罩；兩者都沒有偵測；關鍵點模型接受可選的 `boxes` 欄位，JSON `[[x, y, w, h], ...]`，並回覆每個框的 `keypoints` 與 `skeleton`）、`POST /uploads` |
| 即時串流 | `POST /streams`、`GET /streams`、`GET /streams/{id}`、`/video`（Motion JPEG）、`/picture`、`POST /streams/{id}/stop`、`DELETE /streams/{id}`（[詳細說明](live-stream.md#api)） |
| 標註 | `/annotate/projects…`（`task`：`detect`、`classify`、`semantic_seg`、附 `skeleton` 的 `keypoint`、`action`、`rotated`、`ocr`、`anomaly`、`panoptic` 或 `vos`）、`GET /annotate/skeleton-templates`、`GET /annotate/options`（各任務：`import_formats`、`export_formats`、`train_tasks`、`prelabel_tasks`、`train_recipe`、`prelabel_recipe`、`own_model_only`、`analyze`、`readiness`；另有 `practice` 與 `close_weights`）、`/annotate/datasets…`（項目清單附有每張圖片已接受與待確認的 `tags`）、`/annotate/items…`（語意分割：`GET/PUT /annotate/items/{id}/mask?layer=label|pending`，zlib 位元組，附 `X-Width`／`X-Height`；`GET …/mask.png`；`POST …/assist`：點選或框選處的物件，以遮罩表示，或用 `shape` 指定框、多邊形或旋轉框；全景：`PUT …/segments`；影片中的物件：`GET/POST …/mask-frames`、`GET/PUT/DELETE …/frame/{n}/mask`；影片中的關鍵點：`GET /annotate/items/{id}` 與 `PUT …/annotations` 的 `?frame=`、`GET …/keypoint-frames`、`POST …/tracks`、`POST /annotate/datasets/{id}/poses`）、`/annotate/snapshots/{id}/train` |
| Pipeline 與追蹤 | `/pipeline/nodes`, `/pipeline/templates`, `/pipeline/validate`, `/pipeline/run`, `/pipelines/{name}`, `/jobs/{id}/tracking…` |

所有路徑都在 `/api` 之下。伺服器執行時，FastAPI 自動產生的文件在 `/docs`。

**設定的編號。** recipe 與模型圖以 `builtin/<path>`（專案的 `configs/`）或 `user/<path>`（`$CVLIB_HOME/configs`）指定。介面只把修改過的模型圖與衍生的 recipe 寫到 `user/`；內建檔案絕不更動。

**WebSocket `/api/ws`。** 伺服器推送 `{"type": "jobs"}`（有變動的工作列）、`{"type": "metrics"}`（所關注工作的新數值）與 `{"type": "gpus"}` 訊息。用戶端傳送 `{"watch": {"<job id>": <last metric id it has>}}`，最多 20 個工作。

## 網頁介面

```text
web/src/
├── App.tsx          路由
├── pages/           每頁一個檔案（見下表）
├── components/      Layout, Chart, NewJobDialog, SchemaForm, Tour（導覽）, CommandPalette, …
├── lib/             api（fetch + TanStack Query）, live（WebSocket）, graph / editor, annotate, editing（從載入到
│                    最後一次存檔的標註，所有標註編輯器共用）, video, pipeline, tracking, theme, format, useJobMetrics
└── locales/         en.json, zh-TW.json
```

| 路由 | 頁面 |
|---|---|
| `/` | 總覽 |
| `/data`, `/data/:id`, `/annotate/:id` | 資料集、資料集詳情、標註 |
| `/models`, `/models/*`, `/components`, `/editor` | recipe 與模型圖、模型詳情、元件庫、模型圖編輯器 |
| `/experiments`, `/experiments/:id`, `/compare` | 工作清單、工作詳情（指標、日誌、錯誤）、比較 |
| `/inference` | 圖片推論與影片預測工作，使用公開模型或在這裡訓練的模型（`?job=ID`） |
| `/live` | 在攝影機、網路串流或播放中的影片上執行模型（[即時串流](live-stream.md)） |
| `/pipelines`, `/pipelines/edit/:name`, `/tracking/:id` | pipeline 清單、pipeline 編輯器、追蹤結果檢視 |
| `/settings` | 語言、主題、導覽 |

使用的函式庫：React Router、TanStack Query、React Flow（模型圖與 pipeline 編輯器）、ECharts、zustand、yaml。

## 執行

```bash
uv sync --extra server
cvlib serve                     # 印出 http://127.0.0.1:8765/?token=…
```

選項：`--host`、`--port`、`--db`、`--reserve`、`--max-cpu-jobs`、`--others-mb`、`--ignore-others`、`--no-scheduler`、`--no-gui`、`--no-token`、`--own-modules`、`--infer-device`、`--sam` 與 `--sam-weights`（遮罩編輯器的智慧選取）。

已有別的程式在執行佇列時（[排程器](scheduler.md#每個佇列一個排程器)），伺服器會顯示佇列，並把排程留給該程式。

### 存取控制

同一台機器的所有使用者都能連到它的 `127.0.0.1`，所以伺服器只回應帶有金鑰的請求，否則回覆 401；頁面、API 文件與 WebSocket 也一樣。金鑰只產生一次，存放在 `$CVLIB_HOME/server_token`，只有擁有者能讀取。

- 瀏覽器：開啟 `cvlib serve` 印出的網址，或在要求金鑰的頁面輸入。之後它會存在 cookie（`HttpOnly`、`SameSite=Strict`）中，並從網址移除。
- 程式：`curl -H "Authorization: Bearer $(cat ~/.cvlib/server_token)" http://127.0.0.1:8765/api/health`
- 要更換金鑰，刪除該檔案並重新啟動伺服器。`--no-token` 會回應任何能連到該連接埠的人。
- 金鑰不是加密：從別台機器連線請使用 SSH 通道（`ssh -L 8765:127.0.0.1:8765 <host>`）。
- 新建的 `$CVLIB_HOME` 是私有的（權限 0700）。既有的資料夾能被別人讀取時，`cvlib serve` 與 `cvlib daemon start` 會提醒，但不更動它。

### 選擇伺服器所在機器上的檔案

路徑欄位旁的「瀏覽…」列出伺服器所在機器的資料夾（`GET /api/files?path=&kind=`）：只有名稱，不含隱藏檔，檔案依 `kind`（`folder`、`image`、`video`、`media`、`python`、`weights`、`data`、`any`）篩選。回應包含 `path`、`parent`、`separator`、`folders`、`files`、`more`（超過 2000 項時截斷）與 `places`；無法讀取的資料夾回覆 422。使用 `--no-token` 且別台機器能連到的伺服器會拒絕（403）。在這台電腦的[桌面 APP](desktop-app.md) 中，這個按鈕改為開啟系統的檔案視窗。

第一次使用與安裝：

- 總覽頁顯示四個步驟（`FirstSteps.tsx`）。`GET /api/first-steps` 說明完成了哪些（[`cvlib/first_steps.py`](../../../cvlib/first_steps.py)，與終端的 `/guide` 是同一條規則）：有專案放了資料、排入過訓練、有訓練完成、比較中出現過完成的訓練。導覽的最後一步會指向這張卡片。
- `POST /api/annotate/practice` 建立一次練習資料集並回傳它。
- `GET /api/install` 說明這份 cvlib 是否由[安裝程式](../guides/install.md)安裝，`GET /api/install/latest` 查詢最新版本，`POST /api/install {action: update|add|remove, package}` 在背景執行 `cvlib self …`；結果在 `GET /api/install`。

### 速度

- **啟動**：載入 `cvlib.server` 不需要 PyTorch。頁面、`/api/health`、`/api/system` 與 `/api/jobs` 立即回應；第一個其他請求會載入模型程式碼（`app.py` 的 `_load_modules`）並等待它完成。請求需要且會載入 PyTorch 的模組應列在其中：兩個請求不能同時匯入同一個模組。
- **傳輸**：1 KB 以上的程式與 JSON 以 gzip 傳送；圖片、串流與檔案片段照原樣傳送。`assets/` 的檔名含有內容雜湊，所以瀏覽器會保留它們；`index.html` 每次都會重新詢問。
- **頁面**：介面的每一頁都是獨立的檔案（[`App.tsx`](../../../web/src/App.tsx) 的 `lazy`），圖表與 3D 隨著需要的頁面載入。更新期間一直開著的頁面會要求已不存在的檔案；這時它會自動載入新版本一次。

### 伺服器與介面分離

介面只透過 HTTP API 與 WebSocket 認識伺服器，伺服器的程式碼只有 `gui.py` 知道介面（[D52](../design/decisions.md#d52-伺服器與介面只在-api-相接)）：

- 任務的規則（格式、適用的模型、第一份 recipe）由伺服器提供；介面沒有另一份副本。
- [`web/src/contract.json`](../../../web/src/contract.json) 列出每個路由與其參數和欄位。它由 [`scripts/api_contract.py`](../../../scripts/api_contract.py) 寫出；修改路由後請執行它。過期時 `tests/test_contract.py` 會失敗，`web/src/lib/contract.test.ts` 則以它核對介面的每個請求。回應的欄位在 `web/src/answers.json`，由介面的型別產生，並和真正的回應核對（[測試](../guides/testing.md#網頁)）。
- `cvlib serve --no-gui` 只提供 API。任何網頁伺服器都可以提供 `cvlib/server/static/` 的檔案：對不認得的路徑回覆 `index.html`，並把 `/api`（含 WebSocket `/api/ws`）轉給 `cvlib serve`，加上 `Authorization: Bearer <key>`。這時要由該網頁伺服器決定誰能進入。`VITE_API_BASE=/other/path npm run build` 會建置出在另一個路徑下發出請求的介面。

開發介面時同樣需要金鑰：[開發環境設定](../guides/setup.md#網頁介面)。`npm run build` 把成品寫到 `cvlib/server/static/`（git 忽略）；沒有成品時 `/` 只顯示簡短的文字提示。設定細節見[開發環境設定](../guides/setup.md)。

## 測試

Python：[`tests/test_server.py`](../../../tests/test_server.py)、[`tests/test_service.py`](../../../tests/test_service.py)（金鑰）、[`tests/test_annotate_api.py`](../../../tests/test_annotate_api.py)、[`tests/test_server_pipeline.py`](../../../tests/test_server_pipeline.py)（FastAPI `TestClient`）。網頁：Vitest 檔案與程式碼放在一起（`web/src/**/*.test.ts(x)`）。見[測試](../guides/testing.md)。

## 擴充

- 新路由：加到相關的 router，輸入無效時使用 `HTTPException(422, …)`，並在 `web/src/lib/api.ts` 加上有型別的呼叫。
- 新頁面：在 `pages/` 加入元件、在 `App.tsx` 加入路由、在 `components/nav.ts` 加入導覽項目，並在兩個語言檔加入文字。

## 相關文件

[桌面 APP](desktop-app.md) · [終端介面](terminal-interface.md) · [排程器](scheduler.md) · [標註](annotation.md) · [Pipeline](pipelines.md) · [USAGE.md](../USAGE.md)
