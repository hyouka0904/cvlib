# 測試

如何執行與擴充測試。每次修錯都要附上一個在修正前會失敗的測試。

## Python

```bash
uvx ruff check .                              # 程式碼檢查（每行最長 120 字元，規則與禁用的函式在 pyproject.toml）
uv run --no-sync pytest -n auto               # 平行執行全部測試（pytest-xdist），只用 CPU
uv run --no-sync pytest tests/test_tracking.py -k bytetrack   # 單一檔案／挑選測試
```

- 測試放在 [`tests/`](../../../tests/)，每個領域一個檔案（`test_<area>.py`）；各功能文件列出該功能的測試檔。
- [`tests/conftest.py`](../../../tests/conftest.py) 把 `CVLIB_HOME` 指到暫存資料夾，測試不會碰到你自己的資料；它也讓每個 xdist worker 只用一個 torch 執行緒（N 個 worker × N 個執行緒會比單獨執行更慢），並提供 `synthetic_dataset` 等共用測試資料。
- 缺少選用套件時會略過相關測試：伺服器測試需要 `server` 與 `dev`（`fastapi`、`httpx`），終端介面需要 `tui`（`textual`），匯出測試需要 `export`（`onnxruntime`）。
- 沒有測試會下載權重或資料集。測試使用隨機權重、合成的圖片與影片，以及 `tests/data/` 的資料。多程序（DDP）測試在 Windows 上略過。
- 排程器測試在不需要真實程序時使用假的啟動器，需要時使用真正的 worker。

## 網頁

```bash
cd web
npm run typecheck      # tsc -b, and answers.json is up to date
npm test               # Vitest（jsdom）；測試放在程式旁邊：src/**/*.test.ts(x)
npm run build          # 檢查型別並建置到 cvlib/server/static/
```

軌跡編輯有性質測試（`videoTracks.property.test.ts`）；另有測試檢查程式用到的每個文字鍵在 `en.json` 與 `zh-TW.json` 都存在。

`contract.test.ts` 用所有選項呼叫每個用戶端函式，並把請求和 `src/contract.json`（伺服器的路由）比對。修改路由後請執行 `python scripts/api_contract.py`（在那之前會有一個 Python 測試失敗），並在 `contract.test.ts` 為新的用戶端函式加上一行。回應則和介面的型別核對：`npm run answers` 把型別寫到 `src/answers.json`，[`tests/answers.py`](../../../tests/answers.py) 用它比對 Python 測試與瀏覽器流程收到的每個回應。流程自己造的回應要帶 `web/e2e/base.ts` 的 `MADE_UP` 標頭。需要伺服器選項的測試從那個檔案取得。

## 瀏覽器流程

[`web/e2e/`](../../../web/e2e/) 以 Chromium（Playwright）操作建置好的介面，背後是真正的伺服器、排程器與 CPU 小模型：

```bash
cd web
npm run build
npx playwright install chromium   # 只需一次
npm run e2e                       # E2E_PYTHON、E2E_HOME、E2E_PORT 可改變預設值；E2E_NO_MODELS=1 見下方
```

| 流程 | 檢查什麼 |
|---|---|
| 標註 | 建專案、上傳、畫框、重新載入：畫面與 API 都是同一個框 |
| 佇列 | 從「新實驗」視窗排入的訓練會執行，並能開啟報告 |
| 骨架與動作 | 檢查並執行骨架 pipeline；畫面上的點等於 `poses.jsonl`（平滑後與原始）；辨識動作；頁面上的區段等於下載的 JSONL |
| 影片關鍵點 | 把軌跡送去標註、移動一個點、重新載入：存成人工修正 |
| 自己的模組 | 加入檔案、在模型編輯器使用其中的類別、儲存模型圖 |

伺服器就是[桌面 APP](../features/desktop-app.md) 視窗背後的那一個，開啟方式也相同。瀏覽器主控台出現任何錯誤，流程就算失敗。[`scripts/e2e_home.py`](../../../scripts/e2e_home.py) 準備資料並訓練模型（一到兩分鐘，`web/e2e-home/` 還在就會重用；會下載官方的 YOLOX-tiny 權重）。只有 `flows.spec.ts` 需要模型：設定 `E2E_NO_MODELS=1` 時其他檔案可以立刻開始。

## 手動操作 APP

[`.claude/skills/verify-cvlib/`](../../../.claude/skills/verify-cvlib/SKILL.md) 是給寫程式的 agent 用的 skill，也可以手動使用：它會啟動一個用完即丟的 cvlib（有自己的資料、連接埠和瀏覽器），在圖形介面、CLI 和終端介面逐步執行使用者的操作，並把證據留在 `runs/verify/`。各功能的步驟寫在它的[功能地圖](../../../.claude/skills/verify-cvlib/features/README.md)。支援 Linux、macOS 與 Windows（在 Linux 與 Windows 檢查過）。它用來證明單一修改；需要持續檢查的流程應該寫進 `web/e2e/`。

```bash
.venv/bin/python .claude/skills/verify-cvlib/scripts/control.py replay labels together   # 這些功能的所有步驟
.venv/bin/python .claude/skills/verify-cvlib/scripts/control.py replay all               # 整份地圖
```

在 Windows 上，開頭改成 `.venv\Scripts\python`。

## 各任務的 CPU 回歸測試

每個任務都用合成資料訓練幾步，再評估、預測、匯出，並用在 pipeline 裡：

| 任務 | 測試 |
|---|---|
| 偵測 | `test_train_smoke.py`, `test_yolox.py`, `test_fcos.py`, `test_rtdetr.py`, `test_dfine.py`, `test_rtmdet.py` |
| 實例分割 | `test_instance_seg.py`, `test_mask_rcnn.py` |
| 分類 | `test_classification.py`, `test_pipeline_classify.py` |
| 語意分割 | `test_semantic_seg.py`, `test_pipeline_semseg.py` |
| 關鍵點 | `test_keypoint.py`, `test_simplepose.py`, `test_pipeline_keypoint.py` |
| 追蹤與骨架 | `test_tracking.py`, `test_pose_tracking.py`, `test_pose_association.py` |
| 動作 | `test_action.py`, `test_action_pipeline.py` |
| 所有任務的 ONNX | `test_export.py`, `test_kit_tasks.py` |
| 佇列中的工作（含 Windows）：開始、完成、輸出、失敗、取消、重跑 | `test_pipeline.py`, `test_scheduler.py` |

## 持續整合

[`.github/workflows/ci.yml`](../../../.github/workflows/ci.yml)：

| 工作 | 何時執行 | 內容 |
|---|---|---|
| `changes` | 每次 | 判斷哪些部分有變動（`dorny/paths-filter`） |
| `lint` | Python 有變動 | `uvx ruff check .` |
| `test` | Python 有變動 | 在 Ubuntu（Python 3.12 與 3.10）與 Windows（3.12）執行 pytest，CPU 版 PyTorch，套件組 `dev,export,server,tui`；Ubuntu 分三組、Windows 分六組（它的機器較慢） |
| `web` | `web/` 有變動 | `npm ci`、型別檢查、測試、建置（Node 22） |
| `window` | 任一有變動 | 桌面 APP 的視窗能開啟、顯示這台機器並關閉（[`tests/test_app_window.py`](../../../tests/test_app_window.py)），在 Ubuntu（虛擬螢幕）與 Windows |
| `e2e` | 任一有變動 | 瀏覽器流程分兩台執行：`story`（`flows.spec.ts`，測試前後相依）與 `rest`（其他檔案，不需要訓練好的模型）；失敗時的成品 `browser-flows-<part>` 含有截圖與軌跡的報告，以及工作日誌 |

[`release.yml`](../../../.github/workflows/release.yml) 在沒有 Node.js 的機器上安裝建置好的正式版，用它訓練練習資料集，再把它移除（[何時執行](install.md#製作正式版)）。

[`verify-map.yml`](../../../.github/workflows/verify-map.yml) 在地圖、它的腳本、桌面 APP 或排程器有變動時，或手動啟動時，於 Ubuntu 與 Windows 重播整份[功能地圖](#手動操作-app)。它的 artifact 有每個功能的截圖與日誌。

只改 Markdown、`docs/` 或 `LICENSE` 的推送不會執行 CI。只要文件有變動就會執行 [`docs.yml`](../../../.github/workflows/docs.yml)：以 `tests/test_docs.py` 檢查指令、連結、提到的測試檔與 `DEVELOPMENT.md` 的索引，比對兩種語言，並檢查 `HANDOFF.md` 不超過 150 行，以及功能地圖的段落和 `verify-map.yml` 的清單。推送到 `main` 與 `claude` 會執行；其他分支由它們的 pull request 測試，所以一個 commit 只測一次。

一次執行的所有工作合計不超過 GitHub 對公開專案同時執行的上限 20 個。

**分組。** `CVLIB_SHARD=i/n` 執行 n 組中的第 i 組：依 [`tests/durations.json`](../../../tests/durations.json) 的時間，由長到短把測試分給目前總時間最少的一組（檔案裡沒有的測試算 1 秒）。使用 `SLOW_FIXTURES`（`tests/conftest.py`）所列測試資料的測試留在同一組，同一次執行的 worker 共用它（`_made_once`）。加入較慢的測試後請更新這個檔案：

```bash
CVLIB_RECORD_DURATIONS=1 uv run --no-sync pytest -n auto   # 重寫 tests/durations.json（準備 + 執行）
CVLIB_SHARD=1/3 uv run --no-sync pytest -n auto            # 在自己的電腦執行其中一組
```

## 與參考實作交叉比對

- 追蹤指標與 TrackEval 比對：TrackEval 需要 numpy < 1.24，所以請用它自己的 Python（3.10）環境，透過 [`scripts/check_trackeval.py`](../../../scripts/check_trackeval.py) 執行：

  ```bash
  python scripts/check_trackeval.py --trackeval <TrackEval checkout> --python <venv>/bin/python
  python scripts/check_trackeval.py ... --files synth-000=gt/gt.txt,runs/x/outputs/mot/synth-000.txt
  ```

  `--write-fixture tests/data/trackeval` 更新保存的數字；[`tests/test_tracking_metrics.py`](../../../tests/test_tracking_metrics.py) 不需要 TrackEval 就能核對它們。
- 偵測模型的等價性：`tests/test_fcos.py` 用數值比對 FCOS 與 torchvision；官方檢查點由 `LoadReport`（沒有缺少或多出的參數）與一張範例圖片的偵測結果核對。下載的參考程式碼不可信任：請在它自己的環境執行，絕不匯入 cvlib。

## 人工檢查

- 介面修改：用建置好的介面執行 `cvlib serve`（或 `npm run dev`），用兩種語言點過受影響的頁面，並查看瀏覽器主控台有沒有錯誤。
- 宣稱準確率之前，必須在該資料集上實際評估（`cvlib eval`），並連同來源一起記錄（[評估](../features/evaluation-and-benchmarks.md)）。

## 接下來

[開發環境](setup.md) · [AGENTS.md](../../../AGENTS.md)（完成定義）
