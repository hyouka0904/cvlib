# 開發環境

建立可以開發的工作目錄。只想使用 cvlib，請看[安裝 cvlib](install.md)。

## 需求

- Python 3.10–3.13（開發使用 3.12）與 [uv](https://docs.astral.sh/uv/)。
- 網頁介面需要 Node 20 以上（CI 使用 Node 22）。
- 選用：NVIDIA GPU 與 CUDA 版 PyTorch。包含測試在內，所有東西都能在 CPU 上執行。
- Linux 或 Windows。多 GPU 訓練（DDP）只支援 Linux。

## Python

```bash
git clone https://github.com/hyouka0904/cvlib.git
cd cvlib
uv venv --python 3.12
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # 或 CUDA 版
uv pip install -e ".[dev,export,server,tui]"
```

| 選用套件組 | 加入 | 用途 |
|---|---|---|
| `dev` | pytest, pytest-xdist, ruff, httpx | 測試與程式碼檢查 |
| `server` | FastAPI, uvicorn, websockets, python-multipart | `cvlib serve`、伺服器測試 |
| `tui` | textual, psutil | [終端介面](../features/terminal-interface.md)（`cvlib`）與它的測試 |
| `app` | pywebview，Linux 上另有 PySide6（LGPL），以及 `server` 的內容 | [桌面 APP](../features/desktop-app.md)（`cvlib app`） |
| `export` | onnx, onnxscript, onnxruntime | `cvlib export`、匯出測試（沒裝就略過） |
| `tensorboard` | tensorboard | TensorBoard 紀錄 |

在環境裡執行指令：用 `uv run --no-sync <command>`，或先啟用 `.venv`。

## 網頁介面

```bash
cd web
npm ci
CVLIB_TOKEN=$(cat ~/.cvlib/server_token) npm run dev   # Vite 開發伺服器；轉送 /api 與 WebSocket
```

同時用 `cvlib serve` 啟動 API（`--no-gui` 不提供建置好的介面）。`CVLIB_TOKEN` 是它的金鑰，第一次啟動時寫入 `$CVLIB_HOME/server_token`；API 的位址不是 `http://127.0.0.1:8765` 時用 `CVLIB_SERVER` 指定。能連到 Vite 伺服器的人都會用到這把金鑰，所以請只在這台機器上使用。`npm run build` 會檢查型別並把成品寫到 `cvlib/server/static/`，`cvlib serve` 再從 `/` 提供它。這份成品不進 git。

## 資料與工作目錄

`CVLIB_HOME`（預設 `~/.cvlib`）放資料庫、執行結果、權重、資料集、使用者設定、pipeline、標註檔、上傳檔與快取（[配置](../architecture.md#磁碟上的資料)）。把它指到暫存目錄，就能把實驗分開：

```bash
export CVLIB_HOME=/tmp/cvlib-dev
python scripts/make_synthetic.py $CVLIB_HOME/datasets/synthetic      # 給 CPU 訓練用的小資料集
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke
```

COCO 的 recipe 需要 `$CVLIB_HOME/datasets/coco/{train2017,val2017,annotations}`；`scripts/make_coco_subset.py` 與 `scripts/voc_to_coco.py` 可準備較小或其他的資料集。官方權重在第一次使用時下載到 `$CVLIB_HOME/weights`（[推論與權重](../features/inference-export-weights.md#權重)）。

`CVLIB_GPUS` 限制排程器能分配的 GPU（以逗號分隔的 `nvidia-smi` 編號；空白代表一張都不用）。

想看到有內容的介面，可以用 `cvlib annotate practice` 建立一個已標註的小資料集。

## 產生的設定檔

D-FINE 的模型圖與 recipe、R18 以外的 RT-DETR 模型圖，以及 RTMDet 的 recipe，都由 [`scripts/gen/`](../../../scripts/gen/) 裡的程式產生（用法寫在各程式的說明字串）。請修改產生程式再重新產生，不要直接改 YAML。

## Windows 注意事項

- 只支援單 GPU；在 PowerShell 使用相同的指令。
- 排程器以程序群組停止工作（`cvlib/scheduler/proc.py` 處理兩種平台）。
- OpenCV 能用 H.264（`avc1`）就用它寫影片，否則用瀏覽器無法解碼的 `mp4v`。這時介面會從伺服器逐張顯示畫面。

## 接下來

[測試](testing.md) · [架構](../architecture.md) · [給 AI Agent 的開發規範](../../../AGENTS.md)
