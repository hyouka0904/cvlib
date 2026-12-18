<div align="center">

# cvlib

**重現物件偵測論文、在同一套基準下比較，再拿自己的資料標註與訓練，全部在同一個地方完成。**

[![CI](https://github.com/hyouka0904/cvlib/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hyouka0904/cvlib/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Platforms](https://img.shields.io/badge/platform-Linux%20%7C%20Windows-lightgrey)

[English](README.md) · 繁體中文

<img src="docs/images/overview.webp" alt="cvlib 總覽頁：快速推論、基準排行榜與實驗佇列" width="900">

</div>

> [!NOTE]
> 早期開發中。各模型都能載入官方權重，但 cvlib 尚未自行驗證 COCO 精度，
> 排行榜上顯示的是論文數字，並標為「待驗證」。

## 為什麼是 cvlib

偵測框架負責訓練、標註工具負責標註，兩者通常只靠匯出檔案銜接。cvlib 把整個循環放在同一個程式裡：

**設計模型 → 訓練 → 與論文比較 → 標註資料 → 用自己的模型預標 → 看它錯在哪 → 再訓練**

- **純 PyTorch**：不需編譯擴充、沒有自訂 CUDA 運算子，Linux 與 Windows 都能跑。
- **模型即圖**：架構是 YAML 圖，可在流程圖編輯器裡修改。
- **數字可追溯**：每筆結果都記錄 git commit、recipe 雜湊與硬體；論文 AP 與自行驗證的 AP 分開呈現。
- **安裝簡單**：`pip install` 後 `cvlib serve` 即可，不需 Docker 或資料庫伺服器。

## 功能

<table>
<tr>
<td width="50%" valign="top">

**元件編輯器**<br>
拖曳元件、連線，通道數、步幅與參數量隨輸入即時更新。存檔後可沿用既有 recipe 直接訓練。

<img src="docs/images/editor.webp" alt="元件編輯器顯示 YOLOX 圖">

</td>
<td width="50%" valign="top">

**標註**<br>
圖片支援框與多邊形；影片以關鍵影格加內插的軌跡標註。可用自己的模型預標後逐一接受或拒絕，匯出 COCO / YOLO / VOC / MOT。

<img src="docs/images/annotate.webp" alt="標註編輯器中的多邊形與框">

</td>
</tr>
<tr>
<td colspan="2" valign="top">

**AP 去哪了**<br>
每次訓練結束後，cvlib 會把損失的 AP50 拆成類別錯誤、定位、重複、背景誤判與漏偵（參考 TIDE 的概念）。
在資料集上，同樣的分析會在圖片與影片影格中標出誤報與漏標。

<img src="docs/images/errors.webp" alt="錯誤分析：修正各類錯誤可獲得的 AP50">

</td>
</tr>
</table>

| | |
| --- | --- |
| **訓練** | 有效批次規劃與梯度累積、AMP、EMA、warmup + cosine / multi-step / flat-cosine、mosaic / mixup 與 DETR 式增強、續訓、Linux 上的 DDP |
| **實驗佇列** | 依優先序在空閒 GPU 上啟動，重啟後保留並續訓；暫停、取消、超參數掃描；即時曲線與日誌 |
| **基準測試** | COCO 評估、錯誤分析、參數量、GFLOPs 與延遲，從保存的紀錄產生 Markdown 表格 |
| **部署** | 匯出 ONNX 並以 onnxruntime 核對 |
| **介面** | 英文與繁體中文、深色與淺色主題、指令面板（Ctrl+K）、新手引導、手機監看介面 |

## 模型

| 系列 | 型號 | 論文 COCO AP | 官方權重 |
| --- | --- | --- | --- |
| [YOLOX](https://arxiv.org/abs/2107.08430) | nano · tiny · s · m · l · x | 25.8 – 51.1 | ✅ 所有張量對齊 |
| [RTMDet](https://arxiv.org/abs/2212.07784) | tiny · s · m · l · x | 41.1 – 52.8 | ⏳ 參數名稱沿用 MMDetection，尚未下載 |
| [FCOS](https://arxiv.org/abs/1904.01355) | R50-FPN | 39.2 | ⏳ 數值與 torchvision 一致，尚未下載 |
| [RT-DETR](https://arxiv.org/abs/2304.08069) | R18 · R34 · R50-M · R50 · R101 | 46.5 – 54.3 | ✅ 所有張量對齊 |
| [D-FINE](https://arxiv.org/abs/2410.13842) | N · S · M · L · X | 42.8 – 55.8 | ✅ 所有張量對齊 |

各型號數字與出處見 [`benchmarks/paper.yaml`](benchmarks/paper.yaml)。

**實例分割（圖片）。** YOLOX-Seg（`yolox_seg`）在 YOLOX 上加了 YOLACT 式的原型遮罩。
它是 cvlib 自己的基準模型，沒有官方權重；Mask AP 與 Box AP 分開回報。
整個流程都能在 GUI 完成：polygon 標註 → 選模板 → 編輯模型圖 → 排入佇列 → 看 Mask AP →
預標註 → 修正。說明見 [Instance segmentation](docs/USAGE.md#instance-segmentation)。

## 安裝

需要 Python 3.10–3.13 與 [uv](https://docs.astral.sh/uv/)（用一般的 `pip` 也可以）：

```bash
git clone https://github.com/hyouka0904/cvlib.git
cd cvlib
uv venv --python 3.12
uv pip install -e ".[server]"
```

建置一次網頁介面（需 Node 20 以上）：

```bash
cd web && npm ci && npm run build && cd ..
```

其他 extras：`export`（ONNX）、`tensorboard`、`dev`（測試與 lint）。

## 快速開始

啟動介面並開啟 http://127.0.0.1:8765。第一次進入會有簡短的新手引導，也可以直接跳過：

```bash
cvlib serve
```

用官方 YOLOX-S 權重偵測物件（第一次使用時自動下載）：

```bash
cvlib predict configs/recipes/yolox_s_coco.yaml image.jpg --weights yolox_s --output out.jpg
```

在 CPU 上用小型合成資料集訓練，約一分鐘：

```bash
python scripts/make_synthetic.py ~/.cvlib/datasets/synthetic
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke
```

評估、基準測試、佇列、標註、匯出與快捷鍵請見 **[docs/USAGE.md](docs/USAGE.md)**（英文）。

> [!WARNING]
> 目前還沒有登入機制。請保留預設的 `127.0.0.1`，或透過 SSH 通道連到遠端伺服器。

## 文件

| | |
| --- | --- |
| [docs/USAGE.md](docs/USAGE.md) | 所有指令、介面、標註快捷鍵、ONNX 輸出格式（英文） |
| [docs/COMPARISON.md](docs/COMPARISON.md) | 與 mmdetection、detectron2、CVAT、Label Studio 等專案的比較 |
| [docs/PLAN.md](docs/PLAN.md) | 設計與路線圖 |
| [benchmarks/](benchmarks/README.md) | 基準規則與結果表 |

## 授權

[Apache License 2.0](LICENSE)，第三方聲明見 [NOTICE](NOTICE)。官方權重沿用其各自的授權。
