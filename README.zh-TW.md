<div align="center">

# cvlib

**重現物件偵測論文、在同一套基準下比較、追蹤影片中的物件，再拿自己的資料標註與訓練，全部在同一個地方完成。**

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
- **安裝簡單**：一行指令或 Windows 安裝檔，不需 Docker 或資料庫伺服器。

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
圖片支援框、多邊形、旋轉框、遮罩、關鍵點、文字與瑕疵；影片支援軌跡與物件遮罩。點一下物件就能圈出來（Segment Anything），
也可用自己的模型預標後逐一接受或拒絕，匯出 COCO / YOLO / VOC / MOT 等格式。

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
<tr>
<td width="50%" valign="top">

**Pipeline**<br>
把影片、訓練好的偵測或分割模型、追蹤器、視覺化與輸出，用有型別的連接埠接成一張圖。
存成 YAML 後可從命令列執行，或排入佇列。

<img src="docs/images/pipeline.webp" alt="Pipeline 編輯器：影片、偵測模型、ByteTrack、視覺化與輸出">

</td>
<td width="50%" valign="top">

**多目標追蹤**<br>
任何偵測模型都能接 SORT 與 ByteTrack。HOTA、MOTA、IDF1 等指標與 TrackEval 一致；
每個 ID 切換與遺失的軌跡都會列出，點一下就跳到該影格。軌跡可送進標註編輯器修正，再匯出 MOTChallenge 資料集。

<img src="docs/images/tracking.webp" alt="追蹤結果：帶 ID 與軌跡線的影片、軌跡表與錯誤列表">

</td>
</tr>
</table>

| | |
| --- | --- |
| **訓練** | 有效批次規劃與梯度累積、AMP、EMA、warmup + cosine / multi-step / flat-cosine、mosaic / mixup 與 DETR 式增強、續訓、Linux 上的 DDP |
| **追蹤** | SORT、ByteTrack（預設）；偵測結果依影片快取，比較追蹤器時不必重跑模型；偵測、追蹤與視覺化分開計時 |
| **終端介面** | 在 SSH 裡打 `cvlib`：彩色顯示 GPU、佇列、曲線與指令；連線中斷後訓練會繼續 |
| **桌面 APP** | `cvlib app` 以獨立視窗開啟介面，可用於這台電腦或以 SSH 連到實驗室主機（[說明](docs/features/desktop-app.md)） |
| **自己的訓練流程** | 內建任務可以加入自己的損失與指標；也能用自己的資料、訓練步驟、優化器與評估做內建任務以外的實驗；排隊前先用一批資料試跑（[說明](docs/features/own-training.md)） |
| **自己的模組** | 你檔案裡的一般 `nn.Module` 類別可直接當模型編輯器的元件；每次訓練都保存當時的程式碼（[說明](docs/features/own-modules.md)） |
| **實驗佇列** | 依優先序在空閒 GPU 上啟動，重啟後保留並續訓；暫停、取消、超參數掃描（例如 SORT vs ByteTrack）；即時曲線與日誌 |
| **實驗設計** | 多個隨機種子、拿掉節點／損失／增強的消融實驗、提前停止、信賴區間與檢定；表格可匯出 LaTeX、Markdown、CSV（[說明](docs/features/experiment-design.md)） |
| **模型分析** | 哪些樣本變好或變差、對雜訊／模糊／天氣／壓縮的抵抗力、特徵分布圖、Grad-CAM 與注意力、可匯出 PNG、SVG、PDF 的對照圖（[說明](docs/features/model-analysis.md)） |
| **微調** | ViT 骨幹可載入 DINO 與 DINOv2 權重並接上任何 head；LoRA 與蒸餾適用於內建和自己的模型（[說明](docs/features/fine-tuning.md)） |
| **訓練前檢查** | 預覽增強後的輸入與標註；找出訓練與驗證資料的重複、離群的圖、接下來值得標註的圖；訓練時間與記憶體花在哪裡（[說明](docs/features/data-exploration.md)） |
| **3D 場景** | 從 COLMAP 或 `transforms.json` 匯入照片與相機，或用 COLMAP 估計；檢查相機、固定測試視角；並排檢視點雲、網格與 Gaussian splatting；PSNR、SSIM、LPIPS、Chamfer、F-score（[說明](docs/features/scenes.md)） |
| **外部模型** | 匯入別處的預測結果或執行 ONNX 檔，用同一套評估程式計分，和自己的模型並排（[說明](docs/features/external-models.md)） |
| **比較報告** | 並排準確率、速度、大小和錯誤類型，並指出資料、輸入尺寸、訓練設定和硬體的差異；可匯出 Markdown 和 CSV（[說明](docs/features/comparison-report.md)） |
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

**影像分類。** 單標籤分類的 ResNet-18（`resnet18_cls`，可載入 torchvision ImageNet 權重）：
在分類專案中為整張圖選類別，從資料集頁排程訓練，查看 Top-1、macro F1、混淆矩陣與誤判影像，
再用模型預標註並修正。Pipeline 可分類整張圖，或分類偵測器的每個框（偵測 → 裁切 → 分類）。
說明見 [Image classification](docs/USAGE.md#image-classification)。

**語意分割。** ResNet-18 加 FPN 解碼器（`resnet18_seg`）做逐像素分類：在遮罩編輯器用多邊形塗類別
（未標註像素一律忽略），訓練後查看 mIoU、像素準確率、各類別 IoU 與每張圖的錯誤像素，再用模型預標註、
只修正需要的像素。遮罩以原始解析度連同類別對照表匯入匯出；`segment-images` Pipeline 輸出類別遮罩與
彩色疊圖。說明見 [Semantic segmentation](docs/USAGE.md#semantic-segmentation)。

**關鍵點估計。** Top-down 2D 關鍵點，以 ResNet-18 加熱圖頭（`resnet18_kpt`）實作。人體關鍵點（COCO 17 點）
可直接使用官方權重（`simplepose_r18_coco`、`simplepose_r50_coco`）。先從範本或自訂建立骨架
（依序的點名稱、連線、左右對），再標註框與點，並逐點設定可見度。訓練後可查看逐關鍵點 PCK，以及每張圖的
真值、預測與誤差線。預標註後可逐點接受、拒絕或拖曳修正。`detect-keypoints` Pipeline 串接偵測器與關鍵點
模型，以原圖像素輸出骨架疊圖與 JSON。說明見 [Keypoint estimation](docs/USAGE.md#keypoint-estimation)。

**影片骨架追蹤。** `track-keypoints` Pipeline 以 ByteTrack 或 SORT 追蹤每個物件，並在每個偵測到它的幀估計
關鍵點。輸出帶 Track ID 的骨架影片，以及每幀一行的 JSON，可依 ID 讀回成關鍵點時間序列（CSV、JSON 或
NumPy）。遺失的幀維持空白，不會補值。說明見 [Video pose tracking](docs/USAGE.md#video-pose-tracking)。

**骨架式動作辨識。** 在追蹤結果頁標註軌跡的動作時間區段，以依來源影片切分的資料在 CPU 上訓練輕量的時間卷積網路，
並可從每個錯分視窗跳回來源影片。`recognize-actions` Pipeline 再替另一份骨架追蹤結果的每條軌跡標出動作、時間範圍
與分數，可在影片上查看並下載 CSV 或 JSON Lines。已用合成影片驗證，並以真實影片做過一輪小規模
驗收（[結果](benchmarks/real_action/RESULTS.md)）。說明見
[Skeleton action recognition](docs/USAGE.md#skeleton-action-recognition)。

**更多任務。** 每項任務一個已發表的模型，在同一套頁面訓練、評估與推論：多標籤分類、影像檢索、異常偵測、單圖深度、光流、
影片分類、雙人互動、旋轉框、全景分割、分割加深度、文字辨識、影片物件分割與 3D 人體姿態。目前只確認在小資料上能執行，
尚未復現論文準確率。見[任務套件](docs/features/task-kits.md#tasks)。

**即時串流。** 在攝影機、RTSP 串流或播放中的影片上執行模型，並在瀏覽器觀看結果。見[即時串流](docs/features/live-stream.md)。

**追蹤。** 在合成影片上以訓練好的 YOLOX-Tiny 權重實測（CPU，非官方基準）：
ByteTrack HOTA 79.4 / IDF1 89.4，SORT 68.6 / 68.7。見
[`benchmarks/tracking_synthetic.md`](benchmarks/tracking_synthetic.md) 與
[Multi-object tracking](docs/USAGE.md#multi-object-tracking-and-pipelines)。

## 安裝

Linux（SSH 連線也可以），不需要先裝 Python、Node.js，也不需要管理員權限：

```bash
curl -LsSf https://github.com/hyouka0904/cvlib/releases/latest/download/install.sh | sh
```

Windows：從 [Releases](https://github.com/hyouka0904/cvlib/releases) 下載 `cvlib-setup.exe`，或在 PowerShell 執行：

```powershell
irm https://github.com/hyouka0904/cvlib/releases/latest/download/install.ps1 | iex
```

第一個正式版發布後才能這樣安裝；在那之前請使用[原始碼版本](docs/guides/setup.md)。選項、更新、加裝套件與移除見
[Installing cvlib](docs/guides/install.md)。

## 快速開始

打開終端介面，SSH 連線也可以用。離開（`q`）後訓練會繼續，`?` 列出快捷鍵：

```bash
cvlib
```

打開桌面 APP。選擇這台電腦，或以 SSH 連到另一台；首頁會帶你從資料走到第一次比較，並附小型練習資料（終端介面輸入
`/guide` 也有）：

```bash
cvlib app
```

也可以改用瀏覽器，開啟這個指令印出的網址：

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

用訓練好的偵測模型追蹤影片，並以 MOTChallenge 標準答案評估：

```bash
cvlib track run video.mp4 --recipe recipe.yaml --weights best.pt --tracker bytetrack --gt gt/gt.txt
```

評估、基準測試、佇列、標註、追蹤、Pipeline、匯出與快捷鍵請見 **[docs/USAGE.md](docs/USAGE.md)**（英文）。

> [!NOTE]
> `cvlib serve` 印出的網址帶有你的金鑰，同一台主機的其他人進不來。要連到遠端主機請用桌面 APP 或 SSH 通道。

## 文件

| | |
| --- | --- |
| [docs/USAGE.md](docs/USAGE.md) | 所有指令、介面、標註快捷鍵、ONNX 輸出格式（英文） |
| [docs/COMPARISON.md](docs/COMPARISON.md) | 與 mmdetection、detectron2、CVAT、Label Studio 等專案的比較 |
| [docs/PLAN.md](docs/PLAN.md) | 設計與路線圖 |
| [benchmarks/](benchmarks/README.md) | 基準規則與結果表 |

## 開發者文件

架構、各模組文件、開發環境與測試指南、技術決策，請從 **[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)**（英文）開始。
修改程式時的文件規範與完成條件見 [AGENTS.md](AGENTS.md)。

## 授權

[Apache License 2.0](LICENSE)，第三方聲明見 [NOTICE](NOTICE)。官方權重沿用其各自的授權。
