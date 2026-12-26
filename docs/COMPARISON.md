# cvlib 與相似專案比較

> 調查日期：2026-12-18，星數與狀態取自當日 GitHub 搜尋結果。2026-12-26 補上原本漏掉的 Geti 與 Ultralytics Platform，並更新 cvlib 的現況。
> 只讀了各專案公開的 README 與文件；沒有執行或複製任何程式碼。GPL / AGPL 專案（X-AnyLabeling、Ultralytics、mmyolo）只拿來參考功能，不參考實作。

## 調查對象

| 類別 | 專案 | 授權 | 星數 | 定位 |
| --- | --- | --- | --- | --- |
| 偵測框架與基準 | open-mmlab/mmdetection | Apache-2.0 | 33k | 模組化偵測工具箱，模型庫最大 |
| | facebookresearch/detectron2 | Apache-2.0 | — | Meta 的偵測 / 分割框架 |
| | PaddlePaddle/PaddleDetection | Apache-2.0 | 14.5k | Paddle 生態的偵測工具箱，含 RT-DETR |
| | LibreYOLO/libreyolo | MIT | 1.1k | MIT 授權的 YOLO 函式庫 |
| | lyuwenyu/RT-DETR | Apache-2.0 | — | RT-DETR / RT-DETRv2 官方實作 |
| 標註到訓練一條龍 | open-edge-platform/geti（Intel） | Apache-2.0 | — | 標註、訓練、最佳化、部署在同一個程式；Windows 程式或 Docker |
| | Ultralytics Platform | 雲端服務 | — | 標註、雲端 GPU 訓練、匯出、部署在同一個網站 |
| 錯誤分析 | dbolya/tide | MIT | 756 | 把 AP 損失拆成錯誤類型（ECCV 2020） |
| 標註 | cvat-ai/cvat | MIT | 17k | 網頁標註平台：影像、影片、3D，多人協作 |
| | HumanSignal/label-studio | Apache-2.0 | 29k | 多模態標註平台 |
| | CVHub520/X-AnyLabeling | GPL-3.0 | 11k | 桌面標註工具，整合大量 AI 模型 |
| | microsoft/VoTT | MIT | 4.4k | 已停止維護的 Electron 標註工具 |
| 視覺化模型編輯 | zaina-ml/ml_forge | MIT | 429 | 節點編輯器，生成並執行分類模型的訓練程式 |
| | dsgiitr/DL-Playground | MIT | 31 | 網頁版神經網路設計工具 |

## 誰涵蓋哪一段

「標註和訓練在同一個程式裡」**不是 cvlib 獨有的**：Geti 和 Ultralytics Platform 都做到了，而且更成熟。這份文件原本寫「沒有一個專案同時涵蓋」，那是漏查的結果。

其他專案只做其中一段：

- 框架類（mmdetection、detectron2）：有訓練和評估，沒有 GUI、標註和排程器。
- 標註類（CVAT、Label Studio、X-AnyLabeling）：有標註和 AI 預標，但訓練要在別處進行，標完要匯出再搬過去。
- 視覺編輯類（ml_forge）：只有分類模型，沒有偵測，也沒有基準比較。

### 和 Geti、Ultralytics Platform 的差別

| | cvlib | Geti | Ultralytics Platform |
| --- | --- | --- | --- |
| 給誰用 | 做研究的人：改模型、設計實驗、和論文比較 | 要把模型用到產線上的人 | 要快速訓練並上線 YOLO 的人 |
| 在哪裡跑 | 自己的電腦或實驗室主機 | 自己的電腦或主機 | 廠商的雲端，也能把本機訓練的紀錄傳上去 |
| 介面裡的任務 | 偵測、旋轉框、語意／實例／全景分割、關鍵點、分類、文字、瑕疵、影片分類、影片物件分割、動作 | 偵測、實例分割、分類 | 偵測、實例分割、語意分割、分類、姿態、旋轉框 |
| 模型 | 編輯模型圖、接上自己的 PyTorch 模組、loss 和訓練流程 | 選現成模型（分類另有 timm 的 1600 多種） | YOLO 系列 |
| 實驗 | 多個種子、消融實驗、和已發表的數字並列 | 模型與資料版本、訓練參數 | 比較多次訓練 |
| 共用 GPU | 內建排程器，會避開別人正在用的 GPU | README 只寫可以在多張 GPU 上同時訓練 | 使用廠商的 GPU |
| 部署 | ONNX | OpenVINO 最佳化與量化、即時影像來源與輸出 | 26 種匯出格式、雲端端點與監控 |
| 成熟度 | 還沒有使用者，準確度還沒在 GPU 上驗證 | 有企業和研究機構在用 | 商業服務 |

表中 Geti 與 Ultralytics Platform 的內容來自它們自己的說明（[Geti](https://github.com/open-edge-platform/geti)、[Ultralytics Platform](https://docs.ultralytics.com/platform/)），沒有實際操作過。

所以：只想標註、訓練、部署一個現成模型，這兩個比較合適。cvlib 的位置是**研究用**：改模型結構、接自己的程式、在實驗室共用的機器上排隊跑多組實驗，再和論文的數字比較。

## 逐項比較

### 框架與基準（對 mmdetection / detectron2 / PaddleDetection）

| | cvlib | 對方 |
| --- | --- | --- |
| 模型數量 | 偵測 5 個系列（YOLOX、RTMDet、FCOS、RT-DETR、D-FINE），其他任務各一到數個 | 數十到上百種 |
| 依賴 | 純 PyTorch，不需要 mmcv 這類要編譯的套件 | mmdetection 依賴 mmcv / mmengine，Windows 安裝常出問題 |
| Windows | 單卡訓練 CI 有測 | 多半以 Linux 為主 |
| 模型結構 | YAML 圖檔，可以在 GUI 裡拖拉編輯 | Python config 繼承，要讀程式碼才懂 |
| 數字可信度 | 有 provenance 紀錄，但**還沒在 GPU 上驗證** | 有官方模型庫和驗證過的數字 |
| 錯誤分析 | 內建 TIDE 式錯誤分解 | 需要另外裝 TIDE |
| 部署 | ONNX | ONNX、TensorRT、各種推論引擎 |

**優點**：容易讀、容易改；Windows 可以直接用；結構可以視覺化編輯；評估結果附帶 provenance。
**缺點**：模型少；數字尚未在 COCO 上驗證（最大的弱點）；沒有 TensorRT。

### 標註（對 CVAT / Label Studio / X-AnyLabeling）

| | cvlib | 對方 |
| --- | --- | --- |
| 形狀 | 矩形框、多邊形、旋轉框、遮罩、關鍵點、文字、標籤 | 再加上長方體、折線 |
| 影片 | 關鍵影格軌跡、內插、預標串軌跡 | CVAT 同等；X-AnyLabeling 有 SAM 2/3 影片追蹤 |
| AI 輔助 | 用自己訓練的模型預標、最沒把握的先看、點一下選取（SAM）、錯誤分析標出 FP / FN | 預建模型多（SAM、Grounding DINO 等） |
| 多人 | 用名字分工、記錄誰標誰審、比對兩人一致性、並排決定用誰的標註、同時編輯會提醒；沒有帳號與權限 | CVAT 有組織、角色、審核、consensus |
| 格式 | COCO、YOLO（含 data.yaml）、VOC、MOT、DOTA、ICDAR、MVTec AD、DAVIS、類別遮罩、資料夾分類 | CVAT 支援 20 種以上 |
| 安裝 | `pip install`，單一程序 | CVAT 需要 Docker Compose 多個服務 |
| 和訓練的距離 | 快照後一鍵排入訓練 | 要匯出、搬檔、另外訓練 |

**優點**：安裝輕量；標註、訓練、預標、錯誤分析在同一處循環；錯誤分析結果直接在標註頁標出。
**缺點**：沒有帳號與角色；兩份標註要自己逐一決定，不會自動取多數；格式較少。

### 視覺化編輯（對 ml_forge）

| | cvlib | ml_forge |
| --- | --- | --- |
| 任務 | 偵測、分割、分類、關鍵點等 | 分類 |
| 元件 | 真實論文架構的元件（CSPLayer、AIFI…），即時顯示通道數、stride、參數量 | 基本層（Conv、Linear…） |
| 產出 | YAML 圖檔，直接交給排程器訓練 | 生成 PyTorch 程式碼並執行 |
| 匯出成純 PyTorch 程式碼 | 沒有 | 有 |

## 之後要做的事

排序與取捨見 [PLAN.md 的開發計畫](PLAN.md#開發計畫依序)。
