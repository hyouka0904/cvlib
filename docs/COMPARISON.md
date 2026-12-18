# cvlib 與相似專案比較

> 調查日期：2026-12-18。星數與狀態取自當日 GitHub 搜尋結果。
> 只讀了各專案的公開 README；沒有執行或複製任何程式碼。GPL / AGPL 專案（X-AnyLabeling、Ultralytics、mmyolo）只拿來參考功能，不參考實作。

## 調查對象

| 類別 | 專案 | 授權 | 星數 | 定位 |
| --- | --- | --- | --- | --- |
| 偵測框架與基準 | open-mmlab/mmdetection | Apache-2.0 | 33k | 模組化偵測工具箱，模型庫最大 |
| | facebookresearch/detectron2 | Apache-2.0 | — | Meta 的偵測 / 分割框架 |
| | PaddlePaddle/PaddleDetection | Apache-2.0 | 14.5k | Paddle 生態的偵測工具箱，含 RT-DETR |
| | LibreYOLO/libreyolo | MIT | 1.1k | MIT 授權的 YOLO 函式庫 |
| | lyuwenyu/RT-DETR | Apache-2.0 | — | RT-DETR / RT-DETRv2 官方實作 |
| 錯誤分析 | dbolya/tide | MIT | 756 | 把 AP 損失拆成錯誤類型（ECCV 2020） |
| 標註 | cvat-ai/cvat | MIT | 17k | 網頁標註平台：影像、影片、3D，多人協作 |
| | HumanSignal/label-studio | Apache-2.0 | 29k | 多模態標註平台 |
| | CVHub520/X-AnyLabeling | GPL-3.0 | 11k | 桌面標註工具，整合大量 AI 模型 |
| | microsoft/VoTT | MIT | 4.4k | 已停止維護的 Electron 標註工具 |
| 視覺化模型編輯 | zaina-ml/ml_forge | MIT | 429 | 節點編輯器，生成並執行分類模型的訓練程式 |
| | dsgiitr/DL-Playground | MIT | 31 | 網頁版神經網路設計工具 |

## 沒有一個專案同時涵蓋 cvlib 的範圍

各專案都只做其中一段：

- 框架類（mmdetection、detectron2）：有訓練和評估，沒有 GUI、標註和排程器。
- 標註類（CVAT、Label Studio、X-AnyLabeling）：有標註和 AI 預標，但訓練要在別處進行，標完要匯出再搬過去。
- 視覺編輯類（ml_forge）：只有分類模型，沒有偵測，也沒有基準比較。

cvlib 的特色是把「元件編輯 → 訓練排程 → 和論文數字比較 → 標註 → 預標 → 錯誤分析 → 再訓練」串在同一個程式裡。

## 逐項比較

### 框架與基準（對 mmdetection / detectron2 / PaddleDetection）

| | cvlib | 對方 |
| --- | --- | --- |
| 模型數量 | 6 個系列（YOLOX、FCOS、RTMDet、RT-DETR、D-FINE…） | 數十到上百種 |
| 依賴 | 純 PyTorch，不需要 mmcv 這類要編譯的套件 | mmdetection 依賴 mmcv / mmengine，Windows 安裝常出問題 |
| Windows | 單卡訓練 CI 有測 | 多半以 Linux 為主 |
| 模型結構 | YAML 圖檔，可以在 GUI 裡拖拉編輯 | Python config 繼承，要讀程式碼才懂 |
| 數字可信度 | 有 provenance 紀錄，但 COCO 權重驗證被網路擋住，**還沒驗證** | 有官方模型庫和驗證過的數字 |
| 錯誤分析 | 本次新增 TIDE 式錯誤分解 | 需要另外裝 TIDE |
| 部署 | ONNX | ONNX、TensorRT、各種推論引擎 |

**優點**：容易讀、容易改；Windows 可以直接用；結構可以視覺化編輯；評估結果附帶 provenance。
**缺點**：模型少；數字尚未在 COCO 上驗證（最大的弱點）；沒有 TensorRT。

### 標註（對 CVAT / Label Studio / X-AnyLabeling）

| | cvlib | 對方 |
| --- | --- | --- |
| 形狀 | 矩形框、多邊形、標籤 | 再加上遮罩、關鍵點、旋轉框、長方體、折線 |
| 影片 | 關鍵影格軌跡、內插、預標串軌跡 | CVAT 同等；X-AnyLabeling 有 SAM 2/3 影片追蹤 |
| AI 輔助 | 用自己訓練的模型預標、錯誤分析標出 FP / FN | 預建模型多（SAM、Grounding DINO 等） |
| 多人 | 單人（有預留介面） | CVAT 有組織、角色、審核、consensus |
| 格式 | COCO、YOLO（含 data.yaml）、VOC、MOT（本次新增） | CVAT 支援 20 種以上 |
| 安裝 | `pip install`，單一程序 | CVAT 需要 Docker Compose 多個服務 |
| 和訓練的距離 | 快照後一鍵排入訓練 | 要匯出、搬檔、另外訓練 |

**優點**：安裝輕量；標註、訓練、預標、錯誤分析在同一處循環；錯誤分析結果直接在標註頁標出。
**缺點**：沒有 SAM 類互動式分割（權重主機被擋）；沒有多人協作與審核流程；格式較少。

### 視覺化編輯（對 ml_forge）

| | cvlib | ml_forge |
| --- | --- | --- |
| 任務 | 偵測 | 分類 |
| 元件 | 真實論文架構的元件（CSPLayer、AIFI…），即時顯示通道數、stride、參數量 | 基本層（Conv、Linear…） |
| 產出 | YAML 圖檔，直接交給排程器訓練 | 生成 PyTorch 程式碼並執行 |
| 匯出成純 PyTorch 程式碼 | 沒有 | 有 |

## 本次做的改進

1. **TIDE 式錯誤分解**（`cvlib/engine/errors.py`，依論文自己實作）
   - 把 AP50 的損失拆成類別錯、定位錯、兩者皆錯、重複、背景誤報和漏檢。
   - 訓練結束自動產生 `errors.json`；`cvlib eval --errors` 也可以用，排程器的 eval job 預設會跑。
   - 實驗頁顯示長條圖；基準 AP50 和 pycocotools 的數字一致。
   - 理由：對「和論文比較」的專案，只知道 AP 差多少不夠，還要知道差在哪裡。
2. **MOT 匯出**：影片軌跡匯出成 MOTChallenge 格式，可以給追蹤器評估工具使用。
3. **YOLO 匯出附 `data.yaml`**：Ultralytics 類工具可以直接讀類別名稱。
4. **CI 加速**：pytest 平行化（每個 worker 一條執行緒），Windows 測試 165 秒降到 73 秒；ruff 只跑一次；只改前端或只改後端時，跳過另一邊的 job；只改文件時不跑 CI。

## 之後可做（依價值排序）

| 項目 | 參考 | 卡在哪裡 |
| --- | --- | --- |
| 在 COCO 上驗證權重 | mmdetection 模型庫 | images.cocodataset.org、download.pytorch.org 被擋 |
| SAM 2 互動式分割與影片追蹤 | CVAT、X-AnyLabeling | 權重在 huggingface.co / Meta 主機 |
| 標註審核流程（審核者、退回、意見） | CVAT | 可做，等多人需求確定 |
| 圖檔匯出成獨立 PyTorch 程式碼 | ml_forge | 可做 |
| 更多匯出格式（KITTI、CVAT XML） | CVAT | 可做，價值較低 |
| TensorRT 匯出 | PaddleDetection、mmdeploy | 需要 GPU |
