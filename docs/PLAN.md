# cvlib 設計與路線圖

> 這份文件只記錄「從程式碼看不出來」的事：定位、決策與理由、基準規則、授權規則、還沒做的事。
> 怎麼用請看 [USAGE.md](USAGE.md)；目前狀態與交接事項請看 [HANDOFF.md](../HANDOFF.md)。

## 定位

cvlib 用純 PyTorch 實作電腦視覺論文的模型，在統一規則下和論文數字比較，並用一套 Web GUI 串起「元件化建模 → 訓練排程 → 基準比較 → 標註 → 預標 → 錯誤分析 → 再訓練」。

`cvlib` 核心套件不依賴 GUI，所有功能都能用 CLI 完成；GUI 呼叫同一套 API。

## 已定案的決策

| 項目 | 決定 | 理由 |
|---|---|---|
| 任務 | 先做物件偵測，再逐一擴充；目前加入**圖片實例分割** | 各任務的 head、loss、標籤、指標都不同，一次做全部會失焦 |
| 底層 | 純 PyTorch，自己寫框架；不用 mmcv 這類要編譯的套件 | 元件註冊表和圖結構要自己掌控，才能支撐流程圖編輯器；Windows 才裝得起來 |
| 授權 | Apache-2.0 | 寬鬆，可參考 Apache / MIT / BSD 的官方實作 |
| 模型表示 | 具名節點的 YAML 圖（結構）+ recipe（資料、增強、loss、優化、排程） | 插刪節點不會打亂連線；loss / assigner / 後處理不適合畫在圖上 |
| 平台 | Linux 與 Windows；Windows 只支援單卡，多卡 DDP 只在 Linux | Windows 沒有 NCCL |
| 硬體 | 不綁定硬體；recipe 指定等效總 batch，每卡 batch 和梯度累積依 GPU 自動換算 | 同一份 recipe 在小卡和多卡上結果可比 |
| 使用者 | 單人使用；資料表有 `owner_id`、API 有永遠通過的認證掛鉤，之後可接多人 | 先把單人流程做好 |
| GUI | FastAPI + React，打包進 Python 套件（使用者不需要 Node.js），`cvlib serve` 單一程序 | 遠端用瀏覽器操作；安裝輕量 |
| 介面 | 英文（預設）+ 繁體中文；預設深色；手機只看實驗進度 | 開源專案以英文為主 |
| Python | 開發 3.12，支援 3.10–3.13，用 uv | |

## 範疇

**正在做：** 物件偵測（水平框）、圖片實例分割、單標籤影像分類（靜態影像）、語意分割（靜態影像）、2D 關鍵點估計（top-down，靜態影像）、多目標追蹤（推論元件，接在偵測或分割模型後面）與通用 Pipeline。

**之後再做：** 多標籤與影片分類、3D 姿態估計、影片關鍵點編輯與時間平滑、以骨架輔助關聯、動作辨識、bottom-up 多人關鍵點、同一專案多種骨架、全景分割、影片語意分割、多標籤像素、影片遮罩傳播、多任務訓練、旋轉框。

**不做（至少目前）：** 需要 RoI 結構的兩階段偵測器（Faster / Mask R-CNN，元件編輯器難以表達）、多機分散式訓練、正式的帳號系統。

## 復現與基準規則

### 分層驗證
1. **權重驗證**：官方 COCO 權重轉進 cvlib，在 COCO val2017 評估；與官方 AP 差距 ≤ 0.3。證明架構、前後處理、評估都寫對了；每個模型都必須通過這一層。
2. **小資料集訓練**：VOC 07+12 用統一設定訓練，驗證 loss、assigner、增強、trainer，產出公平排名。
3. **完整復現**：COCO train2017 照論文設定從頭訓練，有多卡算力時再跑。

Smoke test 用產生的合成資料集或 `scripts/make_coco_subset.py` 切出的 COCO 子集，不依賴第三方下載。

### 指標
- **準確率**：COCO mAP@[.5:.95]、AP50、AP75、APs/m/l；實例分割另報 Mask AP，Box AP 與 Mask AP 一律分開標示。
- **速度**：batch 1、640 輸入、暖機 100 次後量 1000 次；**NMS 等後處理計入**（否則對不需要 NMS 的 DETR 不公平）；PyTorch FP16 與 TensorRT FP16 分開報。
- **大小**：參數量、640 輸入下的 GFLOPs（乘加算 2 FLOPs，和論文一致）。

### 公平性與可追溯
- 同一張基準表內，所有模型用相同的 epoch、輸入尺寸、增強與預訓練設定；論文原始設定另欄記錄。
- 每筆結果記錄 git commit、recipe hash、GPU / driver / CUDA / PyTorch 版本與亂數種子。
- 速度依硬體分表，不跨硬體比較；準確率與硬體無關，可以合併。

## 授權規則

- **禁止**參考或複製 GPL / AGPL 程式碼：Ultralytics（AGPL）、YOLOv6 / v7 / v9（GPL）、YOLOv10（AGPL）、mmyolo、X-AnyLabeling、YOLO-World。照論文自己實作沒問題。
- 不依賴 albumentations（新版改為 AGPL 與商業雙授權）；資料增強自己寫。
- 參考 Apache / MIT / BSD 官方實作的檔案，保留原作者版權聲明並註明修改（見 `NOTICE`）。
- 第三方參考程式碼只讀，不執行。
- 權重與資料集**不進 repo**：第三方權重第一次使用時從官方來源下載並驗證 SHA-256；自己訓練的權重留在實驗目錄；使用者資料放在 `$CVLIB_HOME`（預設 `~/.cvlib`）。不用 Git LFS。
- Checkpoint 一律以 `torch.load(..., weights_only=True)` 載入。

## 路線圖

| 階段 | 狀態 | 還缺什麼 |
|---|---|---|
| P1 核心框架 | 完成 | 官方權重的 COCO val2017 驗證（資料集主機在開發環境被擋） |
| P2 基準 | 部分完成：5 個偵測系列、大小量測、追溯紀錄 | VOC 統一設定訓練、GPU 速度表、TensorRT |
| P3 Web GUI | 完成 | |
| P4 標註工具 | 完成，另含影片軌跡、polygon、錯誤分析 | |
| P5 元件編輯器 | 完成 | 匯出成獨立 PyTorch 程式碼 |
| P6 任務擴充 | 圖片實例分割第一版完成（YOLOX-Seg 基準、GUI 全流程，僅合成資料驗證）；待 COCO 驗證。單標籤影像分類第一版完成（ResNet-18 基準、類別對照表、GUI 全流程、偵測→裁切→分類 Pipeline，僅合成資料驗證）。語意分割第一版完成（ResNet-18 + FPN 解碼器基準、類別 id 遮罩與固定對照、遮罩編輯器、mIoU 與逐像素錯誤、預標註、遮罩 Pipeline 節點，僅合成資料驗證）。2D 關鍵點估計第一版完成（top-down ResNet-18 熱圖基準、可自訂骨架與相容性檢查、逐點可見度與預標審核、PCK／OKS 與逐點誤差檢視、偵測→裁切→關鍵點 Pipeline，僅合成資料驗證）。影片骨架追蹤第一版完成（偵測→ByteTrack／SORT→依軌跡裁切→關鍵點、每幀 JSON Lines 與 meta、逐軌跡時間序列與 CSV／zip 匯出、結果頁骨架與 Track ID，僅合成影片 CPU 驗證） | 影像分類：ImageNet / 公開資料集實測、多標籤分類、影片分類、偵測與分類共用骨幹的多任務模型、分類器 ONNX 匯出；語意分割：VOC / Cityscapes 等公開資料集實測、全景分割、影片語意分割、多標籤像素、分割器 ONNX 匯出、筆刷與 SAM 輔助標註；關鍵點：COCO keypoints 實測（資料主機被擋）、3D 姿態、影片關鍵點編輯、時間平滑、以骨架輔助關聯、動作辨識、bottom-up 模型、關鍵點模型 ONNX 匯出；其餘任務見「範疇」 |
| P7 追蹤與 Pipeline | 第一版完成（分支 `feat/multi-object-tracking`，待確認合併）：SORT、ByteTrack、指標與 TrackEval 逐項一致、Pipeline 編輯器與執行、影片軌跡修正、合成資料實測 | MOT17 / MOT20 / DanceTrack 實測（資料主機被擋）；外觀特徵追蹤器（DeepSORT、BoT-SORT）；遮罩追蹤；從中途續跑 |

標註工具之後的候選：SAM 2 互動式分割（權重主機被擋）、開放詞彙偵測冷啟動（Grounding DINO、OWLv2，Apache-2.0）、主動學習、標註審核流程、更多匯出格式（KITTI、CVAT XML）。SAM 3 是 Meta 自訂授權，採用前要確認條款。

標註規模目標：單一資料集 10 萬張圖、100 萬個標註仍流暢（縮圖快取、虛擬捲動、cursor 分頁、WAL）。目前未用真實大資料測過。

## 風險

| 風險 | 對策 |
|---|---|
| 復現數字對不上 | 先做權重驗證排除架構與評估錯誤；評估統一用 pycocotools |
| 範疇蔓延（尤其標註工具） | 照路線圖一次加一個任務 |
| 誤用 GPL / AGPL 程式碼 | 只參考 Apache / MIT / BSD 實作；之後在 CI 加依賴授權檢查（尚未做） |
| 小卡 batch 太小導致訓練不穩 | 等效總 batch 自動換算梯度累積；可凍結 BN；基準中如實記錄 |
