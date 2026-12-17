# cvlib 計畫文件

> 狀態：規劃中（v0.1 草案）
> 最後更新：2026-12-17

---

## 0. 一句話說明

cvlib 是一個**物件偵測論文復現與基準比較框架**。用純 PyTorch 自己實作各篇論文的模型，在統一規則下比較準確率與速度，並提供一套 Web GUI，涵蓋元件化模型編輯（流程圖）、實驗排程、圖片／影片標註與推論。

---

## 1. 已定案的決策

| 項目 | 決定 | 理由 |
|---|---|---|
| 任務範疇 | **第一階段只做物件偵測** | CV 各任務的 head、loss、標籤、指標都不同，一次做全部會失焦；架構上預留 `task` 抽象層，之後擴充到分割和姿態 |
| 底層框架 | **純 PyTorch 自己寫** | 元件註冊表和圖結構要完全自己掌控，才能支撐流程圖編輯器 |
| 授權 | **Apache-2.0** | 寬鬆授權，容易被採用；可引用 Apache/MIT 的參考實作 |
| 使用者 | **先單人使用，保留多人接口** | 見 §9 |
| 部署 | **Linux server（訓練＋後端）+ 瀏覽器（前端）** | GPU 在 server 上 |
| 平台 | **Linux 與 Windows 雙平台**；Windows 支援單卡，多卡訓練以 Linux 為主 | 見 §6.2 |
| 介面語言 | **英文（預設）+ 繁體中文** | 開源專案以英文為主，見 §8.1.5 |
| 介面風格 | **全域總覽首頁、預設深色可切換淺色、手機只看實驗進度** | 見 §8.1 |
| GUI | **Web：FastAPI + React** | 遠端操作方便；流程圖有 React Flow 可用 |
| 硬體 | **不綁定特定硬體**：從單張消費級 GPU 到單機多卡都要能跑 | 開發機只是其中一種環境，見 §6 |

---

## 2. 範疇

### 2.1 第一階段要做的
- 物件偵測（水平 bbox）
- 論文模型復現：分層驗證，從官方權重驗證到完整 COCO 訓練（見 §5）
- 統一基準：準確率、速度、模型大小
- 單機多卡訓練（DDP）
- 實驗排程器（單機、多 GPU 資源管理）
- Web GUI：首頁、實驗、推論、標註、元件編輯器

### 2.2 明確不做（至少第一階段）
- 實例／語意分割、姿態估計、旋轉框、追蹤、OCR（架構預留，之後再做）
- 兩階段偵測器（Faster R-CNN 等，需要 RoI 結構，元件編輯器較難表達）
- 多機分散式訓練
- 正式的多人帳號系統（只留接口）

---

## 3. 系統架構

```
┌──────────────────────── 瀏覽器 ────────────────────────┐
│  React 前端：首頁 / 資料 / 模型 / 實驗 / 推論          │
│  React Flow（元件編輯器）  Konva（標註畫布）           │
└───────────────────────────┬────────────────────────────┘
                            │ HTTP / WebSocket
┌──────────────────── Linux server ──────────────────────┐
│  FastAPI 後端                                           │
│   ├─ API（專案、資料集、標註、模型、實驗）              │
│   ├─ 排程器（工作佇列、GPU 分配、子程序管理）          │
│   ├─ 認證 middleware（目前永遠通過）                    │
│   └─ SQLite（經由 SQLAlchemy，可換 PostgreSQL）         │
│                                                         │
│  cvlib Python 套件（可獨立於 GUI 使用）                 │
│   ├─ 元件註冊表 / 圖結構 / recipe                       │
│   ├─ 資料管線 / 資料增強                                │
│   ├─ Trainer / Evaluator / 匯出                         │
│   └─ 權重轉換工具                                       │
└─────────────────────────────────────────────────────────┘
```

**原則：** `cvlib` 核心套件不依賴 GUI，所有功能都能用 CLI 完成；GUI 只是呼叫同一套 API。

---

## 4. 核心框架設計

這幾個介面必須在第一階段定好，就算 GUI 晚點做，之後也能直接接上。

### 4.1 元件註冊表

每個元件（Conv、CSPStage、SPPF、PAN 節點、Head……）註冊時宣告：

- 名稱、分類（backbone / neck / head / 基本運算）
- **參數 schema**（型別、預設值、範圍），GUI 用它自動產生參數表單
- **輸入／輸出 port 數量**
- **shape 推導函式**：輸入 `(channels, stride)` 的列表，回傳輸出的 `(channels, stride)`。用符號化的 stride 而不是實際的 H×W，才能不依賴輸入尺寸做驗證

```python
@register_module("CSPStage", category="backbone")
class CSPStage(nn.Module):
    ports_in = 1
    ports_out = 1

    class Args(Schema):
        out_ch: int
        n: int = 1          # 重複次數，受 depth multiplier 影響
        shortcut: bool = True

    @staticmethod
    def infer_shape(in_shapes, args):
        (c, s), = in_shapes
        return [(args.out_ch, s)]
```

### 4.2 模型 = 圖結構 YAML

用**具名節點**而不是索引（`from: -1`），這樣在編輯器裡插入或刪除節點時，其他連線不會跑掉。

```yaml
name: yolox-s
task: detect
scale: {depth: 0.33, width: 0.50}   # n/s/m/l/x 縮放
inputs: [image]
nodes:
  - id: stem
    type: Focus
    in: [image]
    args: {out_ch: 64, k: 3}
  - id: dark2
    type: CSPStage
    in: [stem]
    args: {out_ch: 128, n: 3}
  # ...
  - id: head
    type: YOLOXHead
    in: [pan_p3, pan_p4, pan_p5]
    args: {num_classes: 80}
outputs: [head]
```

- 支援**子圖／群組**（例如把整個 backbone 收合成一個節點）
- 編輯器的節點座標存在另一個 `*.layout.json`，不污染 YAML 的 git diff
- 載入時做完整驗證：連線、port 數量、shape、有沒有環

### 4.3 Recipe：結構以外的設定

assigner、loss、後處理跟 head 綁在一起，但不適合在流程圖裡畫，所以獨立成 recipe：

```yaml
model: configs/models/yolox_s.yaml
assigner: {type: SimOTA}
loss: {cls: BCE, box: GIoU, obj: BCE}
postprocess: {type: NMS, iou: 0.65, score: 0.001}
data: {train: voc0712_trainval, val: voc07_test, img_size: 640}
augment: [Mosaic, MixUp, HSV, HFlip]
optim: {type: SGD, lr: 0.01, momentum: 0.9, weight_decay: 5.0e-4}
schedule: {epochs: 50, warmup_epochs: 3, lr: cosine}
train: {batch: 16, accumulate: 4, amp: bf16, ema: true}
```

### 4.4 統一輸出格式

所有偵測器在推論時輸出：

```python
Detections(boxes: Tensor[N, 4],   # xyxy，原圖座標
           scores: Tensor[N],
           labels: Tensor[N])
```

評估器、推論介面、標註工具的預標、ONNX 匯出全部共用這個格式。

### 4.5 內部標註格式

- 以 **COCO JSON** 為基礎，訓練和標註工具讀寫同一種格式
- 額外欄位：`created_by`、`updated_at`、`source`（人工 / 模型預標 / SAM）、`reviewed`
- YOLO txt、Pascal VOC XML 只在匯入匯出時轉換

### 4.6 權重轉換工具

- 每個模型提供「官方權重層名 → cvlib 層名」的映射表
- 修改過結構的模型支援**部分載入**，並列出哪些層載入了、哪些沒載入
- 這是 §5 權重驗證的基礎，第一階段就要做

### 4.7 自己寫與不自己寫的邊界

| 自己寫 | 使用現成套件 |
|---|---|
| 元件註冊表、設定系統、圖結構 | mAP 計算：pycocotools 或 faster-coco-eval |
| 資料管線、資料增強（Mosaic、MixUp 等） | 基本運算：PyTorch、torchvision.ops（NMS、box IoU） |
| Trainer（AMP、EMA、梯度累積、斷點續跑） | 影像讀取：OpenCV |
| 權重轉換、匯出（ONNX、TensorRT） | |

**自訂 CUDA kernel**（例如 MSDeformAttn）一律要有純 PyTorch 的 fallback，確保在新舊 GPU 上都能跑。

---

## 5. 復現與基準規則

### 5.1 第一批模型

| 路線 | 模型 | 官方實作授權 |
|---|---|---|
| YOLO 系（anchor-free） | YOLOX | Apache-2.0 |
| YOLO 系 | RTMDet | Apache-2.0（MMDetection） |
| DETR 系 | RT-DETR | Apache-2.0 |
| DETR 系 | D-FINE | Apache-2.0 |
| 經典對照組 | FCOS | BSD-3（torchvision 提供官方 COCO 權重） |

**第二批候選：** RetinaNet（anchor-based 代表，需要 anchor 產生器元件；torchvision 同樣提供權重）。

**排除原則：**
- 沒有論文的模型（YOLOv5、v8、11）：不符合「論文復現」的定位
- 官方實作是 GPL 或 AGPL 的模型（YOLOv6、v7、v9 是 GPL-3.0，YOLOv10 是 AGPL-3.0）：可以照論文自己重寫，但**不能參考或複製它們的程式碼**

### 5.2 復現流程（分層驗證）

依可用算力逐層往上，每一層都能獨立提供可信的結論：

1. **權重驗證**：把官方的 COCO 預訓練權重轉進 cvlib 的實作，在 COCO val2017 上評估。
   - 驗收標準：與官方數字的 mAP 差距 ≤ 0.3
   - 證明架構、前處理、後處理、評估都寫對了
   - 只需要推論，任何硬體都能做；**每個模型都必須通過這一層**
2. **小資料集訓練**：在 VOC 上用統一設定訓練，證明 loss、assigner、資料增強、Trainer 都正確，並產出公平排名。
3. **完整復現**：在 COCO train2017 上照論文設定從頭訓練，結果要接近論文數字。需要多卡等級的算力，有設備時再跑。

### 5.3 資料集分層

| 層級 | 資料集 | 用途 |
|---|---|---|
| Smoke test | COCO128 | 幾分鐘跑完，CI 和開發時檢查有沒有壞掉 |
| 日常基準 | VOC 07+12 trainval → VOC07 test | 統一設定訓練與排名 |
| 權重驗證 | COCO val2017 | 只做評估，不訓練 |
| 完整復現 | COCO train2017 → val2017 | 照論文設定從頭訓練（算力足夠時） |

資料集不放進 repo，只提供下載腳本。

### 5.4 指標

- **準確率**：COCO 格式的 mAP@[.5:.95]、AP50、AP75、APs/m/l（VOC 也同時報 VOC07 AP50）
- **速度**：batch 1、輸入 640×640、暖機 100 次後量 1000 次取平均；**NMS 時間要算進去**（否則 YOLO 和不需要 NMS 的 DETR 比起來不公平）；分別報 PyTorch FP16 與 TensorRT FP16
- **模型大小**：參數量、640 輸入下的 GFLOPs

### 5.5 統一訓練設定

同一份基準表格內，所有模型使用相同的 epoch 數、輸入尺寸、資料增強組合、預訓練設定（例如都使用 ImageNet 預訓練 backbone）。各論文的原始設定另外記錄在「論文設定」欄位，不混在一起比。

### 5.6 結果可追溯

每一筆結果都記錄：git commit、recipe 檔案的 hash、GPU 型號與數量、driver、CUDA、PyTorch 版本、亂數種子。**速度數據依硬體分表**，不同硬體量到的數字不放在同一張表比較；準確率則與硬體無關，可以合併。

---

## 6. 硬體與平台

### 6.1 硬體

cvlib 不為特定硬體設計。硬體只是執行時的參數，同一份 recipe 換到不同機器上應該不用改就能跑。

**設計原則：**
- **單卡到多卡用同一套程式**：Trainer 原生支援 DDP，單卡只是 world size = 1 的特例
- **batch 設定與硬體解耦**：recipe 指定「等效總 batch size」，實際每卡 batch 和梯度累積次數依 GPU 數量與 VRAM 自動換算，學習率照規則縮放；這樣同一份 recipe 在小卡和多卡上得到可比較的結果
- **精度自動選擇**：依 GPU 能力選 BF16、FP16 或 FP32，也可以在 recipe 中強制指定
- **不依賴特定架構**：自訂 CUDA kernel 都有純 PyTorch fallback（見 §4.7）

**目前的開發環境：** Linux server + GTX 1660 Ti（6GB）。足以完成權重驗證、smoke test、VOC 訓練與全部 GUI 開發；完整 COCO 復現留待之後有更好的設備時再跑。

### 6.2 跨平台：Linux 與 Windows

server 與訓練都要能在 Linux 和 Windows 上執行（前端是瀏覽器，本來就跨平台）。**Windows 只保證單卡訓練；多卡 DDP 只在 Linux 上支援與測試。**在自己的 Windows 電腦上可以直接本機啟動，用瀏覽器開 `localhost` 操作。

| 差異 | 影響 | 對策 |
|---|---|---|
| Windows 不支援 NCCL | 多卡 DDP 效能差 | Windows 只支援單卡；在 Windows 上要求多卡時，明確報錯並說明 |
| Windows 沒有 fork，多程序用 spawn | DataLoader 啟動較慢；傳給子程序的物件都必須可序列化 | 資料管線與資料增強設計成可 pickle；入口一律有 `if __name__ == "__main__"` 保護 |
| 訊號機制不同（沒有 SIGSTOP 等） | 排程器的暫停／終止不能靠 Unix 訊號 | 暫停 = 存 checkpoint 後結束程序，恢復 = 從 checkpoint 續跑；用 psutil 管理程序樹 |
| 路徑格式、260 字元限制、不分大小寫 | 路徑相關 bug | 一律使用 `pathlib`；不依賴大小寫區分檔名 |
| 自訂 CUDA kernel 在 Windows 要用 MSVC 編譯 | 安裝困難 | 純 PyTorch fallback（§4.7）為預設，CUDA kernel 為選用加速 |
| `torch.compile` 在 Windows 支援有限 | 部分加速無法使用 | 設為選用功能，預設關閉 |
| shell 腳本無法在 Windows 執行 | 工具腳本不可用 | 下載、轉換等腳本全部用 Python 寫 |

**安裝與發布：**
- 以 Python 套件發布，前端在打包時預先 build 好放進套件，使用者不需要安裝 Node.js
- 一行指令啟動：`cvlib serve`
- CI 使用 GitHub Actions 同時跑 Ubuntu 與 Windows（CPU 測試）

---

## 7. 實驗排程器

- **工作類型**：訓練、評估、速度量測、推論、權重驗證
- **工作狀態**：queued → running → done / failed / cancelled；可 pause 和 resume
- **GPU 當資源管理**：每個工作宣告需要幾張 GPU（多卡工作以 DDP 執行），排程器依空閒 GPU 分配；可以把特定 GPU 保留給 GUI 的推論和標註預標，避免和訓練搶資源
- **優先權**：短工作（評估、推論）可以插隊，長訓練工作排隊
- **隔離**：每個工作是獨立的子程序，崩潰不影響 server
- **斷點續跑**：定期存 checkpoint（含 optimizer、scheduler、EMA、亂數狀態）；server 重啟後自動檢查並恢復中斷的工作
- **紀錄**：metrics 存進內建資料庫供 GUI 畫圖，同時輸出 TensorBoard event 檔；紀錄功能定義成 logger 介面，之後可用 adapter 接 MLflow、W&B 等外部工具，第一版不內建
- **超參數 sweep**：一份 recipe 加上參數網格，展開成多個工作
- **CLI**：`cvlib queue add recipe.yaml`、`cvlib queue ls`、`cvlib queue cancel <id>`

---

## 8. Web GUI

### 8.1 整體介面與首頁

設計稿：https://claude.ai/artifact/ESsC1KRJMWUwYNqXuWpRAG

#### 8.1.1 風格
- 帶一點遊戲質感：深色、數值條、清楚的排名，讓使用者一眼看懂每個模型的實力
- 用語與結構維持一般工具：模型、元件庫、基準跑分，不使用遊戲用語
- **主題：** 預設深色，可切換淺色

#### 8.1.2 資訊架構：全域總覽
首頁同時呈現使用者的專案與全域的基準；排程器和 GPU 是所有專案共用的資源，因此實驗與系統狀態也是全域的。

**左側常駐選單：** 總覽、資料與標註、模型、元件庫、實驗、推論、設定。

**頂端常駐區：** 指令面板（Ctrl+K，與標註工具共用）、執行中工作的指示燈。

#### 8.1.3 首頁區塊

| 區塊 | 內容 |
|---|---|
| 快速推論 | 拖曳或開啟圖片／影片，選模型與信心門檻即可推論，不需要先建專案；之後可「存進專案」 |
| 系統 | 每張 GPU 的使用率與 VRAM、資料目錄的剩餘磁碟空間 |
| 基準跑分 | 依 mAP 排名，數值條呈現 mAP，並顯示參數量、速度、cvlib 驗證狀態；cvlib 驗證前顯示論文數字並標明 |
| 實驗佇列 | 執行中工作的進度與預估剩餘時間、排隊中的工作、最近完成的工作 |
| 我的專案 | 專案卡片：圖片數、類別數、標註進度 |
| 元件庫 | 依骨幹、頸部、頭部分類，顯示每個元件的輸入／輸出 port 數量 |

#### 8.1.4 第一次使用
空白狀態提供三個起步動作：下載示範資料集（COCO128）、用預訓練模型試推論、建立第一個專案。

#### 8.1.5 多語系
- 介面支援**英文（預設）與繁體中文**，從第一版就做多語系
- 前端所有文字經由翻譯鍵（例如 react-i18next），不寫死字串
- 後端回傳錯誤代碼，由前端翻譯
- 元件名稱、YAML 欄位、CLI 指令一律英文
- 文件以英文為主，README 另有繁中版

#### 8.1.6 裝置
- 桌面瀏覽器為主要目標
- **手機：** 只支援查看實驗進度與完成通知；首頁與實驗頁在窄螢幕排成單欄。標註工具與元件編輯器只做桌面版

### 8.2 元件編輯器
- 左側元件庫（讀註冊表）、中間畫布（React Flow）、右側參數表單（讀參數 schema）
- 連線時即時做 shape 驗證，錯誤的連線標紅並說明原因
- 子圖收合、depth/width multiplier 切換（n/s/m/l/x）
- YAML 與圖形雙向轉換；可以直接從模型庫開啟現有模型修改
- 顯示即時統計：參數量、GFLOPs
- loss、assigner、後處理不在圖上編輯，用 recipe 表單處理

### 8.3 標註工具

**定位：** 標註使用者自己的圖片與影片（公開資料集只拿來做基準，不在工具裡修改）。

#### 8.3.1 資料模型（一開始就支援所有標註類型）

第一版 UI 只開放部分標註類型，但資料表結構一開始就設計成通用的，之後擴充不用改資料庫：

```
Project（任務類型、類別與屬性定義）
 └─ Dataset ─ Snapshot（不可修改的版本，供實驗引用）
     └─ Item（圖片 或 影片）
         └─ Frame（圖片只有一幀）
             └─ Annotation
                  shape_type: bbox | polygon | mask | keypoints | rotated_box | polyline | tag
                  geometry（mask 以 RLE 儲存）
                  label, attributes, track_id
                  source: manual | model | sam | interpolated
                  status: pending（待確認的預測）| accepted
                  confidence, created_by, updated_at
```

- **圖片狀態：** 未標註 → 標註中 → 完成 → 已審核。「完成但沒有框」代表負樣本（背景圖），與「還沒標」明確區分
- **屬性：** 專案的類別定義支援自訂屬性（布林、下拉選單、文字），例如遮擋、截斷、難例
- **資料集快照：** 實驗一律引用快照版本，標註持續修改也不影響已完成實驗的可重現性

#### 8.3.2 檔案來源
- **從瀏覽器上傳：** 零星的圖片或影片
- **匯入 server 上的資料夾：** 大量資料，只記錄路徑、不複製原檔
- 使用者資料存放在 repo 以外的資料目錄（見 §10.3），不會進 git

#### 8.3.3 影片
- 瀏覽器的 `<video>` 無法精準跳到指定幀，因此由 server 解碼並快取成幀，前端顯示圖片序列
- 抽幀策略：全部幀、每 N 幀一張、場景變化偵測
- Track：同一物體跨幀共用 track ID；只標關鍵幀，中間自動內插；物體離開畫面時標記「消失」
- 自動延續：追蹤器或 SAM 2 影片傳播
- 匯出：COCO（逐幀）與 MOT 格式

#### 8.3.4 推論與 AI 輔助標註

推論模式與標註模式**共用同一個檢視器**。預測結果預設為「待確認」，可依信心門檻與類別篩選，接受後才成為正式標註。

| 功能 | 用途 | 授權 |
|---|---|---|
| cvlib 訓練好的模型 | 大量預標，人工修正 | 自己的 |
| SAM 2 | 點選或拉框，自動產生 mask 或貼合的框；影片傳播 | Apache-2.0 |
| 開放詞彙偵測（Grounding DINO、OWLv2） | 冷啟動：還沒有模型時，用文字找出目標 | Apache-2.0 |
| 主動學習（選配） | 依模型不確定性排序，優先標最沒把握的圖 | — |

不使用：YOLO-World（GPL-3.0）。SAM 3 使用 Meta 自訂授權，採用前需確認條款。

所有模型權重都在第一次使用時下載並快取，不放進 repo（見 §10.3）。

#### 8.3.5 品質控管
- 復原／重做、自動存檔
- 自動檢查：框太小、超出邊界、高度重疊的重複框、類別不存在
- 統計：各類別數量、框大小分布、類別不平衡警告
- 錯誤分析：評估後的 FP / FN 載入檢視器，可直接修正標錯的資料

#### 8.3.6 介面

```
┌──────────────────────────────────────────────────────────┐
│ ◀ traffic-v2 / img_0231.jpg     [▢ 框][⬠ 多邊形][✦ AI]  ⌘K │
├───────┬──────────────────────────────────────┬───────────┤
│ 縮圖  │                                      │ 類別      │
│ 列表  │                                      │ 1 car     │
│ (可收)│            標註畫布                  │ 2 person  │
│       │                                      │ 3 bike    │
│ ✓ 001 │                                      │───────────│
│ ✓ 002 │                                      │ 物件列表  │
│ ◐ 003 │                                      │ (可收)    │
├───────┴──────────────────────────────────────┴───────────┤
│ 影片時間軸（只在影片時出現）  ◆──◆─────◆──        ▶ 0:12 │
└──────────────────────────────────────────────────────────┘
```

維持簡潔的做法：
1. 工具列依專案的任務類型決定，只顯示相關工具
2. 側欄可收合，影片時間軸只在開啟影片時出現
3. 快捷鍵：數字鍵切換類別、單鍵畫框、單鍵切換到下一張等
4. **指令面板（Ctrl+K）：** 匯出、批次操作、檢查等不常用功能都放進去，用打字搜尋，不佔畫面

#### 8.3.7 規模與效能

目標：單一資料集 **10 萬張圖、100 萬個標註**仍然流暢操作。
- 縮圖在背景產生並快取
- 縮圖列表與物件列表使用虛擬捲動（只渲染看得到的項目）
- API 一律分頁（cursor-based），不一次載入整個資料集的標註
- 資料庫建立必要索引；SQLite 開啟 WAL 模式
- 影片幀依需要解碼與快取，不預先展開整部影片
- 用合成資料做效能測試，確保規模目標不退化

#### 8.3.8 匯入匯出
COCO JSON、YOLO txt、Pascal VOC XML、MOT（影片）。

#### 8.3.9 分期

| 版本 | 內容 |
|---|---|
| v1 | bbox、分類 tag、屬性、圖片狀態、上傳與資料夾匯入、匯入匯出、模型預標、錯誤分析、快捷鍵與指令面板 |
| v2 | 影片（抽幀、track、內插）、SAM 2、資料集快照 UI |
| v3 | polygon / mask、開放詞彙偵測冷啟動、主動學習 |
| v4 | keypoints、旋轉框、polyline（配合任務擴充） |

---

## 9. 多人接口（目前單人，預留擴充）

- 所有資料表從一開始就有 `owner_id`（目前固定為 1）
- 標註記錄 `created_by`、`updated_at`，之後可直接做多人標註與審核
- 資料庫透過 SQLAlchemy 存取，SQLite 之後可換 PostgreSQL
- API 先放一個「永遠通過」的認證 middleware，之後換成真正的登入
- 檔案儲存透過抽象層（本機路徑），之後可換成物件儲存

---

## 10. 授權與依賴

### 10.1 cvlib 本身：Apache-2.0
- [ ] repo 根目錄放 `LICENSE`（Apache-2.0 全文）與 `NOTICE`
- [ ] 引用 YOLOX、RT-DETR 等官方程式碼的檔案，保留原作者的版權聲明並註明修改
- [ ] CI 加入依賴授權檢查（例如 `pip-licenses`），擋下 GPL / AGPL 套件

### 10.2 禁止與注意事項
- **禁止**引用或複製 GPL / AGPL 的程式碼（Ultralytics、YOLOv6/7/9/10 官方實作等）；看論文自己實作沒問題
- **albumentations**：後續版本改為 AGPL 與商業雙授權（AlbumentationsX），資料增強自己寫，不依賴它
- **資料集**：COCO、VOC 的圖片有各自授權，不放進 repo，只提供下載腳本
- **預訓練權重**：使用前確認各權重的授權

### 10.3 權重與資料不進 repo

GitHub 單檔上限 100MB，權重和資料集也會讓 repo 越來越肥，所以一律不放進 git：

| 類型 | 存放方式 |
|---|---|
| 第三方權重（官方 COCO 權重、SAM 2、Grounding DINO 等） | 第一次使用時從**官方來源**下載（GitHub Releases、Hugging Face 等），快取到本機並驗證 SHA256；不重新散布，授權上也最乾淨 |
| cvlib 自己訓練的權重 | 存在 server 的實驗目錄，以實驗 ID 引用 |
| 要公開的 cvlib 權重（例如基準模型） | 上傳到 GitHub Releases（單檔上限 2GB）或 Hugging Face，repo 內只放下載網址與 SHA256 |
| 使用者的圖片、影片、標註 | 資料目錄 |
| 公開資料集 | 只提供下載腳本 |

- 所有資料放在 repo 以外的資料目錄，預設為使用者家目錄下的 `.cvlib/`，可用環境變數 `CVLIB_HOME` 指定
- `.gitignore` 預先排除權重檔（`*.pt`、`*.pth`、`*.onnx`、`*.engine` 等）
- 不使用 Git LFS（免費額度小，且不適合頻繁更新的權重）

### 10.4 技術選型與主要依賴

**Python 環境**
- 開發使用 Python 3.12，支援 3.10～3.13
- 用 uv 管理環境與 lockfile；套件以標準 `pyproject.toml` 定義，使用者也能直接 `pip install`

**後端與核心**
PyTorch（2.7 以上）、torchvision、OpenCV、pycocotools / faster-coco-eval、ONNX、TensorRT（選用）、FastAPI、SQLAlchemy、TensorBoard

**前端**（皆為 MIT 授權）

| 用途 | 選擇 |
|---|---|
| 基礎 | React + TypeScript + Vite |
| UI 元件 | shadcn/ui（Radix + Tailwind） |
| 伺服器資料 | TanStack Query |
| 前端狀態 | Zustand（標註畫布編輯狀態、復原堆疊） |
| 即時更新 | WebSocket（實驗進度、GPU 狀態） |
| 流程圖 | React Flow（@xyflow/react） |
| 標註畫布 | Konva |
| 圖表 | ECharts |
| 多語系 | react-i18next |

---

## 11. Repo 結構（提案）

```
cvlib/
├── cvlib/                  # 核心 Python 套件（不依賴 GUI）
│   ├── core/               # 註冊表、設定系統、schema
│   ├── graph/              # 圖結構 YAML 解析、驗證、建構 nn.Module
│   ├── modules/            # 元件：backbones/ necks/ heads/ layers/
│   ├── assigners/
│   ├── losses/
│   ├── postprocess/
│   ├── data/               # datasets/ transforms/ formats（COCO/YOLO/VOC 轉換）
│   ├── engine/             # trainer、evaluator、ema、checkpoint
│   ├── export/             # ONNX、TensorRT
│   ├── weights/            # 官方權重轉換映射
│   └── cli/
├── configs/
│   ├── models/             # 圖結構 YAML
│   ├── recipes/            # 訓練 recipe
│   └── benchmarks/         # 基準設定
├── server/                 # FastAPI：api/ db/ scheduler/ auth/
├── web/                    # React 前端
├── benchmarks/             # 基準結果（表格、原始紀錄）
├── scripts/                # 資料集下載等
├── tests/
├── docs/
├── LICENSE
└── NOTICE
```

---

## 12. 分期與驗收標準

| 階段 | 內容 | 驗收標準 |
|---|---|---|
| **P1 核心框架** | 註冊表、圖結構 YAML、recipe、Trainer、Evaluator、權重轉換；YOLOX 與 RT-DETR | 兩個模型的官方權重在 COCO val 上 mAP 差距 ≤ 0.3；COCO128 可以訓練並收斂；CLI 可用 |
| **P2 基準** | 補齊 5 個模型；VOC 統一設定訓練；速度量測；CLI 排程器 | 產出第一版基準表格（準確率、速度、大小），所有結果可追溯 |
| **P3 Web GUI v1** | 首頁、實驗排程與即時曲線、結果比較、開圖片／影片推論 | 能從瀏覽器排實驗、看曲線、對影片做推論並匯出 |
| **P4 標註工具 v1** | 見 §8.3.9 的 v1：bbox、分類 tag、屬性、圖片狀態、上傳與資料夾匯入、匯入匯出、模型預標、錯誤分析、指令面板 | 能完成「標註 → 訓練 → 預標 → 修正」的完整閉環 |
| **P5 元件編輯器** | 流程圖編輯、shape 驗證、YAML 雙向轉換、即時統計 | 在 GUI 中修改 YOLOX 的 neck，存檔後能直接排入訓練 |
| **P6 擴充** | SAM 2 輔助標註、polygon/mask、影片內插與追蹤、更多任務 | 依當時需求再定 |

---

## 13. 風險

| 風險 | 影響 | 對策 |
|---|---|---|
| 開發機算力有限 | 暫時無法做完整 COCO 復現 | 分層驗證：權重驗證與 VOC 訓練在任何硬體都能做，完整復現等有設備時再跑 |
| 復現數字對不上 | 基準失去可信度 | 先做權重驗證排除架構與評估錯誤；統一使用 pycocotools |
| 範疇蔓延（尤其標註工具） | 核心框架遲遲做不完 | 嚴格照分期，標註工具功能依優先順序逐步加入 |
| 誤用 GPL / AGPL 程式碼 | 授權衝突 | CI 授權檢查；只參考 Apache / MIT 實作 |
| 新 GPU 的相容性 | 自訂 CUDA kernel 無法執行 | 所有自訂 op 提供純 PyTorch fallback |
| 小卡上 batch 太小導致訓練不穩 | 訓練結果比論文差 | 等效總 batch size 自動換算梯度累積；凍結 BN 等選項；在基準中如實記錄 |

---

## 14. 待決事項

目前沒有待決事項。新的問題在討論中出現時再加到這裡。
