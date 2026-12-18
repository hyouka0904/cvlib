# cvlib

[English](README.md)

cvlib 以純 PyTorch 復現物件偵測論文，在統一的基準規則下比較，並提供 Web GUI：
實驗排程、推論、圖片標註與視覺化的模型編輯器。

> 狀態：開發初期（P1–P5）。尚未在 COCO 上驗證準確率。完整計畫見 [docs/PLAN.md](docs/PLAN.md)。

## 目前可用的功能

- **圖結構模型：** 模型是由已註冊元件組成的 YAML 圖，節點用名稱連線。載入時會做靜態驗證（連線、port 數量、channel 與 stride 推導），再建構成 `nn.Module`。
- **YOLOX**（nano、tiny、s、m、l、x）：參數量與官方一致，官方 COCO 權重可以完整載入。
- **RT-DETR**（ResNet-18／34／50／50-M／101-vd）：混合編碼器、純 PyTorch 的可變形注意力解碼器（不需自訂 CUDA 運算子）、對比去噪，以及官方訓練設定。所有官方 COCO 權重都能完整載入。
- **D-FINE**（N／S／M／L／X，HGNetv2 骨幹）：細粒度分布精修（FDR）、GO-LSD 自蒸餾（FGL + DDF 損失），以及官方兩階段訓練（先強增強，最後幾個 epoch 從最佳權重重啟並更新 EMA）。所有官方 COCO 權重都能完整載入。
- **FCOS**（ResNet-50 FPN，torchvision 版面配置）：P3–P7 共用的 GroupNorm head、中心取樣、focal／GIoU／centre-ness 損失、保持比例縮放（短邊 800、長邊上限 1333）與多階段學習率。head 輸出、損失與偵測結果都與 torchvision 的實作數值一致，其 COCO 權重可一對一轉換。
- **RTMDet**（tiny／s／m／l／x）：CSPNeXt 骨幹與 PAFPN、跨層共用卷積但每層獨立 BatchNorm 的 head、動態軟標籤指派、quality focal loss，以及 MMDetection 的兩階段資料增強（mosaic + 快取 mixup，之後改為大尺度抖動）。參數量與 MMDetection model zoo 一致；參數名稱沿用 MMDetection，其權重可直接對應。
- **訓練引擎：** 依等效 batch 自動換算梯度累積、自動混合精度、EMA、warmup + cosine／constant／multi-step／flat-cosine 學習率、斷點續跑、DDP（Linux）、pycocotools 評估。
- **實驗排程：** 工作（訓練／評估／跑分／推論／匯出／預標）存在資料庫（預設 SQLite），依優先序分配到空閒 GPU，支援回填、保留 GPU 與多卡 DDP（Linux）。排程器重啟後工作仍會被接管，中斷的訓練會從最後的 checkpoint 接續。可暫停、恢復、取消，也能做超參數網格搜尋。
- **Web GUI**（`cvlib serve`）：總覽頁有即時實驗佇列、GPU 狀態，以及論文數字與 cvlib 驗證結果的跑分表；實驗頁有即時指標曲線、日誌與暫停／繼續／取消；實驗比較；圖片與影片推論；模型圖結構與元件庫。介面支援英文與繁體中文、深色與淺色主題；手機可監看實驗。
- **標註工具**（Data 頁面，或 `cvlib annotate`）：專案定義框的類別、各類別的屬性與圖片標籤；資料集可上傳圖片，或直接引用 server 上的資料夾（不複製）；以鍵盤操作的畫框編輯器，自動存檔、可復原；圖片狀態（未標註／標註中／完成／已審核，「完成但沒有框」代表背景圖）；COCO／YOLO／VOC 匯入匯出；統計與自動檢查。模型預標的框以「待確認」顯示，接受後才算正式標註；錯誤分析會標出漏標與誤報。快照會把完成的圖片凍結成 train／val 檔案並排入訓練，形成「標註 → 訓練 → 預標 → 修正」的閉環。
- **元件編輯器**（模型頁 → 在編輯器中開啟，或 `/editor`）：以流程圖編輯模型圖。從元件庫拖曳元件、把輸出連到輸入，用依各元件 schema 產生的表單修改參數；channel、stride、參數量與連線錯誤會即時更新，YAML 檢視同步。節點依分組（骨幹／頸部／頭部）框起來；可以 Shift+拖曳框選多個節點，複製、剪下、貼上或複製一份，也能貼到另一張圖。YAML 裡的註解存檔後會保留。圖存到 `$CVLIB_HOME/configs/models` 後，「訓練」會以既有配方為基礎（資料、排程與資料增強不變，換成新模型）產生新配方，並帶著它開啟排入佇列的對話框。
- **CLI：** 圖結構檢查、訓練、評估、圖片／影片推論、權重下載、實驗排程、標註專案與預標。

## 安裝

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

### Web GUI

```bash
uv pip install -e ".[server]"
cd web && npm ci && npm run build && cd ..   # 建置到 cvlib/server/static
cvlib serve                                  # http://127.0.0.1:8765，API 文件在 /docs
```

伺服器會在背景執行實驗排程器；工作是獨立的子程序，伺服器重啟也不會中斷。`--reserve 0` 可把 GPU 0 保留給 GUI 推論。目前還沒有登入機制：請維持預設的 `127.0.0.1`，遠端伺服器請用 SSH tunnel 連線（標註工具可以登錄 server 能讀取的任何資料夾）。開發前端時在 `web/` 執行 `npm run dev`，搭配 `cvlib serve`（Vite 會代理 `/api`）。

## 快速開始

```bash
cvlib graph configs/models/yolox.yaml --scale s --summary
cvlib predict configs/recipes/yolox_s_coco.yaml 圖片.jpg --weights yolox_s --output out.jpg
cvlib predict configs/recipes/rtdetr_r18vd_coco.yaml 圖片.jpg --weights rtdetr_r18vd --output out.jpg
# 影片也可以；--save 會把每一幀的偵測結果寫成 JSON
cvlib predict configs/recipes/yolox_s_coco.yaml 影片.mp4 --weights yolox_s --output out.mp4 --save dets.json
python scripts/make_synthetic.py ~/.cvlib/datasets/synthetic
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke
cvlib bench configs/recipes/yolox_s_coco.yaml --save benchmarks/results/local
cvlib report benchmarks/results --output benchmarks/TABLE.md
cvlib export configs/recipes/rtdetr_r18vd_coco.yaml --weights rtdetr_r18vd -o rtdetr_r18vd.onnx --check

# 實驗排程：先加入工作，再啟動排程器（Ctrl+C 只停排程器，執行中的工作不受影響）
cvlib queue add configs/recipes/yolox_s_voc.yaml --gpus 1
cvlib queue add configs/recipes/yolox_s_coco.yaml --kind eval -- --weights yolox_s
cvlib queue sweep configs/recipes/yolox_s_voc.yaml --grid optim.lr=0.005,0.01 train.batch=16,32
cvlib queue run
cvlib queue ls          # 另有 show / log / pause / resume / cancel <id>

# 以命令列標註（GUI 的 Data 頁面功能相同）
cvlib annotate new traffic --labels car person bike     # 建立專案 1 與資料集 1
cvlib annotate add-images 1 /data/traffic/images        # 只記錄路徑
cvlib annotate import 1 labels.zip --format yolo
cvlib annotate snapshot 1 --val 0.2                     # 會印出拿來訓練所需的 --set 參數
cvlib prelabel configs/recipes/yolox_s_coco.yaml --dataset 1 --weights yolox_s --conf 0.4
cvlib annotate export 1 out.json --format coco
```

ONNX 匯出需安裝 `.[export]`。輸入 `images`（float32 `[B, 3, H, W]`、BGR、0–255），正規化已內建在圖裡。
YOLOX 輸出未經 NMS 的 `predictions`；RT-DETR 與 D-FINE 輸出 `labels`、`boxes`（xyxy 像素）、`scores`，不需 NMS。FCOS 與 RTMDet 輸出每個點的 `boxes`（xyxy 像素）與各類別 `scores`，尚未過濾門檻與 NMS。

資料集與權重放在 repo 以外的 `$CVLIB_HOME`（預設 `~/.cvlib`）。

## 授權

Apache License 2.0，見 [LICENSE](LICENSE) 與 [NOTICE](NOTICE)。
