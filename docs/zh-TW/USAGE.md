# 使用 cvlib

[README](../../README.zh-TW.md) 背後的完整參考：所有指令、圖形介面、標註快捷鍵與 ONNX 輸出。

- [資料與權重](#資料與權重)
- [模型與模型圖](#模型與模型圖)
- [訓練與評估](#訓練與評估)
- [實驗佇列](#實驗佇列)
- [桌面 APP](#桌面-app)
- [網頁介面](#網頁介面)
- [標註](#標註)
- [元件編輯器](#元件編輯器)
- [實例分割](#實例分割)
- [影像分類](#影像分類)
- [語意分割](#語意分割)
- [關鍵點估計](#關鍵點估計)
- [多物件追蹤與 pipeline](#多物件追蹤與-pipeline)
- [影片骨架追蹤](#影片骨架追蹤)
- [骨架動作辨識](#骨架動作辨識)
- [ONNX 匯出](#onnx-匯出)

## 資料與權重

資料集、權重、執行結果與資料庫都放在專案之外的 `$CVLIB_HOME`（預設 `~/.cvlib`）。recipe 以 `${CVLIB_HOME}` 指稱它。

```bash
cvlib weights list                    # 已登記的權重來源，以及是否已下載
cvlib weights fetch yolox_s           # 下載並檢查 SHA-256（第一次使用時也會自動進行）
cvlib weights merge RUN/best.pt out.pt # 把用 LoRA 訓練的檢查點變成一般權重
python scripts/make_synthetic.py ~/.cvlib/datasets/synthetic   # CPU 試跑用的極小資料集
python scripts/voc_to_coco.py ~/data/VOCdevkit ~/.cvlib/datasets/voc        # Pascal VOC 07+12 轉成 COCO json
python scripts/make_coco_subset.py instances_val2017.json val_500.json --num 500   # 較小的 COCO 子集
```

## 第一次使用

APP 的第一頁與終端的 `/guide` 顯示四個步驟：資料集、模型、訓練、比較。用指令在一個小型的虛構形狀資料集上做同樣的事（CPU 上幾分鐘）：

```bash
cvlib annotate practice                          # 60 張標註好的圖片，和 6 張讓你自己標
cvlib annotate train 1 yolox_synthetic_smoke     # 凍結資料集 1 並排入在它上面的訓練
cvlib daemon start                               # 執行佇列
cvlib compare 1 yolox_s_coco                     # 完成之後：和公開模型並排
```

和別人一起標註：`annotate assign`、`annotate second`、`annotate agree` 與 `annotate settle` 分配工作、比較兩個人的標註並合併成一份（[多人標註](features/annotation.md#多人標註)）。

`annotate train` 適用於任何相配的資料集與 recipe。更新 cvlib 或加裝套件：[安裝 cvlib](guides/install.md)。

## 模型與模型圖

模型是由登記過的元件組成的 YAML 圖。每個節點寫明元件、引數與輸入（`in`）；cvlib 檢查接線、推算通道與 stride，再建立 `nn.Module`。節點可以以任意順序出現。介面的元件庫頁列出每個元件的接口與引數。

```bash
cvlib graph configs/models/yolox.yaml --scale s --summary   # 每個節點的形狀與參數
```

| 系列 | 版本 | Recipe | 官方權重 |
| --- | --- | --- | --- |
| YOLOX | nano, tiny, s, m, l, x | `yolox_*_coco`, `yolox_s_voc` | 每個張量都對應得上 |
| RTMDet | tiny, s, m, l, x | `rtmdet_*_coco` | 轉換器依 MMDetection 的格式撰寫；尚未取得真正的檔案 |
| FCOS | ResNet-50 FPN | `fcos_r50_fpn_coco` | 轉換 torchvision 的權重；輸出與 torchvision 數值相符 |
| RT-DETR | R18 / R34 / R50 / R50-M / R101 (vd) | `rtdetr_*_coco`, `*_voc` | 每個張量都對應得上 |
| D-FINE | N, S, M, L, X | `dfine_*_coco` | 每個張量都對應得上 |
| Mask R-CNN（實例分割） | ResNet-50 FPN | `mask_rcnn_r50_fpn_coco` | GluonCV 的權重，每個張量都對應得上 |
| YOLOX-Seg（實例分割） | nano … x | `yolox_s_seg_coco`, `yolox_seg_synthetic_smoke` | 無（cvlib 的基準模型；見[實例分割](#實例分割)） |

每個系列另有 `*_synthetic_smoke` recipe，能在 CPU 上用合成資料集在數秒內訓練完。

## 訓練與評估

```bash
cvlib train configs/recipes/yolox_synthetic_smoke.yaml --work-dir runs/smoke
cvlib train configs/recipes/yolox_s_coco.yaml --set train.batch=32 optim.lr=0.01   # 覆寫任何鍵
cvlib train ... --resume runs/x/last.pt
cvlib train ... --weights runs/x/best.pt        # 從這些權重開始，取代 recipe 的 `pretrained`

# Linux，多張 GPU
torchrun --standalone --nproc_per_node=2 -m cvlib train configs/recipes/yolox_s_coco.yaml --work-dir runs/yolox_s

cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s            # COCO 指標
cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s --errors   # 再加上 AP50 損失在哪裡
cvlib eval ... --save benchmarks/results/local/yolox_s.json               # 供 `cvlib report` 使用的紀錄

cvlib bench configs/recipes/yolox_s_coco.yaml --save benchmarks/results/local   # 參數量、GFLOPs、延遲
cvlib report benchmarks/results --output benchmarks/TABLE.md

cvlib predict configs/recipes/yolox_s_coco.yaml image.jpg --weights yolox_s --output out.jpg
cvlib predict configs/recipes/yolox_s_coco.yaml images/ --weights yolox_s --output drawn/   # 每個檔案一行 JSON 與一張畫好的圖片
cvlib predict configs/recipes/yolox_s_coco.yaml clip.mp4 --weights yolox_s --output out.mp4 --save dets.json
```

一次訓練會寫出 `last.pt`、`best.pt`、`metrics.jsonl`、`run_info.json`（環境、recipe 雜湊、種子），並在最終評估之後寫出 `errors.json`。

**錯誤分析。** AP50 的每個誤報都歸為一種：「類別錯誤」（與另一類別的框 IoU ≥ 0.5）、「重複偵測」、「定位不準」（類別正確，0.1 ≤ IoU < 0.5）、「類別與定位皆錯」或「背景誤報」（與所有框 IoU < 0.1）；沒有被找到的框是「漏檢」。cvlib 對每一種回報：只修正這一種時 AP50 會提高多少。想法來自 TIDE（Bolya et al., ECCV 2020）；實作是 cvlib 自己的。

## 終端介面

```bash
cvlib                   # 在終端中顯示 GPU、佇列、曲線與指令，也可透過 SSH 與在 tmux 中使用
```

它會為佇列啟動背景服務，所以離開（`q`）或斷線之後訓練仍會繼續。`?` 列出按鍵，`/` 開啟指令列（`Tab` 自動補完）：`/new`、`/train yolox_s_coco`、`/eval 12`、`/compare 12 13`。完整說明：[終端介面](features/terminal-interface.md)。

## 你自己的模組

```bash
cvlib modules add attention.py          # 含 nn.Module 類別的檔案或資料夾
cvlib modules                           # 列出類別與引數；`cvlib modules rm attention` 移除登記
cvlib modules check attention.ChannelGate --in 256/16
```

之後它們就是模型編輯器（「我的模組」）與模型圖檔案（`type: attention.ChannelGate`）的元件。每次訓練都會保存一份程式碼。教學與規則：[自己的模組](features/own-modules.md)。

自己的 loss、指標與整個訓練迴圈用法相同（[自己的 loss 與訓練迴圈](features/own-training.md)）：

```bash
cvlib modules add my_losses.py          # 函式：loss(output, targets) -> 一個數字
cvlib try recipe.yaml --set "losses=[criterion, {type: my_losses.focal, weight: 0.5}]"   # 一批資料，不保留任何東西
cvlib modules recipe my_scene.Scene     # 為具有 training_step(batch) 的類別產生 recipe
cvlib queue add my_scene.yaml --try     # 一批資料通過才排入
```

## 實驗佇列

工作（train、eval、bench、predict、export、prelabel）在資料庫中等待，依優先順序在空閒的 GPU 上開始。工作是獨立的行程：排程器重新啟動不影響它們，中斷的訓練會從最後的檢查點接續。

需要配方的指令可以用路徑，也可以只寫名稱（`yolox_s_voc`，和終端介面的 `/train` 相同）；配方不存在時會直接拒絕，不會排入佇列。

```bash
cvlib queue add configs/recipes/yolox_s_voc.yaml --gpus 1
cvlib queue add configs/recipes/yolox_s_coco.yaml --kind eval -- --weights yolox_s
cvlib queue sweep configs/recipes/yolox_s_voc.yaml --grid optim.lr=0.005,0.01 train.batch=16,32
cvlib daemon start      # 在背景執行佇列；另有 status / stop
cvlib queue run         # 或在這個終端執行：Ctrl+C 停止排程器，不影響執行中的工作
cvlib queue ls          # 另有 show / log / pause / resume / cancel <id>、priority <id> <n>
```

- 同一時間只有一個程式執行佇列：背景服務、`cvlib serve` 或 `cvlib queue run`。
- 其他人的程式佔用超過 1000 MB 的 GPU 不會分到工作（`--others-mb`、`--ignore-others`）。`--reserve 0` 保留 GPU 0。

## 多種子與消融

```bash
cvlib study parts configs/recipes/yolox_s_voc.yaml       # 哪些部分可以拿掉
cvlib study add configs/recipes/yolox_s_voc.yaml --seeds 3 --without aug:mosaic_prob train.ema --vary optim.lr=0.005,0.02
cvlib study show 1                                       # 平均 ± 標準差、與基準的差異、結論
cvlib study table 1 ablation.tex                         # 或 .md、.csv
```

`--stop` 會提前停止明顯較差的訓練。實驗組檔案、使用的檢定與限制：[實驗設計](features/experiment-design.md)。

## 訓練之前

```bash
cvlib preview configs/recipes/yolox_s_voc.yaml            # 增強後的圖片與標籤，存成 preview.png
cvlib analyze explore configs/recipes/yolox_s_voc.yaml    # 訓練與驗證資料中的重複、異常的圖片
cvlib analyze explore photos/ --pool unlabelled/ --suggest 50 --features dinov2   # 接下來該標什麼
cvlib analyze profile configs/recipes/yolox_s_voc.yaml    # 時間與記憶體花在哪裡
```

各工具能找出與找不出什麼：[資料探索](features/data-exploration.md)。

## 微調大型模型

```bash
cvlib train configs/recipes/dinov2_vits14_cls.yaml        # DINOv2 骨幹，LoRA
cvlib train configs/recipes/resnet18_cls.yaml --set 'distill={teacher: {recipe: runs/big/recipe.yaml, path: runs/big/best.pt}}'
```

骨幹、LoRA 與蒸餾：[微調](features/fine-tuning.md)。

## 分析模型

```bash
cvlib analyze compare 12 15                    # 兩個已完成的工作，逐樣本比較
cvlib analyze robust 12 15 --queue             # 雜訊、模糊、天氣、壓縮，各五種強度
cvlib analyze features 12 --node res5          # 樣本的分布圖
cvlib analyze pictures 12 15 --out figure2 && cvlib analyze figure figure2 figure2.pdf --label 1=Ours
cvlib analyze explain 12 cat.jpg               # 熱力圖：模型對哪裡有反應
```

各工具能說明與不能說明什麼：[模型分析](features/model-analysis.md)。

## 桌面 APP

```bash
cvlib app                  # 選擇這台電腦或另一台機器
cvlib app me@lab-machine   # 直接連到一台機器；那裡需要有帶 `server` 套件組的 cvlib
```

視窗顯示下述的網頁介面，另有系統的檔案視窗、工作結束時的通知，並以 `ssh` 連到其他機器：[桌面 APP](features/desktop-app.md)。

## 網頁介面

```bash
cvlib serve             # 印出帶有你的金鑰的網址：http://127.0.0.1:8765/?token=…
```

- 除非背景服務正在執行，否則伺服器也會執行排程器。`--reserve 0` 保留 GPU 0 供介面推論使用。
- 開啟印出的網址。其中的金鑰會擋住同一台機器的其他使用者；請不要分享。從別台機器連線請使用 SSH 通道。程式請傳送 `Authorization: Bearer <key>`；`--no-token` 關閉檢查（[詳細說明](features/server-and-gui.md#存取控制)）。
- `cvlib serve --no-gui` 只提供 API；前端開發：[開發環境設定](guides/setup.md#網頁介面)。
- 第一次開啟時會開始導覽（僅限桌面版面）。「跳過引導」或 Esc 會結束且不再出現；方向鍵逐步前進，設定 →「開始導覽」或指令面板可以再次執行。
- 每一頁都可以用 Ctrl+K 開啟指令面板。

## 標註

專案保存類別標籤（可有屬性）與圖片標籤；資料集保存圖片與影片，可以上傳，或直接引用伺服器讀得到的資料夾。

```bash
cvlib annotate new traffic --labels car person bike     # 專案 1 與資料集 1
cvlib annotate add-images 1 /data/traffic/images        # 圖片與影片，留在原處引用
cvlib annotate import 1 labels.zip --format yolo        # coco / yolo / voc；--polygons 保留 COCO 多邊形；會加入 zip 中的圖片
cvlib annotate import 2 photos/ --format folders       # 分類：每個類別一個資料夾（zebra/0001.jpg）
cvlib annotate import 3 clips/ --format folders        # 以 --task video 建立的專案的影片（run/0001.mp4）
cvlib prelabel configs/recipes/yolox_s_coco.yaml --dataset 1 --weights yolox_s --conf 0.4
cvlib prelabel ... --mode analyze                       # 標出誤報與漏掉的框
cvlib annotate snapshot 1 --val 0.2 --test 0.1          # 把完成的項目凍結成 train / val / test
cvlib annotate train 1 yolox_s_voc --also 2 3            # 同時用一個專案的資料集 1、2、3 訓練
cvlib annotate test 12                                  # 用測試部分為訓練工作 12 評分
cvlib annotate export 1 out.json --format coco
cvlib annotate export 1 out.zip --format coco --frame-step 5   # 影片：影格會放進 zip
cvlib annotate export 1 mot.zip --format mot                    # 影片軌跡，作為 MOTChallenge 標準答案
```

- **狀態。** 未標註 → 標註中 → 完成 → 已審。沒有框的「完成」表示背景。
- **預標註**在接受之前是待確認。影片上，模型每 `--video-step` 格執行一次，框會連成待確認的軌跡。
- **錯誤分析**（`--mode analyze`）標出漏掉的框（`fn`），並把無法解釋的偵測加為待確認的 `fp` 框；影片則檢查每個關鍵影格與每 `--video-step` 格。
- **影片**以軌跡標註：畫出框，在之後的影格移動它就會加入關鍵影格，中間的影格以內插得到。匯出與快照取關鍵影格，以及軌跡涵蓋範圍內每 N 格一格。
- **多邊形**以其外框訓練偵測模型；COCO 匯出也會把多邊形寫成分割。
- 資料集頁的「**最沒把握**」把模型最懷疑的預測排在最前面：最值得修正的那些。
- **快照**讓同一部影片的影格留在同一邊。它可以保留測試部分、讓同一段錄影不分開，並沿用檔案原本的切分（[詳細說明](features/annotation.md#訓練驗證與測試)）。
- **其他專案類型**：旋轉框、文字、異常、全景區段與影片中的物件遮罩，各有自己的工具、格式、訓練與預標註：見[標註](features/annotation.md#旋轉框文字異常區段與影片物件)。

### 快捷鍵

| 按鍵 | 動作 |
| --- | --- |
| 拖曳 · 拖曳框 · 拖曳控制點 | 畫 · 移動 · 調整大小 |
| B / G / S | 框／多邊形／智慧工具（點選物件：Segment Anything） |
| R · [ ] · { } | 旋轉框工具 · 旋轉 1° · 旋轉 15°（旋轉框與文字專案） |
| N · Enter | 圖片正常（異常專案） · 輸入所選框的文字（文字專案） |
| 點選，再點第一個點或 Enter | 放置多邊形的點，封閉多邊形 |
| 拖曳頂點 · 拖曳中點 · Alt+點選頂點 | 移動／加入／移除多邊形的點 |
| Shift+拖曳 | 在另一個形狀上開始畫新形狀 |
| 1–9 · Del · Tab | 設定類別 · 刪除 · 下一個形狀 |
| A · Shift A · X · Shift X | 接受 · 全部接受 · 拒絕 · 全部拒絕預測 |
| H · F · 滾輪 · Space 或中鍵拖曳 | 隱藏預測 · 符合視窗 · 縮放 · 平移 |
| ← → · Enter · Shift Enter | 上一個／下一個項目 · 完成 · 已審 |
| Ctrl Z · Ctrl Shift Z · Ctrl S | 復原 · 重做 · 儲存 |
| , . (Shift ×10) | 上一格／下一格 |
| [ ] · Home End | 上一個／下一個關鍵影格 · 第一格／最後一格 |
| P 或 Space · O · E | 播放／暫停 · 在此結束所選軌跡 · 下一個有錯誤的影格 |

## 元件編輯器

模型 →「在編輯器中開啟」，或 `/editor?graph=<id>`。

- 從元件清單拖入元件，把輸出（下方）接到輸入（上方）。引數在由元件規格產生的表單中編輯。
- 通道、stride、參數量與接線錯誤隨著輸入更新；YAML 檢視保持同步。
- Shift+拖曳框選多個節點。Ctrl+C / X / V / D 複製、剪下、貼上與重複，也可以貼到另一張圖；Ctrl+A 全選。
- 儲存時保留 YAML 中的註解。
- 「儲存」寫出 `$CVLIB_HOME/configs/models/<name>.yaml`。「訓練」從既有的 recipe 衍生出新的（資料、排程與增強相同，換上新模型），並開啟排入工作的視窗。

## 實例分割

只處理圖片。模型圖宣告 `task: instance_seg`；範本是 `configs/models/yolox_seg.yaml`（YOLOX-Seg）。

**基準模型。** YOLOX 的骨幹、頸部與 SimOTA 分配，加上 YOLACT 式的遮罩（Bolya et al., 2019，依論文撰寫）：`MaskProto` 節點把 stride 8 的層級轉成 stride 4 的 32 張原型遮罩，`YOLOXSegHead` 為每個 anchor 對每張原型預測一個係數，偵測的遮罩是兩者乘積的 sigmoid，再裁到它的框內。單階段，沒有 RoI 運算。沒有可對照的論文數字；它是基準模型，不是復現。

**從圖形介面。**

1. 「資料與標註」：在標註編輯器中畫多邊形 (`G`)，或匯入 COCO（「保留多邊形分割標註」預設開啟）。把圖片標為完成。只有框的快照不能用於這些模型。
2. 「模型」：篩選「實例分割」，開啟 `yolox_seg`，「在編輯器中開啟」。
3. 修改，「儲存」，再按「訓練」：只提供相同任務的基準 recipe（`yolox_seg_synthetic_smoke`、`yolox_s_seg_coco`）。
4. 「資料與標註」→ 資料集 →「拿來訓練」：選擇衍生的 recipe。它會進入一般佇列。
5. 「實驗」→ 該次執行：「Mask AP（遮罩）」與「Box AP（框）」圖表。
6. 資料集 →「預標」，使用已完成的訓練工作：預測成為待確認的多邊形。
7. 在標註編輯器中接受 (`A`)、拒絕 (`X`) 或拖曳頂點修正。

**指令列。**

```bash
cvlib train configs/recipes/yolox_seg_synthetic_smoke.yaml --work-dir runs/seg
cvlib eval configs/recipes/yolox_seg_synthetic_smoke.yaml --weights runs/seg/best.pt
cvlib predict configs/recipes/yolox_seg_synthetic_smoke.yaml img.jpg --weights runs/seg/best.pt --output out.jpg
```

**資料規則。**

- 每個實例的遮罩來自它的類別與多邊形（或 RLE）。多邊形以 pycocotools 轉成像素，與 COCO 評估使用的相同。
- 訓練使用 `seg` 增強流程：HSV、水平翻轉、縮放與隨機仿射（`affine_prob`、`degrees`、`translate`、`scale`、`shear`）。每一項都會一起移動圖片、框與多邊形。離開圖片或小於 `min_box_size` 的實例，會同時從框、類別與遮罩中移除。遮罩不能使用 mosaic、mixup 與 `train.multi_scale`。
- **只有框的實例**（有框、沒有多邊形）保留框與類別的 loss。絕不會把矩形當作它們的遮罩：它們不計入遮罩 loss。計算 Mask AP 時成為忽略的 crowd 區域；Box AP 正常計算。排入執行時會以數量與例子圖片提醒。訓練集完全沒有多邊形時會拒絕執行。

**排入前的檢查。** 排程器、工作 API、「拿來訓練」與編輯器的「訓練」會以易懂的訊息拒絕：

- 分割模型圖搭配偵測的 criterion、postprocess 或增強流程（反之亦然）；
- 輸出 head 與任務不符的模型圖。

**指標。** 框的指標保留原名（`AP`、`AP50`……）；遮罩指標是 `mask_AP`、`mask_AP50`……。`best.pt` 依 `mask_AP` 選擇。

**輸出與預標註。** 遮罩會貼回原圖（任何縮放方式）。`cvlib predict` 與推論 API 為每個偵測加上 `polygon`（平面的 `[x1, y1, …]`，原圖像素）。一個遮罩變成一個多邊形：

- 只保留最大的連通部分；
- 填滿孔洞；
- 簡化輪廓（Douglas–Peucker，1 px），與遮罩可能相差約一個像素；
- 空的遮罩沒有多邊形，並會計數（預標註日誌中的 `empty_masks`）。

影片以框預標註。

## 影像分類

每張圖片一個類別（單標籤、多類別）。基準模型是 ResNet-18（`resnet18_cls`），由 `configs/recipes/resnet18_cls.yaml` 以 torchvision 的 ImageNet 權重初始化；試跑 recipe 在合成的顏色資料集上從頭訓練，CPU 上只需數秒。

```bash
python scripts/make_synthetic_cls.py $CVLIB_HOME/datasets/synthetic_cls --scenes 160   # red / green / blue
cvlib train configs/recipes/resnet18_cls_synthetic_smoke.yaml
cvlib eval runs/<run>/recipe.yaml --weights runs/<run>/best.pt               # top-1、macro F1、混淆矩陣
cvlib predict runs/<run>/recipe.yaml images/ --weights runs/<run>/best.pt     # 每張圖片一行 JSON
cvlib annotate new animals --labels cat dog bird --task classify              # 類別 = 圖片標籤
cvlib prelabel runs/<run>/recipe.yaml --dataset 1 --weights runs/<run>/best.pt
```

- **資料。** 標註只有 `category_id` 的 COCO 式檔案，或每個類別一個資料夾。沒有類別或有多個類別的圖片會略過並計數。
- **類別對照表。** 類別（編號與名稱，依類別編號排序）保存在檢查點與執行的 recipe 中。以不同的類別清單評估、接續、預標註或在 pipeline 中使用分類器時，會停在第一個不同的索引。
- **best.pt** 是驗證 top-1 最高的 epoch（相同時取驗證 loss 較低的）。
- **介面。** 資料與標註 →「新增專案」→「影像分類」。在標註工具中，1–9 選擇類別，A／X 接受或拒絕模型的建議，Enter 完成圖片。訓練之前，資料集頁顯示有多少圖片可用，以及其他圖片被排除的原因（未標註、只有待確認的預測、多個類別、未完成、影片）。實驗頁顯示 top-1、macro F1、混淆矩陣（點選格子可看圖片）、各類別數量與分錯的圖片。
- **Pipeline。** 範本 `classify-images`（圖片 → 分類器）與 `detect-classify`（圖片 → 偵測模型 → 裁切 → 分類器）。每個偵測與其類別列在 `objects.jsonl` 與結果頁。
- **不在本節：** 一張圖片多個類別（[多標籤](features/multi-label.md)），以及影片（[影片分類](features/video-classification.md)）：每個檔案一個類別，或時間軸上每個段落一個類別。

## 語意分割

每個像素一個類別；未標註的像素會忽略。基準模型是帶 FPN 解碼器的 ResNet-18（`resnet18_seg`）；試跑 recipe 在合成的形狀資料集上從頭訓練，CPU 上約一分鐘。

```bash
python scripts/make_synthetic_seg.py $CVLIB_HOME/datasets/synthetic_seg   # 背景／方形／圓盤，編號 1、2、5
cvlib train configs/recipes/resnet18_seg_synthetic_smoke.yaml
cvlib eval runs/<run>/recipe.yaml --weights runs/<run>/best.pt --save       # mIoU、像素準確率、各類別 IoU
cvlib predict runs/<run>/recipe.yaml images/ --weights runs/<run>/best.pt --output seg_out/   # masks/, overlay/, classes.json
cvlib annotate new streets --task semantic_seg --labels background road car
cvlib annotate import 1 masks.zip --format masks
cvlib prelabel runs/<run>/recipe.yaml --dataset 1 --weights runs/<run>/best.pt --conf 0.5
cvlib annotate export 1 out.zip --format masks
```

- **遮罩。** 與圖片同大小的 8 位元 PNG；值是類別編號（1–254），`0` = 未標註（訓練與指標都忽略），`255` 保留（VOC 的 255 匯入為 0）。請把 `background` 當成類別塗上：未標註不是背景。類別對照表（編號、名稱、顏色）保存在快照、檢查點、執行的 recipe、報告與 pipeline 的 `classes.json`。
- **指標。** 對標準答案或預測中出現的類別計算 mIoU（兩者都沒有的類別不列入；只被預測的為 0）、像素準確率與各類別 IoU，在原圖大小上計算。**best.pt** 依 mIoU。
- **介面。** 資料與標註 →「新增專案」→「語意分割」（已預填 `background`）。遮罩編輯器以多邊形 (P)、筆刷（B，`[` `]` 改變大小）或點選物件（G，Segment Anything；權重在第一次使用時下載）選取像素。選取範圍可以塗上類別 (F)、清除為未標註 (E)，或接受 (A)／拒絕 (X) 其中的預測。重疊規則（取代／保留）、不透明度、縮放與復原都在頁面上。資料集頁在訓練前顯示可用／全部忽略／部分標註／無效的圖片（*include partial* 讓未完成的圖片只以已標註的像素訓練）。實驗頁顯示 val loss、mIoU、像素準確率、各類別 IoU，以及每張驗證圖片的標準答案、預測與錯誤像素。
- **預標註**只把預測寫到未標註的像素；低於信心門檻的像素維持未標註，重新執行會保留你確認過的一切。
- **Pipeline。** 範本 `segment-images`（圖片 → 分割模型 → 遮罩輸出）：原圖大小的類別遮罩、彩色疊圖與 `classes.json`。
- **相關：** [全景分割](features/panoptic-segmentation.md)與[影片中的物件](features/video-object-segmentation.md)是獨立的任務。

## 關鍵點估計

Top-down 的 2D 關鍵點：每個實例是一個框加上專案骨架的點，順序固定。基準模型是帶熱圖 head 的 ResNet-18（`resnet18_kpt`）。試跑 recipe 在合成的風箏資料集（5 個點，以顏色區分左右）上從頭訓練，CPU 上約 30 秒。對人，`simplepose_r18_coco` 與 `simplepose_r50_coco` 附有官方 COCO-17 權重，不需要訓練（[詳細說明](features/keypoint-estimation.md#使用官方權重的人體關鍵點)）。

```bash
python scripts/make_synthetic_kpt.py $CVLIB_HOME/datasets/synthetic_kpt   # 120 張訓練／30 張驗證風箏圖
cvlib train configs/recipes/resnet18_kpt_synthetic_smoke.yaml --set schedule.epochs=15
cvlib eval runs/<run>/recipe.yaml --weights runs/<run>/best.pt --save                    # 標準答案框上的 PCK
cvlib eval runs/<run>/recipe.yaml --weights runs/<run>/best.pt --det-boxes dets.json     # 偵測框上的 PCK
cvlib predict runs/<run>/recipe.yaml img.png --weights runs/<run>/best.pt --boxes boxes.json
cvlib predict runs/<run>/recipe.yaml img.png --weights runs/<run>/best.pt --det-recipe det.yaml --det-weights det.pt
cvlib annotate new kites --task keypoint --labels kite --skeleton kite5   # 或 coco_person，或 JSON 檔
cvlib annotate import 1 person_keypoints.json --format coco
cvlib prelabel runs/<run>/recipe.yaml --dataset 1 --weights runs/<run>/best.pt --conf 0.2
```

- **骨架。** 依順序排列的關鍵點名稱、顯示用的連線、左右翻轉配對（水平翻轉增強時交換），以及可選的 OKS sigma。順序就是標籤格式。它保存在快照、檢查點、報告與 pipeline 輸出中，每一處都會檢查。不符時會指出差異（缺少的點、另一種順序、不同的翻轉配對）。
- **標籤。** 點是圖片像素；`(0, 0)` 是左上角。可見性與 COCO 相同：
  - `2`：可見；
  - `1`：被遮住但位置已知（除非設定 `keypoints.use_occluded: false`，否則會訓練與評估）；
  - `0`：未標註（忽略）。
- **指標。** PCK@0.1（另有 0.05 與 0.2）：點與答案相距在標準答案框長邊的 0.1 倍之內算正確。回報整體、各關鍵點與只計可見點的數值，以及平均像素誤差與 NME。骨架有 sigma 時才回報 OKS AP。**best.pt** 依 PCK。
- **介面。**
  - 資料與標註 →「新增專案」→「關鍵點估計」：選擇範本或寫出骨架。
  - 關鍵點編輯器為每個實例畫框 (B)、以點選依序放置各點 (P) 並可拖曳；V 切換可見／被遮住，Delete 移除點。
  - 資料集頁列出快照會使用的實例，以及依原因分類的被排除實例。
  - 實驗頁顯示各關鍵點的 PCK，以及每張圖片的標準答案、預測與誤差線。
- **預標註**在你畫好的框中填入待確認的點（虛線，附信心）。逐點接受 (A)、拒絕 (X) 或拖曳。重新執行會保留你確認、修正或拒絕過的每個點。
- **Pipeline。** 範本 `detect-keypoints`（圖片 → 偵測模型 → 裁切 → 關鍵點 → 疊圖 + JSON）分別接收偵測模型與關鍵點模型。兩者都能用一個關鍵點專案訓練：關鍵點 recipe，以及使用相同框的偵測 recipe。每個偵測保留索引、框、類別、分數與骨架，點以原圖像素表示。
- **修正影片：** 在骨架追蹤執行的頁面選擇「送到標註」→「包含關鍵點」，會依 Track ID 開啟每個影格的點供審核。再次送入新的執行時，修正會保留；以「骨架軌跡」匯出會得到供動作辨識使用的 `poses.jsonl`（[詳細說明](features/keypoint-estimation.md#影片)）。
- **影片：** 範本 `track-keypoints` 以追蹤器跟隨每個物件，並在每個偵測到它的影格估計關鍵點；見[影片骨架追蹤](#影片骨架追蹤)。
- **尚未支援：** bottom-up 模型、一個專案中有多個骨架。空間中的位置：[3D 人體姿態](features/pose-3d.md)。

## 多物件追蹤與 pipeline

追蹤是推論步驟，不是訓練任務。任何訓練好的偵測模型（YOLOX、RTMDet、FCOS、RT-DETR、D-FINE）或 YOLOX-Seg 都能供應追蹤器，追蹤器也不依賴供應它的模型。

**追蹤器。**

| 追蹤器 | 論文 | 說明 |
| --- | --- | --- |
| `bytetrack`（預設） | Zhang et al., ECCV 2022 | 兩次關聯：先高分框，再以低分框（低至 `track_low_thresh`，0.1）配對剩下的軌跡 |
| `sort` | Bewley et al., ICIP 2016 | 一次 IoU 關聯；捨棄低於 `det_thresh` 的框 |

兩者都依論文撰寫（SORT 的官方程式碼是 GPL，沒有使用）。兩者都有 Kalman filter、以 IoU 進行的 Hungarian 配對、Tracked → Lost → Removed 狀態、每部影片各自的 ID 計數（每個序列重設），以及依影片 FPS 調整的軌跡壽命。不同類別絕不互相配對（`class_aware: true`）。實例分割以框配對軌跡，每條軌跡保留其偵測的遮罩。

> [!IMPORTANT]
> ByteTrack 需要低分的框。請讓模型的 `conf` 等於或低於 `track_low_thresh`（追蹤的預設 `conf` 是 0.05）。模型濾掉追蹤器會用到的分數時，pipeline 檢查會提醒。

**指令列。**

```bash
# 附標準答案的合成影片（以及可用來訓練的偵測資料集）
cvlib track synth ~/.cvlib/datasets/synthetic_mot --seeds 0 1 2 --frames 240 \
  --detection-dataset ~/.cvlib/datasets/synthetic_mot/det
cvlib train configs/recipes/yolox_tiny_mot_synthetic.yaml --work-dir runs/det

# 追蹤一部影片；--gt 會加上指標與錯誤清單
cvlib track run video.mp4 --recipe configs/recipes/yolox_tiny_mot_synthetic.yaml \
  --weights runs/det/best.pt --tracker bytetrack --param track_thresh=0.6 \
  --gt video/gt/gt.txt --out runs/track --save-pipeline track.yaml

# 在一部影片上比較每個模型 x 追蹤器，每個模型只計算一次偵測
cvlib track compare video.mp4 --model recipe.yaml=best.pt --tracker sort bytetrack \
  --gt video/gt/gt.txt --out runs/compare

# 評估 MOTChallenge 檔案（一個檔案，或含 <sequence>.txt 的資料夾）
cvlib track eval gt/gt.txt pred.txt --save eval.json
```

`--job <id>` 使用已完成訓練工作的 recipe 與 `best.pt`。一次執行寫出 `outputs/video/<seq>.mp4`、`outputs/mot/<seq>.txt`（MOTChallenge）、`outputs/json/<seq>.json`、`tracks/<node>/<seq>.jsonl` 與 `result.json`（指標、錯誤、時間、警告、來源紀錄）。

**指標。** HOTA、DetA、AssA、MOTA、MOTP、IDF1、IDSW、FP（`CLR_FP`）、FN（`CLR_FN`）、Frag、MT/PT/ML 與 FPS；CLEAR 與 Identity 使用 IoU 0.5。`scripts/check_trackeval.py` 逐一與 TrackEval（commit 12c8791）核對數字；TrackEval 本身不是相依套件。時間分為偵測模型、追蹤器、繪圖與端到端。

**錯誤。** `result.json` 列出每次 ID 切換、遺失的軌跡、中斷、誤報、漏報與位置不準的框（IoU < 0.7），附影格、標準答案與 Track ID。連續的影格算一次。這裡的 Frag 只計軌跡遺失之後的情況；TrackEval 的 Frag 也計入物件從標準答案中消失後重新配對的情況，所以可能較高。

**偵測快取。** 偵測依影片快取在 `$CVLIB_HOME/cache/detections`，鍵包含影片內容（SHA-256）、權重內容、模型簽章（模型圖、類別、輸入大小、縮放、後處理）、`conf`、類別篩選、遮罩與影格範圍。改變其中任何一項都會重新計算；只換追蹤器則重複使用偵測。被取消的執行不會留下不完整的項目。`--no-cache` 略過快取。

**Pipeline。** pipeline 是由有型別的節點組成的 YAML 圖：

| 類別 | 節點 |
| --- | --- |
| 輸入 | `video_input`（一部影片或一個影片資料夾；start / end / stride）、`image_input` |
| 模型 | `detection_model`、`instance_seg_model`：範本 + 權重、你的模型圖，或一個訓練工作 |
| 追蹤器 | `bytetrack`, `sort` |
| 視覺化 | `visualization`（框、遮罩、ID、軌跡線） |
| 輸出 | `video_output`、`json_output`、`mot_output`（可用 `ground_truth` 評估） |

接口型別：`Image`、`VideoFrame`、`Detections`、`InstanceMasks`、`Tracks`、`RenderedFrame`。`VideoFrame` 接口接受 `Image`，`InstanceMasks` 可以接到 `Detections` 輸入；其他情況會指出節點名稱並拒絕。

```bash
cvlib pipeline template                       # 列出範本
cvlib pipeline template track-video > p.yaml  # 從其中一個開始
cvlib pipeline validate p.yaml
cvlib pipeline run p.yaml --set nodes.tracker.type=sort nodes.tracker.params.max_age=30
cvlib queue add p.yaml --kind pipeline        # 或排入佇列
```

影格逐一通過圖，所以記憶體不會隨影片變長而增加。輸出先寫到 `.partial/`，執行完成後才移到 `outputs/`。pipeline 不能從中途接續：當機或取消之後重新啟動的工作會從第 0 格重來，日誌會說明。

**從圖形介面。**

1. 「Pipeline」：從範本開始、開啟已儲存的 pipeline，或匯入 YAML。
2. 編輯器與元件編輯器共用畫布。從清單拖入節點，連接顏色相符的接口。檢視面板編輯所選節點：選擇 recipe、權重或已完成的訓練工作、影片與標準答案。狀態列隨輸入檢查；「檢查」還會載入權重並開啟影片。
3. 「儲存」（複製、匯出 YAML 與刪除在「Pipeline」頁），再按「執行」：可設定覆寫、優先順序與參數掃描，例如 `nodes.tracker.type=[sort,bytetrack]`。工作會進入一般佇列。
4. 「實驗」→ 工作 →「查看追蹤結果」：帶有 ID、軌跡線、遺失軌跡與標準答案的影片；軌跡表；指標與時間；錯誤清單，點選會跳到該影格並顯示前後影格。
5. 「送到標註」：軌跡成為新的或既有專案中該影片的待確認關鍵影格軌跡。手動與已接受的軌跡會保留；先前待確認的追蹤結果會被取代；ID 會移到使用中的編號之後。
6. 在標註編輯器中可對每條軌跡：更改 ID（使用中的 ID 會合併）、合併、在目前影格切開、刪除影格範圍、從這個影格起交換 ID（修正 ID 切換）、接受或拒絕。會讓同一影格出現兩個框的合併會被拒絕，並指出影格。每次編輯都能復原與重做，並自動儲存。
7. 資料集 →「匯出」→ MOT 會寫出 MOTChallenge 追蹤資料集。

**加入追蹤器。** 繼承 `cvlib.tracking.base.Tracker`，給它 pydantic 的 `Params`，實作 `update(detections, frame)` 與 `reset(frame_rate)`，並以 `@TRACKERS.register("name")` 登記。它就會成為 pipeline 節點、`--tracker` 的選項，以及帶參數表單的清單項目，不需要其他修改。其他節點類型繼承 `cvlib.pipeline.nodes.Node`（接口、`Params`、`check`、`process`）並使用 `@register`。

## 影片骨架追蹤

影片中各軌跡的關鍵點：偵測模型 → 追蹤器 → 裁切該影格有對應偵測的每條軌跡 → 關鍵點模型。輸出是每個影格一行 JSON，含每條軌跡的 ID、框與關鍵點（原圖像素、逐點信心），所以每個 ID 的關鍵點都能當作時間序列讀取。

```bash
python scripts/make_synthetic_pose.py $CVLIB_HOME/datasets/synthetic_pose     # 評估用影片 + 訓練影格
cvlib train configs/recipes/yolox_tiny_pose_synthetic.yaml --set schedule.epochs=12
cvlib train configs/recipes/resnet18_kpt_synthetic_smoke.yaml \
    --set data.train.ann_file=$CVLIB_HOME/datasets/synthetic_pose/train.json data.val.ann_file=$CVLIB_HOME/datasets/synthetic_pose/val.json
cvlib pipeline template track-keypoints -o poses.yaml --video $CVLIB_HOME/datasets/synthetic_pose/videos/pose-000.mp4 \
    --recipe runs/<det>/recipe.yaml --weights runs/<det>/best.pt \
    --keypoint-recipe runs/<kpt>/recipe.yaml --keypoint-weights runs/<kpt>/best.pt \
    --ground-truth $CVLIB_HOME/datasets/synthetic_pose/videos/pose-000/gt/gt.txt
cvlib pipeline run poses.yaml --out runs/poses
# outputs/：tracked.mp4（帶 Track ID 的骨架）、poses.jsonl、poses.meta.json、mot/pose-000.txt
```

- **介面。** Pipeline →「追蹤影片中的物件及其骨架」→ 上傳影片，選擇兩個模型 → 檢查 → 儲存 → 執行。結果頁以軌跡顏色畫出骨架。點選軌跡可看到它在目前影格的關鍵點，與 `poses.jsonl` 所寫相同。可下載一條軌跡的 CSV，或所有軌跡的 zip。
- **缺少的影格維持缺少。** 遺失的軌跡（沒有對應的偵測）會列出，`keypoints: null`、`skip_reason: no_detection`。不做任何內插。
- **Python：** `cvlib.pipeline.pose.read_pose_series` 回傳 `{sequence: {track_id: series}}`；`series_array` 回傳以 NaN 補齊的 `[T, K, 3]` 陣列。

詳細說明、慣例與 ID 規則：[影片骨架追蹤](features/video-pose-tracking.md)。

## 骨架動作辨識

對骨架追蹤中每條軌跡隨時間的動作分類。只使用關鍵點；每條軌跡單獨判斷。

```bash
python scripts/make_synthetic_action.py $CVLIB_HOME/datasets/synthetic_action     # 合成軌跡，依影片切分
cvlib train configs/recipes/pose_tcn_action_synthetic_smoke.yaml --work-dir runs/action
cvlib eval configs/recipes/pose_tcn_action_synthetic_smoke.yaml --weights runs/action/best.pt
cvlib pipeline template recognize-actions -o actions.yaml --poses runs/poses/outputs/poses.jsonl \
    --action-recipe runs/action/recipe.yaml --action-weights runs/action/best.pt    # 或 --pose-job <id>
cvlib pipeline run actions.yaml --out runs/actions
# outputs/：actions.jsonl（各軌跡的區段與視窗）、actions.csv（每個區段一列）、actions.meta.json
```

- **介面。**
  - 資料與標註 →「新增專案」→「動作辨識」，再從資料集頁開啟已完成骨架工作的影片。
  - 選取軌跡，設定開始與結束影格（兩者都包含）與類別，加入區段。
  - 「拿來訓練」依來源影片切分並排入訓練。實驗頁把每個分錯的視窗連到它的影片、軌跡與影格。
  - 在另一部影片的追蹤頁，「辨識動作」執行訓練好的模型。選取軌跡可看到它在目前影格的動作與時間範圍；可下載 CSV 或 JSON Lines。
- **未知。** 資料太少或分數低於門檻時，會得到附原因的未知區段。
- 重新編碼或剪輯過的**影片副本**，需要在資料集頁填入相同的「組別」文字，才會留在切分的同一邊。
- **相關：** 由像素辨識動作（[影片分類](features/video-classification.md)）、兩人一起的動作（[互動](features/interaction.md)）。不支援在即時畫面上辨識動作。

前處理、規則與檔案格式：[骨架動作辨識](features/action-recognition.md)。

## 其他任務

多標籤分類、影像檢索、異常偵測、深度、光流、影片分類、兩人互動、旋轉框、全景分割、分割加深度、文字辨識、影片物件分割與 3D 姿態，都以相同的指令與頁面訓練、評估與預測：

```bash
cvlib train configs/recipes/midas_small_nyu.yaml --work-dir runs/depth
cvlib eval configs/recipes/midas_small_nyu.yaml --weights runs/depth/best.pt --save runs/depth/eval/result.json
cvlib predict configs/recipes/crnn_english.yaml sign.jpg --weights crnn_english_g2 --output read.jpg
```

各任務的資料格式、權重與指標：[任務套件](features/task-kits.md#任務)。

## 即時串流

介面 →「即時」，或 `cvlib stream 0 configs/recipes/dfine_s_coco.yaml --weights dfine_s`，在攝影機、RTSP／HTTP 串流或播放中的影片上執行模型。詳細說明：[即時串流](features/live-stream.md)。

## cvlib 以外的模型

以 cvlib 的評估為預測檔或 ONNX 檔計分，和你自己的模型比較：

```bash
cvlib external run results.json --task detect --ann val.json --images val/ --name their-model
```

在圖形介面中：「比較」→「評測外部模型」。格式與設定：[外部模型](features/external-models.md)。

## 3D 場景

```bash
cvlib scene practice                                   # 一個小型的虛構場景
cvlib scene import path/to/colmap/output --name yard   # 或 transforms.json
cvlib scene estimate photos/ --name yard --queue       # 用 COLMAP 找出相機
cvlib scene check yard
cvlib scene ls                                         # 所有場景；另有 show / rm <name>
cvlib scene snapshot yard
cvlib modules add examples/scenes/nerf.py              # 練習場景上的自訂模型
cvlib train examples/scenes/nerf.yaml --device cpu
cvlib external run renders/ --task novel_view --scene yard
cvlib external run mesh.ply --task shape --shape reference.ply
```

格式、指標與檢視器：[3D 場景](features/scenes.md)。

## 比較模型

在介面中勾選實驗並按「比較已選」，或在終端介面輸入 `/compare 12 13 yolox_s_coco --export report.md`。報告只在資料相同時為分數排名，並列出其他差異：[比較報告](features/comparison-report.md)。

## ONNX 匯出

```bash
uv pip install -e ".[export]"
cvlib export configs/recipes/rtdetr_r18vd_coco.yaml --weights rtdetr_r18vd -o rtdetr_r18vd.onnx --check
```

除了影片物件分割與自己的實驗，每種任務都能匯出。檔案接收 BGR 圖片（0–255）或該任務需要的輸入（成對圖片、片段、單字、關鍵點），並以中繼資料保存前處理、類別名稱與門檻。`--check` 比對 ONNX Runtime 與 PyTorch；`--dynamic batch` 或 `--dynamic size` 讓維度可變。在介面中，請排入種類為「匯出」的工作，並從它的頁面下載 `model.onnx`。

`cvlib/export/runtime.py` 只用 NumPy、OpenCV 與 ONNX Runtime 執行這種檔案。各任務的輸出與後續處理：[推論、匯出與權重](features/inference-export-weights.md#onnx-匯出)。
