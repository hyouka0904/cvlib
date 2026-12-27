# 影片分類與從像素辨識動作

直接從畫面判斷影片裡發生什麼，或每個被追蹤的人在做什麼。模型是 R(2+1)D-18（Tran et al., *A Closer Look at Spatiotemporal Convolutions for Action Recognition*, CVPR 2018）。這是名為 `video` 的[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/video.py`](../../../cvlib/modules/video.py) | `R2Plus1DStem`, `R2Plus1DStage`, `ClipPool` |
| [`cvlib/kits/video.py`](../../../cvlib/kits/video.py)、[`clips.py`](../../../cvlib/kits/clips.py) | 片段取樣、人物裁切、資料、指標 |
| [`cvlib/pipeline/person_nodes.py`](../../../cvlib/pipeline/person_nodes.py) | `clip_action_model`：每條軌跡的動作 |
| [`r2plus1d_r18_k400.yaml`](../../../configs/recipes/r2plus1d_r18_k400.yaml)、[`r2plus1d_r18_ucf101.yaml`](../../../configs/recipes/r2plus1d_r18_ucf101.yaml) | Kinetics-400；從它的權重出發的 UCF101 split 1 |
| [`r2plus1d_r18_video.yaml`](../../../configs/recipes/r2plus1d_r18_video.yaml) | 整部影片一個類別，給介面的影片專案 |
| [`r2plus1d_r18_action.yaml`](../../../configs/recipes/r2plus1d_r18_action.yaml) | 被追蹤的人的動作，給介面的動作專案 |
| [`r2plus1d_r18_synthetic_smoke.yaml`](../../../configs/recipes/r2plus1d_r18_synthetic_smoke.yaml) | CPU 試跑 |

`r2plus1d_r18_k400` 是 GluonCV 的 Kinetics-400 權重（Apache-2.0）：

```bash
cvlib predict configs/recipes/r2plus1d_r18_k400.yaml clip.mp4 --weights r2plus1d_r18_k400 --output out.mp4 --save out.json
```

輸出的每一格都帶有所屬片段的類別；JSON 檔的 `summary` 是整部影片的平均。

## 片段

recipe 的 `clip`：每個片段的 `frames`、以影片格數計的間隔 `stride`，或用 `fps` 依影片的秒數取樣（不受影格率影響）；評估時每部影片或區段的 `test_clips`；人物周圍的 `margin`（1.25：比框大四分之一）。比片段短的影片會重複最後一格。

## 資料

- `root` 裡每個類別一個資料夾（`train/<class>/*.mp4`）；
- `ann_file` 是路徑清單的文字檔，路徑在 `root` 之下（UCF101 的清單）；類別是影片所在的資料夾；
- **影片分類專案**的快照（[見下方](#你自己的影片)）：整部影片或每個已標註區段一個類別；
- **動作專案**的快照（[動作辨識](action-recognition.md)）：每個已標註區段是一個樣本，裁成一個在整個片段中都包住這個人的正方形。從專案的資料集頁訓練；來源影片必須還在。

`top1` 用來挑檢查點；六個類別以上才有 `top5`；`mean_class` 是各類別準確率的平均。

## 你自己的影片

任務為 `video` 的專案中，每部影片有一個類別，或有各自帶類別的[區段](#長影片的區段)。想辨識畫面中個別的人在做什麼，請用[動作專案](action-recognition.md)。

1. 「資料與標註 → 新增專案 → 影片分類」。如果影片已經依類別放在各自的資料夾，類別可以留空。
2. 「加入圖片或影片」：填資料夾並勾選「子資料夾就是類別」（`run/0001.mp4` 的類別是 `run`）。影片留在原處。相同配置的 ZIP 請用「匯入標註」；其中的影片會複製進來。
3. 在標註工具中，1–9 選類別，A／X 接受或拒絕建議，空白鍵播放，`,` 與 `.` 前後移動一格，Enter 完成這部影片。
4. 「拿來訓練」會凍結已完成且剛好有一個類別的影片，依類別分成訓練與驗證，並以 `r2plus1d_r18_video` 從 Kinetics-400 權重開始訓練。如果左右有差別，請設 `augment.hflip: 0`。
5. 用訓練好的模型「預標」，會為每部沒有類別的影片建議類別，或在長影片中建議區段。

```bash
cvlib annotate new clips --task video --labels run jump
cvlib annotate import 1 clips/ --format folders
cvlib annotate train 1 configs/recipes/r2plus1d_r18_video.yaml
```

### 長影片的區段

檔案保持完整：標出有內容的片段，並各自給一個類別。訓練與評估時每個區段是一個樣本；沒有標出的部分不使用。

- **I** 標記開始，接著往後移動（Shift ← → 移動一秒，或拖動滑桿）再選類別（**1–9**）：區段在目前顯示的那一格結束。**O** 先固定結束。兩端的影格都屬於區段。
- 在時間軸或清單點選區段：拖動兩端或按 I／O 移動它們，1–9 改變類別，Delete 刪除，Esc 取消選取。`[` 與 `]` 在各端點之間跳動。
- 區段不能重疊，有區段的影片也沒有整部的類別；伺服器會拒絕這兩種情況。若要讓模型認得「沒有事情發生」這個類別，也需要為它標出區段。
- 「預標 → 在長影片裡找段落」以指定長度（`stretch`、`--stretch SECONDS`）逐段判斷，並把相鄰同類別的部分接成一個建議區段。分類器一定會給每一段某個類別，所以請提高信心門檻以略過不相干的部分。
- 同一部影片的所有區段會分到同一邊。只有一部影片時沒有東西可以留作驗證：請至少標兩部（要有測試集則三部）。
- 訓練時，只有確認過「跳轉與從頭讀到的畫面相同」的檔案才會直接跳到區段；其他檔案會從頭讀到那裡，在長影片的後段會很慢。

在檔案中，區段是帶有 `"segment": [first frame, last frame]` 的標註，從 0 起算；在標註資料庫中，則是以它為 `geometry` 的標籤：

```python
store.save_annotations(item_id, [
    {"shape_type": "tag", "geometry": [0, 124], "label_id": 1},
    {"shape_type": "tag", "geometry": [300, 420], "label_id": 2},
], status="done")
```

### 同一次錄影與匯出

同一次錄影的片段若同時出現在兩邊，結果會比實際好看。請取相似的名稱（`gym1_01.mp4`、`gym1_02.mp4`）並在「放在同一邊的資料」選擇「名稱只有結尾數字不同的檔案」，或為它們設定分組（[詳細說明](annotation.md#訓練驗證與測試)）。類別匯出成 COCO 風格的檔案（`"task": "video"`，`images` 列出影片）；影片不會打包進壓縮檔。

## 每條軌跡的動作

在骨架追蹤工作上按「辨識動作」時，除了骨架模型也會列出這類模型。這時 pipeline 範本 `recognize-actions` 使用節點 `clip_action_model`：它讀取來源影片，對每條軌跡的重疊片段分類（`stride`：片段間隔秒數，預設為半個片段），再用和骨架模型相同的規則接起來，所以時間軸、下載檔與[基準](action-recognition.md)的用法都一樣。每條軌跡會解碼一次影片，軌跡很多的影片會花較長時間。
