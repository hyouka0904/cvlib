# 標註

標註工具：專案、圖片與影片的資料集、框與多邊形標籤、帶關鍵影格的影片軌跡、匯入與匯出、模型預標註、錯誤分析，以及供訓練使用的快照。

## 用途與範圍

- 不必離開 cvlib 就能標註自己的資料並直接訓練：快照把已完成的項目凍結成 recipe 可用的 COCO 檔。
- 介面（`/api/annotate/...`）與指令（`cvlib annotate`、`cvlib prelabel`）使用同一個儲存層。
- 媒體檔留在原處；資料庫只存路徑。上傳的檔案、縮圖、抽出的影格與快照放在 `$CVLIB_HOME/annotate`；另一個資料庫檔（`--db lab.db`）的則放在它旁邊的 `lab.db.files`，因為兩個資料庫的項目編號會相同。在這條規則之前就使用過的資料庫沿用共用資料夾。
- 專案有任務：`detect`（框與多邊形，預設）或 `classify`（每張圖片一個類別；類別就是專案的圖片標籤）。分類專案說明於[影像分類](classification.md)。第三種任務 `semantic_seg` 為每張圖片保存一個類別編號遮罩（另有模型預測的待確認遮罩），並有自己的遮罩編輯器；見[語意分割](semantic-segmentation.md)。第四種任務 `keypoint` 每個專案有一個骨架，把每個實例存成框與它的點（`shape_type: "keypoints"`，逐點的可見性、審核狀態與信心），在關鍵點編輯器中編輯；見[關鍵點估計](keypoint-estimation.md)。第五種任務 `action` 沒有媒體項目：它保存已完成骨架工作的軌跡的時間區段，在追蹤頁標註；見[骨架動作辨識](action-recognition.md)。
- 另外五種任務屬於[任務套件](task-kits.md)；見[下表](#旋轉框文字異常區段與影片物件)：`rotated`、`ocr`、`anomaly`、`panoptic` 與 `vos`。
- `video` 是針對整部影片的 `classify`：項目是影片，每部有一個類別或標好類別的段落；見[影片分類](video-classification.md#你自己的影片)。
- 尚未實作：資料庫接受的 `polyline` 形狀沒有對應的編輯工具。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/annotate/db.py`](../../../cvlib/annotate/db.py) | 資料表 `ann_projects`、`ann_datasets`、`ann_items`、`ann_annotations`、`ann_snapshots`（與排程器同一個資料庫） |
| [`cvlib/annotate/store.py`](../../../cvlib/annotate/store.py) | `AnnotationStore`：介面與指令共用的每個操作；`LABEL_TASKS`：每種任務的類別 |
| [`cvlib/annotate/formats.py`](../../../cvlib/annotate/formats.py) | `import_annotations`、`export`；COCO、YOLO、VOC、MOT、類別遮罩、DOTA、ICDAR、MVTec AD、DAVIS |
| [`cvlib/annotate/shapes.py`](../../../cvlib/annotate/shapes.py) | 旋轉框的角；把遮罩轉成框、多邊形或旋轉框 |
| [`cvlib/annotate/label_task.py`](../../../cvlib/annotate/label_task.py) | `LabelTask`：一種任務的專案代表什麼；它本身是方框與多邊形的專案，`Rotated` 是旋轉框的專案 |
| [`classes.py`](../../../cvlib/annotate/classes.py)、[`semseg.py`](../../../cvlib/annotate/semseg.py)、[`keypoints.py`](../../../cvlib/annotate/keypoints.py)、[`actions.py`](../../../cvlib/annotate/actions.py)、[`texts.py`](../../../cvlib/annotate/texts.py)、[`anomaly.py`](../../../cvlib/annotate/anomaly.py)、[`panoptic.py`](../../../cvlib/annotate/panoptic.py)、[`videomask.py`](../../../cvlib/annotate/videomask.py) | 其他任務：每個檔案有該任務的類別，包含可用數量、快照、訓練設定與格式；標籤是像素的任務還包含儲存方式 |
| [`cvlib/annotate/queue.py`](../../../cvlib/annotate/queue.py) | `queue_training`、`queue_prelabel`：資料集的工作排入之前的檢查，介面與指令共用 |
| [`cvlib/projects.py`](../../../cvlib/projects.py) | 各任務的格式、適用的模型與第一份 recipe |
| [`cvlib/annotate/prelabel_kits.py`](../../../cvlib/annotate/prelabel_kits.py) | 這些專案的預標註 |
| [`cvlib/annotate/folders.py`](../../../cvlib/annotate/folders.py) | 每個類別一個資料夾，匯入與匯出 |
| [`cvlib/annotate/snapshot.py`](../../../cvlib/annotate/snapshot.py) | `SplitPlan`、`divide`、`write_snapshot`：誰進入訓練、驗證與測試，以及快照的檔案，每種任務共用 |
| [`cvlib/annotate/holdout.py`](../../../cvlib/annotate/holdout.py) | 用快照的測試部分為已完成的訓練評分 |
| [`cvlib/annotate/people.py`](../../../cvlib/annotate/people.py)、[`agreement.py`](../../../cvlib/annotate/agreement.py) | 誰標什麼、第二份意見，以及兩個人的一致程度 |
| [`cvlib/annotate/settle.py`](../../../cvlib/annotate/settle.py)、[`versions.py`](../../../cvlib/annotate/versions.py) | 把兩個人的標註合併成一份；存檔時標註已被別人改過的情況 |
| [`cvlib/annotate/prelabel.py`](../../../cvlib/annotate/prelabel.py) | `prelabel`（模式 `unlabeled`、`all`、`analyze`）、`class_mapping`、`match` |
| [`cvlib/annotate/rounds.py`](../../../cvlib/annotate/rounds.py) | `Round`：讓模型走過整個資料集，不動人在期間改過的內容 |
| [`cvlib/annotate/video.py`](../../../cvlib/annotate/video.py) | 關鍵影格軌跡模型、`FrameReader`、`link_tracks` |
| [`cvlib/server/annotate_api.py`](../../../cvlib/server/annotate_api.py) | REST 路由 |
| [`web/src/pages/Annotate.tsx`](../../../web/src/pages/Annotate.tsx)、[`web/src/lib/video.ts`](../../../web/src/lib/video.ts)、[`web/src/lib/annotate.ts`](../../../web/src/lib/annotate.ts) | 編輯器與軌跡操作 |
| [`web/src/components/MaskStage.tsx`](../../../web/src/components/MaskStage.tsx)、[`MaskAnnotate.tsx`](../../../web/src/pages/MaskAnnotate.tsx)、[`VideoMaskAnnotate.tsx`](../../../web/src/pages/VideoMaskAnnotate.tsx) | 像素編輯器共用的範圍選取；圖片的類別與區段；影片的物件 |

## 資料模型

```mermaid
erDiagram
  PROJECT ||--o{ DATASET : "包含"
  PROJECT ||--o{ LABEL : "標籤（JSON）"
  DATASET ||--o{ ITEM : "包含"
  DATASET ||--o{ SNAPSHOT : "凍結"
  ITEM ||--o{ ANNOTATION : "包含"
```

- 項目狀態：`unlabeled` → `in_progress` → `done` → `reviewed`。`done` 且沒有形狀的是負樣本。預設只匯出與凍結 `done` 與 `reviewed` 的項目。
- 標註狀態：`pending`（等待審核的模型預測）或 `accepted`。只有已接受的標註才算標籤。來源：`manual`、`model`、`sam`、`interpolated` 或 `import`。
- 超過 300 個形狀的圖片只顯示有空間的形狀（在螢幕上 24 px）與所選形狀的名稱；放大即可看到其他的（[D54](../design/decisions.md#d54-標註畫布維持以-react-繪製的-svg)）。

## 智慧工具

框編輯器中的 `S`（有框、旋轉框、文字與異常的專案），可用於圖片與影格。點選物件或在它周圍拖出框，會詢問 Segment Anything 並產生一般的可編輯形狀，來源為 `sam`：依專案而定，是框、多邊形或旋轉框。Shift+點選加入部分，右鍵或 Alt+點選排除部分；兩者都取代同一個形狀的輪廓，各為一個復原步驟。權重（ViT-B，375 MB）在第一次點選時取得，或以 `cvlib serve --sam-weights` 指定。像素編輯器以[選取方式](semantic-segmentation.md)使用同一個模型。

## 旋轉框、文字、異常、區段與影片物件

| 任務 | 標註什麼 | 工具 | 快照包含 | 格式 |
|---|---|---|---|---|
| `rotated` | 框 `[cx, cy, w, h, 順時針角度]` | 旋轉框、智慧工具 | 帶 `obb` 的 COCO 檔 | COCO、DOTA、YOLO-OBB |
| `ocr` | 圍住一行或一個字的框或四點多邊形，以及它的 `text` | 旋轉框、多邊形、框、智慧工具 | 裁下的文字與 `train.txt`、`val.txt` | ICDAR、COCO |
| `anomaly` | 正常，或有瑕疵（可畫出或不畫範圍） | 正常 (`N`)、多邊形、框、智慧工具 | MVTec AD 的資料夾 | MVTec AD、COCO |
| `panoptic` | 每個物件（thing）與每個區域類別（stuff）一個區段 | 多邊形、筆刷、智慧選取 | COCO panoptic 檔 | COCO panoptic |
| `vos` | 影片影格上編號的物件 | 多邊形、筆刷、智慧選取、傳播 | DAVIS 的資料夾 | DAVIS |

- **旋轉框**：先拖出直立的框，再以圓形控制點旋轉（Shift：每次 15 度），或用 `[` `]`（1 度）與 `{` `}`（15 度）。拖曳一邊或一角時，對面保持不動。
- **文字**：畫好後焦點會在文字欄；Enter 移到下一個還沒有文字的框。框的粗邊是文字的上方。沒有文字的框不進入快照。模型會讀取沒有文字的框；拒絕它的文字會保留框。
- **異常**：專案的標籤是瑕疵的種類。「正常」與瑕疵互斥：標記一個會移除另一個。快照需要兩張正常與一張有瑕疵的圖片。沒有畫範圍的瑕疵只計入圖片分數。
- **全景**：每個像素保存一個區段的編號（每張圖片最多 254 個）。使用 thing 類別時，每個多邊形或智慧選取都是新物件；筆刷會繼續畫同一個，直到按 `N`。要加到某個物件，請在清單中選它或在它上面按右鍵。stuff 類別每張圖片只有一個區段。
- **影片物件**：在影格上畫的就是*已確認*。「傳播」以工作把已確認影格的遮罩往後、往前或雙向延伸，使用公開的 STCN 權重或在這裡訓練的模型。這些影格為*模型傳播*，直到逐格確認（Enter 移到下一格）、一次全部確認或捨棄。修正之後，請從該影格再次傳播：傳播的影格會重做，已確認的絕不覆寫。只有已確認的影格會匯出與用於訓練；一部影片至少需要三格。

資料集頁會計算快照將使用的數量，並列出被排除的項目與原因（`stats()["readiness"]`）。

## 影片軌跡

影片只保存關鍵影格：帶有 `track_id` 與所在 `frame` 的標註。

- 兩個關鍵影格之間，框線性移動；最後一個關鍵影格之後維持到結尾。
- `attributes["_outside"] = true` 的關鍵影格在該影格結束軌跡；之後的關鍵影格會讓它再出現。
- 沒有 `track_id` 的標註只存在於自己的影格。
- 相同的規則在 Python（`video.py`：`tracks`、`shapes_at`、`annotated_frames`）與 TypeScript（`web/src/lib/video.ts`）中各實作一次；後者另有編輯操作：切開、合併、交換、更改類別、刪除範圍、審核待確認的軌跡。

## 匯入與匯出

| 格式 | 匯入 | 匯出 |
|---|---|---|
| COCO JSON | 框；加上 `--polygons`（介面中預設開啟）時也匯入多邊形輪廓，由多個部分組成的物件合成一個多邊形 | 一個 JSON（有影片時為含影格的 zip） |
| YOLO txt | 類別名稱取自 `classes.txt` 或 `data.yaml`；框；分割的行（`class x1 y1 x2 y2 ...`）成為多邊形 | 框 |
| Pascal VOC XML | 可以 | 可以 |
| MOTChallenge | 成為影片軌跡（API 與介面；指令可匯入 COCO / YOLO / VOC / masks） | `mot.zip`：每部影片有 `<video>/gt/gt.txt` 與 `seqinfo.ini` |

分類專案以每個類別一個資料夾（`folders`）或 COCO 式的分類檔交換（見[影像分類](classification.md)）；影片分類專案也是，但只能匯出檔案。語意分割專案使用 `masks` 格式（`classes.json` + 原圖大小的 `masks/<image name>.png`），並可匯入 COCO 檔的輪廓（見[語意分割](semantic-segmentation.md)）。關鍵點專案只使用 COCO keypoints，並與專案的骨架核對（見[關鍵點估計](keypoint-estimation.md)）。任務套件專案的格式在[它們的表格](#旋轉框文字異常區段與影片物件)。匯入依檔名把檔案對到既有項目（上傳的圖片保留檔名；只有第二張同名的才加前綴）；`mode` 決定取代或附加。格式錯誤的檔案產生 `ValueError`（HTTP 422）。

壓縮檔可以連圖片一起包含，如資料集網站的下載檔（Roboflow、MVTec AD）：資料集沒有的圖片會複製進來並計為 `added`。這適用於靜態圖片專案除 `masks` 與 MOT 以外的每種格式；含有影片的資料集不會加入圖片。MVTec AD 的圖片依內容比對，因為每個資料夾都從 `000.png` 開始；其他依檔名比對。

## 預標註與錯誤分析

`prelabel(store, dataset_id, recipe, weights, conf=0.3, mode="unlabeled", iou_thr=0.5, video_step=5, stretch=0)`：

- `unlabeled`／`all`：對未完成項目的預測成為待確認標註。實例分割模型在圖片上給出多邊形；影片一律得到框，每 `video_step` 格取樣一次，再以 `link_tracks` 連成待確認的軌跡，它使用 [ByteTrack](tracking.md)：分數達到 `conf` 的框開始一條軌跡，較弱的（0.1 以上）延續它，物件消失一秒以內仍是同一條軌跡，只在一次取樣出現的框會捨棄。較大的 `video_step` 較快，但會漏掉只短暫出現的物件（[D45](../design/decisions.md)）。
- `analyze`：對已完成的項目執行，標出誤報（標為 `fp` 的待確認框）與漏掉的物件（標為 `fn` 的已接受框）；影片則在取樣影格與每個關鍵影格上比較。
- 在介面中，這個資料集還沒有訓練過模型時會預選公開模型，其官方權重隨所選 recipe 填入，與「拿來訓練」相同。對沒有權重的偵測模型，`POST …/prelabel` 會拒絕；沒有任何張量符合模型的權重也會拒絕；先前的預測維持不變。
- 完成仍有待確認預測的圖片時（「完成，下一張」、Enter），會詢問要接受還是移除它們：快照不含待確認的預測，所以該圖片會教模型那裡什麼都沒有。`GET …/datasets/{id}` 的 `pending_done` 計算處於這種狀態的已完成項目（不含分析產生的 `fp` 框），「拿來訓練」會提醒你。
- 只有自己訓練的模型才認得類別時，介面預設選擇自己訓練的模型：影像與影片分類、語意分割、旋轉框、全景分割與異常。
- 模型類別依名稱對應到專案標籤；數量相同時也可依位置對應。
- 分類專案（`prelabel_classify`）：每張圖片一個附信心的待確認類別；已有接受類別的圖片保持不變；拒絕 `analyze`。類別先依編號與名稱，再依名稱對應。影片分類專案的影片也相同，使用訓練好的影片分類器；加上 `stretch` 秒數時，它逐段判斷影片並建議[段落](video-classification.md#長影片的區段)。
- 語意分割專案（`prelabel_segment`）：原圖大小的待確認遮罩，只寫在未標註的像素；低於 `conf` 的像素維持未標註，已確認的像素絕不改變；拒絕 `analyze`。
- 關鍵點專案（`prelabel_keypoints`）：在已畫好的實例框中寫入待確認的點；只寫空的或仍待確認的點，所以已確認、修正與拒絕的點在重新執行後仍在；拒絕 `analyze`。
- 旋轉框、文字、異常、全景與影片物件專案（`prelabel_kit`）需要該任務的模型；拒絕 `analyze`。已接受的標籤、已確認的影格與人輸入的文字絕不改變。`vos` 可用 `item`、`frame` 與 `direction` 從一個影格開始；否則從每部影片已確認的影格延伸遮罩。
- 模型執行期間有人編輯或完成的項目會保持原狀，並計為 `changed`。
- 從介面執行時，它是[排程器](scheduler.md)中的 `prelabel` 工作；工作可以使用已完成訓練工作的 `best.pt`。

## 接下來標什麼

預標註之後，資料集頁的「最沒把握」把模型最懷疑的待確認預測所在的項目排在最前面，標註頁也依相同順序前進（`GET …/datasets/{id}/items` 與 `GET …/items/{id}` 的 `order=unsure`）。修正這些項目，對下次訓練的幫助大於確認模型已經會的。項目的 `doubt`（0 到 1）是其待確認預測的 `1 - confidence` 平均；有競爭對手的類別則為 `1 - (第一名 - 第二名)`；語意分割則對沒有人標註的像素取平均。它只知道模型說了什麼：完全沒看到的物件不會引起懷疑，沒有任何預測的圖片也不在清單中（「未標註」會顯示它們）。在影片中延伸的遮罩沒有信心值。

資料集頁的「探索資料」會找出重複、異常的圖片，以及對已有標註的資料幫助最大的未標註圖片；不會更動任何東西（[資料探索](data-exploration.md)）。

## 多人標註

人員是**名字，不是帳號**：在資料集頁的「人員」輸入，保存在瀏覽器，並隨每次存檔送出（`X-Annotator`，百分號編碼的 UTF-8）。擁有伺服器金鑰的人可以用任何名字開啟一切；沒有角色之分。

兩個人同時開啟同一個項目時，後存的不會寫入：頁面會說明誰改了標註，並詢問要載入對方的還是保留你的；在對方的內容顯示出來之前，編輯器不接受輸入。項目帶有 `version`，存檔時以 `X-Base` 送回，`409`（`X-Changed-By`）表示標註已經不同。逐格存檔的影片，每個影格各有版本。沒有 `X-Base` 的存檔不檢查。

- 項目有 `labeled_by`（完成之前最後存檔的人）、`reviewed_by`（把它設為*已審*的人）與 `assignee`。修正已完成的項目不會改變 `labeled_by`；設回*未標註*的項目會清除兩者。匯入、預標註與對整個資料集「全部接受」都不署名。
- **「分配工作…」**把項目分給人員；多個名字會得到數量相同、檔案相鄰的區段。圖片上方的清單隨後可只顯示一個人的項目，標註頁也只在其中移動（`who=NAME`；`-` = 沒有分配給任何人）。
- **「一致性…」**在同一個專案中建立第二個資料集，隨機取一部分檔案且**不附標註**，給另一個人標。第一個資料集的快照不會改變。之後比較兩邊都完成的檔案：

| 標籤 | 測量 |
|---|---|
| 類別（圖片、整部影片、異常狀態） | 相同的答案、Cohen's kappa |
| 形狀（框、多邊形、旋轉框、文字、關鍵點實例、影片段落與物件） | 以 IoU 0.5 以上一對一配對：同類別配對的 F1、平均 IoU；另有相同的文字，以及距離在物件大小十分之一以內的關鍵點 |
| 像素（語意、全景） | 兩邊都標註的像素中：相同類別、kappa、mIoU；不比較實例 |

軌跡在關鍵影格與每十格比較一次；影片中的關鍵點與物件只比較兩邊都標註的影格。報告列出混淆了什麼與差異最大的檔案，並附上兩個版本的連結。兩者都不被當作標準答案。

報告中的「決定以誰的標註為準」把每個有差異的檔案的兩個版本並排顯示。同類別但重疊小於 0.7 的兩個形狀也需要決定，雖然它們算同一個物件。只要一邊塗得比較多，遮罩就算不同。圖片的形狀與影片的段落逐一決定（`1`、`2`，`0` 表示都不要，`Enter` 儲存）；類別、遮罩、瑕疵，以及帶軌跡或物件遮罩的影片整份取自一邊（滑桿可走過影片中有標註的影格），都不合適的由人修正。決定會寫入**第一個**資料集，項目成為*已審*。原標註者的答案會保留：一致性維持測得的結果，「取消決定」會恢復它。

**動作專案**的單位是骨架追蹤工作的一部影片。「新增」可以在標註之前先加入影片以便分配，「完成」表示該影片沒有遺漏；只有兩邊都完成的影片會逐軌跡比較。骨架工作在兩者之間重新執行過的影片不列入。快照也使用未完成影片的區段。

```bash
cvlib annotate assign 1 Ann Bo --free          # 分配沒有人負責的項目；不給名字時顯示誰有什麼
cvlib annotate second 1 --share 0.1 --to Bo    # 取十分之一的檔案，不附標註，成為新資料集
cvlib annotate agree 1 2                       # --iou 0.7, --json
cvlib annotate settle 1 2                      # 有差異且尚未決定的檔案
cvlib annotate settle 1 2 --take second --name cam3 --by Cy   # 這些檔案以對方的標註為準
```

| 呼叫 | |
|---|---|
| `GET /api/annotate/datasets/{id}/jobs?limit=6` | 為此資料集預標註，或在它的快照上訓練的最新工作 |
| `GET /api/annotate/datasets/{id}/people` | 每個名字的 `assigned`、`finished`、`labeled`、`reviewed`；名字 `""` 計算未分配的項目 |
| `POST /api/annotate/datasets/{id}/assign` | `names`，以及 `q`、`status`、`ids`、`only_free`；`[""]` 收回項目 |
| `POST /api/annotate/datasets/{id}/second` | `share`、`assignee`、`name`、`status`、`seed`；回傳新資料集 |
| `GET /api/annotate/datasets/{id}/agreement?other=2&iou=0.5` | `classes`、`shapes`、`pixels`（不適用時為 null）、`pairs`、`files`、`waiting` |
| `GET /api/annotate/items/{id}/differences?other=ITEM` | 兩份答案與 `rows`：哪些形狀是同一個物件，以及是否不同 |
| `POST`, `DELETE /api/annotate/items/{id}/settle` | `other` 與 `take`：`"first"`、`"second"` 或 `{"first": [ids], "second": [ids]}`；收回決定 |
| `/api/annotate/actions/sources/{id}/` 下的相同路由 | 動作專案的影片 |

## 訓練、驗證與測試

驗證用來選出 `best.pt`，所以它的分數會偏高一點。快照可以保留沒有任何訓練會讀取的第三部分（`test_fraction`，滑桿「保留作測試」）；它寫入 `test.json`。訓練完成後，頁面上的「用測試集評分」會排入評估。每個項目歸到哪裡，依下列順序決定（`divide`）：

1. **固定的部分。** 資料集頁的「資料切分 → 設定…」把名稱包含某段文字的每個項目固定在訓練、驗證或測試。已經分好的資料夾或壓縮檔（`train/`、`val/`、`test/`，也包括 `images/train2017`）在有訓練部分與另一部分時會沿用。沒有驗證部分時只固定測試，驗證由訓練圖片中取出。
2. **比例、種子與分組相同的上一個快照。** 它的項目留在原處，新項目補足缺少的部分。因此加入新資料前後訓練的模型，是在只會增加的集合上測量的。比例不同時會重新切分。
3. **隨機**，依 `seed`。分類專案中各類別各取相同比例。

屬於同一**組**的絕不切開：同一部影片的影格、手動給了相同組名的項目，以及使用 `group_by` 時同一資料夾的檔案（`folder`），或名稱只有結尾數字不同的檔案（`name`：`cam1_001.jpg`、`cam1_002.jpg`）。為一個成員固定的部分適用於整組，除非另一個成員固定在別處。大小不等的組只能大致符合比例；實際數量在 `counts`。

有兩種任務不同。異常專案沒有第三部分：它的驗證部分就是測試，包含所有有瑕疵的圖片。動作專案依[錄影](action-recognition.md#快照與切分)切分；它們支援測試比例，但不支援固定部分與第 2 步。

```bash
cvlib annotate split 1 test --name cam3        # 名稱含 cam3 的項目用於測試；"auto" 解除固定
cvlib annotate split 1 --group-by name         # 顯示固定了什麼，以及這樣會產生的組
cvlib annotate train 1 yolox_s_voc --val 0.2 --test 0.1 --group-by name
cvlib annotate test 12                         # 用測試部分為工作 12 評分
```

| 呼叫 | |
|---|---|
| `GET /api/annotate/datasets/{id}/split?group_by=name` | `train`、`val`、`test`、`auto`（項目數）、`groups`、`largest` |
| `POST /api/annotate/datasets/{id}/split` | 為 `q`、`status` 或 `ids` 的項目設定 `split` 與／或 `group` |
| `POST /api/jobs/{id}/test` | 評估工作；沒有測試部分或完成的模型時為 422 |

## 快照與訓練

`AnnotationStore.snapshot(dataset_id, val_fraction=0.2, seed=0, frame_step=5, test_fraction=0.0, group_by="", also=())` 以絕對圖片路徑寫出 `train.json` 與 `val.json`。同一部影片的影格留在同一邊，訓練至少會有一張圖片。只有一個已完成的檔案（一部影片）時無法保留任何東西：`val.json` 重複訓練資料，訓練視窗與 `cvlib annotate train` 會說明。快照絕不寫入先前快照的資料夾。分類快照取剛好有一個已接受類別的已完成靜態圖片，依類別切分，並記錄排除了什麼。語意分割快照為每張圖片寫一個遮罩，取有標籤像素的已完成圖片（使用 `include_partial` 時也取未完成的，只以其已標註的像素訓練）。關鍵點快照寫出帶骨架類別的 COCO keypoints，取已完成圖片中有框且有確認點的實例。動作快照複製有標籤的軌跡，並依來源影片切分（[詳細說明](action-recognition.md#快照與切分)）。`snapshot_overrides` 給出讓 recipe 指向快照的 `--set` 項目。同一專案的**多個資料集**可用 `also=[ids]` 合成一個快照（`--also 2 3`、訓練視窗中的清單、API 的 `also`；`counts.datasets` 列出它們）。其中幾個都有的檔案只用一次：取依給定順序第一個已完成它的資料集。其中一個在上一個相同設定的快照中保留的部分會繼續保留。快照屬於被要求建立它的資料集；`POST /api/annotate/snapshots/{id}/train` 排入該訓練工作。`cvlib annotate train` 印出起始權重，並在批次大於訓練圖片數時警告；介面的視窗還會設定批次大小。

## 使用方式

已用[訓練](data-and-training.md#範例)的合成資料集驗證：

```bash
cvlib annotate practice                 # 一個標註好的小型資料集，用來試用
cvlib annotate train 1 yolox_synthetic_smoke   # 資料集 1 的快照與在上面的訓練
cvlib annotate new demo --labels square circle triangle
cvlib annotate add-images 1 path/to/images
cvlib annotate import 1 path/to/val.json --format coco
cvlib annotate snapshot 1 --val 0.25        # 印出給 cvlib train 的 --set 覆寫
cvlib prelabel configs/recipes/yolox_s_coco.yaml --dataset 1 --weights yolox_s --mode unlabeled
cvlib annotate new parts --task anomaly --labels scratch dent
cvlib annotate new street --task panoptic --labels car person --stuff sky road
cvlib prelabel configs/recipes/stcn_davis.yaml --dataset 4 --weights stcn --item 12 --frame 0 --direction forward
```

## 測試

[`tests/test_annotate.py`](../../../tests/test_annotate.py)、[`tests/test_annotate_api.py`](../../../tests/test_annotate_api.py)、[`tests/test_annotate_polygon.py`](../../../tests/test_annotate_polygon.py)、[`tests/test_annotate_video.py`](../../../tests/test_annotate_video.py)、[`tests/test_tracking_annotation.py`](../../../tests/test_tracking_annotation.py)、[`tests/test_annotate_kits.py`](../../../tests/test_annotate_kits.py) 與 [`tests/test_annotate_kits_api.py`](../../../tests/test_annotate_kits_api.py)（每種任務套件專案，從檔案到修正後的預測）、[`tests/test_annotate_split.py`](../../../tests/test_annotate_split.py)、[`tests/test_annotate_segments.py`](../../../tests/test_annotate_segments.py)、[`tests/test_annotate_people.py`](../../../tests/test_annotate_people.py)、[`tests/test_annotate_settle.py`](../../../tests/test_annotate_settle.py)、[`tests/test_annotate_versions.py`](../../../tests/test_annotate_versions.py)、[`tests/test_annotate_across.py`](../../../tests/test_annotate_across.py)；網頁：`web/e2e/labels.spec.ts`（在瀏覽器中操作每個編輯器）、`web/e2e/together.spec.ts`（多人、切分）、`web/src/components/Shapes.test.tsx`（哪些會重新繪製）、`web/src/lib/shapes.test.ts`、`video.test.ts`、`videoTracks.test.ts`、`videoTracks.property.test.ts`。

## 擴充

- 新格式：加入 `FORMATS`。方框與多邊形的格式：在 `formats.py` 的 `READERS` 加上讀取函式，在 `export_shapes` 加上分支。只屬於一種任務的格式：寫在該任務類別的 `export` 與 `reader`。並加上往返測試。
- 新的形狀工具：在可使用它的任務的 `shapes` 中列入；在 `Annotate.tsx` 加上繪製、在 `AnnotationStore.coco` 加上轉換，並支援匯出。
- 新的任務：從 `LabelTask` 衍生一個類別，只覆寫與方框不同的部分，並在 `LABEL_TASKS` 與 [`cvlib/projects.py`](../../../cvlib/projects.py) 各加一筆（[D63](../design/decisions.md#d63-一個類別說明一種標註任務)）。

## 相關文件

[訓練](data-and-training.md) · [追蹤](tracking.md)（由結果得到軌跡） · [伺服器與介面](server-and-gui.md) · [PLAN.md](../PLAN.md)
