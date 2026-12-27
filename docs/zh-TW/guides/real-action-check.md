# 在真實影片上檢查動作辨識

如何在真人影片上重做骨架式動作辨識的檢查：公開影片 → 偵測人 → 追蹤 → 人體關鍵點 → 標註區段 → 訓練 → 在另一次拍攝的影片上辨識 → 計分並查看頁面。結果在 [`benchmarks/real_action/RESULTS.md`](../../../benchmarks/real_action/RESULTS.md)；各部分的原理在 [action-recognition.md](../features/action-recognition.md) 與 [keypoint-estimation.md](../features/keypoint-estimation.md#使用官方權重的人體關鍵點)。

| 檔案 | 內容 |
|---|---|
| [`benchmarks/real_action/videos.yaml`](../../../benchmarks/real_action/videos.yaml) | 每部影片的網址、SHA-256、授權、切分、分組、取格間隔 |
| [`benchmarks/real_action/dev_labels.json`](../../../benchmarks/real_action/dev_labels.json) | 每條軌跡的訓練與驗證區段，以及排除的片段與理由 |
| [`benchmarks/real_action/test_truth.json`](../../../benchmarks/real_action/test_truth.json) | 測試影片中的人：關鍵影格的框與各自的區段 |
| [`scripts/real_action.py`](../../../scripts/real_action.py) | `fetch`, `track`, `score` |

## 影片與切分

| 分組 | 影片 | 切分 | 來源與授權 |
|---|---|---|---|
| `intel-office` | `face-demographics-walking`, `face-demographics-walking-and-pause`, `people-detection`, `one-by-one-person-detection` | 訓練／驗證 | [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos)，CC BY 4.0 |
| `intel-store` | `store-aisle-detection` | 訓練／驗證 | 同上 |
| `intel-warehouse` | `worker-zone-detection` | 訓練／驗證 | 同上 |
| `meva-2018-03-11` | `meva-gym-G330`, `meva-gym-G299` | 只用於測試 | [MEVA](https://mevadata.org)（Kitware／IARPA），CC BY 4.0 |

影片只下載，絕不提交進專案。沒有人公布 Intel 影片裡是誰，所以分組依據的是看得出來的部分：

- 四部辦公室影片是同一個地點與同一群人（同樣的臉與衣服出現在好幾部裡），所以算同一組；
- 商店與倉庫是其他地點，從衣服、體型與臉來看也是其他人。無法證明他們確實是不同的人；
- 兩部測試影片是同一座體育館同一分鐘的兩個鏡位，所以算同一組。MEVA 由另一個組織在不同地點與年份、用自己的演員拍攝。這兩部都沒有用於訓練、挑選模型或決定門檻。

## 標註規則

兩個類別。不符合任何一類的片段**附上理由**排除。這和模型的「未知」不同：排除的片段從不計分，已標註區段裡的「未知」答案則會計分。

| 標籤 | 規則 |
|---|---|
| `walking` | 有位移的步伐；腿至少到膝蓋都在畫面裡 |
| `standing` | 整個區段雙腳都不移動；手可以動，上半身可以傾斜。每個區段最多取前 15 秒 |
| 排除：`transition` | 起步、停步、原地轉身、挪步 |
| 排除：`cut_off` | 腿在畫面外，沒有人能從看得到的身體判斷 |
| 排除：`occluded` | 身體或腿大部分被別人或物體擋住 |
| 排除：`other_movement` | 彎腰、蹲下、跪下、搬東西 |

測試的標準答案只看影片製作，而且是在辨識執行之前完成。它涵蓋高度至少約 110 像素、看得到腳踝的人；重疊嚴重的一群人和背景中坐著的人沒有標註。框標在關鍵影格上，中間以線性內插。標準答案標的是人而不是軌跡編號，所以偵測不到的人仍然計入。

## 步驟

需要先建置一次介面（[設定](setup.md)）。不需要 GPU；在 4 核心 CPU 上，追蹤占了大部分時間。

```bash
python scripts/real_action.py fetch ~/real-videos
```

```bash
cvlib serve --port 8000 --max-cpu-jobs 2
```

```bash
python scripts/real_action.py track ~/real-videos --server http://127.0.0.1:8000 -o jobs.json
```

`track` 為每部影片排入一個 `track-keypoints` 工作：YOLOX-S（只偵測人）、ByteTrack、`simplepose_r18_coco`，每秒約十格。權重在第一次使用時下載。同時跑多個 CPU 工作時，請在啟動伺服器前把 `OMP_NUM_THREADS` 設成核心數除以工作數，否則工作會互相拖慢。

接著在介面中：

1. **資料與標註 → 新增專案**：選「動作辨識」，類別填 `walking, standing`。
2. 從資料集頁開啟每部訓練影片，輸入 `dev_labels.json` 的區段（軌跡、第一格、最後一格、類別）。有 `excluded` 的項目不要輸入。軌跡編號只適用於 `track` 的設定；儲存前請先看影片，換過模型後更要看。
3. 在資料集頁依 `videos.yaml` 為每部影片填上「群組」。
4. **拿來訓練**：recipe `pose_tcn_action`，驗證比例 0.35。同一組會整組分到同一邊。
5. 訓練完成後，開啟測試影片的工作，按「辨識動作」，選擇剛才的訓練並排入。
6. 選一條軌跡，把區段和影片對照，並下載 CSV 與 JSON Lines 檔。

為測試影片計分（`--poses` 與 `--actions` 的順序要相同）：

```bash
python scripts/real_action.py score --truth benchmarks/real_action/test_truth.json \
    --poses RUN_G330/outputs/poses.jsonl RUN_G299/outputs/poses.jsonl \
    --actions ACT_G330/outputs/actions.jsonl ACT_G299/outputs/actions.jsonl -o report.json
```

## 如何看分數

計分單位是一個有標註的人，在已標註區段中的一個已處理影格。每一格依框的重疊程度（IoU ≥ 0.3）把人和軌跡一對一配對。每個單位有一種結果：

| 結果 | 意義 |
|---|---|
| `correct`, `wrong` | 這個人的軌跡有動作，和答案相同或不同 |
| `unknown` | 有軌跡，但辨識沒有給出動作（`low_score`, `not_enough_data`, `no_data`, `too_short`） |
| `no_track` | 這個人身上沒有軌跡：沒偵測到、跟丟，或框被分給別人 |

| 數字 | 分母 |
|---|---|
| 準確率 | 所有已標註的人格，包含 `unknown` 與 `no_track` |
| 有答案時的準確率 | 有答案的人格 |
| 有答案的比例 | 所有已標註的人格 |
| 某類別的召回率 | 該類別所有已標註的人格，包含 `unknown` 與 `no_track` |
| 某類別的精確率 | 答案為該類別的已標註人格 |
| macro F1 | 由上兩列算出的各類別 F1 的平均 |
| 區段結果 | 所有已標註區段；區段取其影格中最常見的結果，平手時取較差的 |

不報告 IDF1 與 PCK：這些影片沒有完整的身分與關鍵點標準答案。
