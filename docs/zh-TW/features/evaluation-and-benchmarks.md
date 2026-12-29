# 評估與基準

COCO 評估、偵測錯誤分解、模型大小與速度的測量、來源紀錄與基準表。追蹤指標寫在[追蹤](tracking.md)。

## 用途與範圍

- 準確率使用 pycocotools（COCO 官方評估的同一套程式），計算框的分數；實例分割另算遮罩的分數。
- 每個結果都能追溯：紀錄帶有 git commit、recipe 雜湊、硬體與函式庫版本。
- 速度依裝置與精度分別報告，絕不混用不同硬體。基準規則在 [`benchmarks/README.md`](../../../benchmarks/README.md) 與 [PLAN.md](../PLAN.md)。
- 狀態：所有附帶的 COCO recipe 都量過模型大小；**COCO 準確率與 GPU 速度還在等** GPU 機器；清單在 [GPU 驗證](../guides/gpu-verification.md)。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/evaluation.py`](../../../cvlib/evaluation.py) | `evaluate(Options) -> Evaluated`：任一任務的分數、報告與紀錄，不印出任何內容；`EvaluationError` 說明為何無法評估 |
| [`cvlib/engine/evaluator.py`](../../../cvlib/engine/evaluator.py) | `COCOEvaluator`（`predict`、`score`、`evaluate`、`errors`）、`stat_names`、`merge_ranks` |
| [`cvlib/engine/errors.py`](../../../cvlib/engine/errors.py) | `analyze`、`format_table`：AP50 損失在哪裡（TIDE 風格） |
| [`cvlib/engine/bench.py`](../../../cvlib/engine/bench.py) | `count_params`, `count_flops`, `measure_speed` |
| [`cvlib/engine/provenance.py`](../../../cvlib/engine/provenance.py) | `provenance`, `recipe_hash`, `git_info`, `gpu_info`, `environment_info` |
| [`cvlib/engine/report.py`](../../../cvlib/engine/report.py) | `save_record`, `load_records`, `build_tables` |
| [`benchmarks/`](../../../benchmarks/) | `results/`（紀錄）、`TABLE.md`（自動產生）、`paper.yaml`（要復現的公布數字） |

## 評估

- `COCOEvaluator(ann_file, cat_ids, iou_types=("bbox",))`：`predict(detector, loader, device)` 執行模型，把偵測對回原圖像素並轉成 COCO 結果；`score(results)` 執行 pycocotools；`evaluate(...)` 兩者都做；`errors(results)` 給出下面的分解。指標名稱是 COCO 的統計值（`AP`、`AP50`、`AP75`、`APs`、`APm`、`APl`、`AR1`……）；遮罩指標使用相同名稱並加上 `mask_` 前綴，所以偵測執行的名稱不變。
- 評估遮罩時，只標了框的實例會成為忽略（crowd）區域（`segm_ground_truth`）。
- 使用 DDP 時，每個 rank 預測自己的部分；`merge_ranks` 會移除 `DistributedSampler` 重複的圖片。

## 錯誤分解

`analyze(gt, results)` 把 AP50 的損失分成 `cls`、`loc`、`both`、`dupe`、`bkg` 與 `miss`，每一項是「只修正這種錯誤能增加多少 AP」（依 TIDE, Bolya et al. 2020 的精神）。訓練器在最後一次評估後把它寫成 `errors.json`，`cvlib eval --errors` 會印出它，實驗頁會顯示它。

## 大小與速度

- `count_params` 與 `count_flops`（一次乘加算 2 FLOPs，batch 1，這是論文的慣例；MMDetection 報告的是 MACs，所以它的數字是一半）。
- `measure_speed` 在暖身之後，以 batch 1 測量正規化 + 網路 + 後處理（包含 NMS）的時間；`--half` 在 CUDA 上使用 FP16。

## 紀錄與表格

```mermaid
flowchart LR
  E["cvlib eval --save"] --> R[(benchmarks/results/*.json)]
  B["cvlib bench --save"] --> R
  R -->|cvlib report| T[benchmarks/TABLE.md]
  R --> L["介面的跑分表<br/>GET /api/leaderboard"]
  P[benchmarks/paper.yaml] --> L
```

紀錄包含 `kind`（`eval`／`bench`）、`name`、各項指標與 `provenance` 區塊。`build_tables` 把它們整理成準確率、大小與各裝置速度的表格。`eval` 紀錄另有 `images`，即評估的圖片（或樣本）數；表格會顯示它。帶有 `external` 的紀錄屬於 cvlib 以外的模型（[外部模型](external-models.md)）：表格會標示它，跑分表則忽略它。

## 跑分表

[`benchmarks/paper.yaml`](../../../benchmarks/paper.yaml) 列出每個任務的已發表模型，並在 `protocols` 下說明每個任務的數字如何測量：

| 任務 | 指標 | 資料 | 模型 | 容許差距 |
|---|---|---|---|---|
| 偵測 | 框 AP | COCO val2017（5000 張） | YOLOX, RTMDet, RT-DETR, D-FINE, FCOS | 0.3 |
| 實例分割 | 遮罩 AP | COCO val2017（5000） | Mask R-CNN R50-FPN | 0.3 |
| 分類 | top-1 | ImageNet-1k val（50000） | ResNet-18, 34, 50, 101（*ResNet strikes back*, A1） | 0.3 |
| 語意分割 | mIoU | ADE20K val（2000） | DeepLabV3-R50；VOC 上的 DeepLabV3-R101 與 FCN-R101（測試伺服器的數字，`comparable: false`） | 0.5 |
| 關鍵點 | OKS AP，評估方式 `coco` | COCO val2017（5000） | SimpleBaseline-R18, R50 | 1.0 |

[`cvlib/catalog.py`](../../../cvlib/catalog.py) 的 `leaderboard()` 把它們和 `benchmarks/results/` 的紀錄，以及內建 recipe 已完成的 *eval* 與 *bench* 工作結果合併（覆寫設定改變了實驗的工作不列入）。只有以該任務的評估方式涵蓋整個資料集的紀錄才會和論文比較；其他的會標示為試跑並附上圖片數，絕不算作已驗證。

在介面中：「比較 → 跑分表」。選擇任務、勾選模型，再排入試跑（每個模型 N 張圖片）、完整評估或測速；每個模型以官方權重各自成為一個工作。沒有驗證資料的模型會回報，其他的照常排入。HTTP 的做法：以 `{"recipes": ["yolox_s_coco"], "kind": "eval", "limit": 50}` 呼叫 `POST /api/leaderboard/run`。在指令列，`cvlib eval ... --limit 50` 會評估平均分布在整個資料集中的 50 張圖片，所有任務都適用。

## 論文的關鍵點評估方式

`cvlib eval` 對關鍵點 recipe 通常以標準答案的框（或 `--det-boxes` 中配對到的框）為每個已標註的人計分。`--protocol coco` 用論文的方式計算 AP：每個人的偵測都會裁切，不論有沒有配對到人；熱圖與鏡像裁切的熱圖取平均；實例的分數是框的分數乘以信心高於 0.2 的關鍵點的平均信心；與較佳姿態的 OKS 超過 0.9 的會移除；面積使用標註的面積。框來自 `--det-boxes`，或 `--det-recipe` 搭配 `--det-weights`。

```bash
cvlib eval configs/recipes/simplepose_r50_coco.yaml --weights simplepose_r50_coco \
    --det-recipe configs/recipes/yolox_x_coco.yaml --det-weights yolox_x --limit 24
```

`cvlib bench` 以模型自己的輸入大小測量：`data.img_size`（正方形）；關鍵點模型為 `data.input_size`（紀錄中為 `[width, height]`）；動作模型為 `[keypoints, samples]`。`--size` 可以改用其他正方形大小。

## 範例

```bash
cvlib eval configs/recipes/yolox_s_coco.yaml --weights yolox_s --save benchmarks/results/yolox_s.json --errors
cvlib bench configs/recipes/yolox_s_coco.yaml --iters 0 --save benchmarks/results/size/yolox_s.json
cvlib report benchmarks/results --output benchmarks/TABLE.md
```

```python
from cvlib.api import detector_from_recipe
from cvlib.core.config import load_recipe
from cvlib.engine.bench import count_flops, count_params

det = detector_from_recipe(load_recipe("configs/recipes/yolox_s_coco.yaml"), with_criterion=False).eval()
print(count_params(det) / 1e6, count_flops(det, 640) / 1e9)   # 約 8.97 M 參數、26.7 GFLOPs
```

`cvlib eval` 需要 recipe 的驗證集（`*_coco` recipe 為 COCO val2017）。

## 測試

[`tests/test_bench.py`](../../../tests/test_bench.py)（FLOPs、紀錄、表格）、[`tests/test_paper_models.py`](../../../tests/test_paper_models.py)（跑分表、批次排入、論文的評估方式）、[`tests/test_errors.py`](../../../tests/test_errors.py)（錯誤分解）、[`tests/test_data_and_engine.py`](../../../tests/test_data_and_engine.py)（評估器）、[`tests/test_instance_seg.py`](../../../tests/test_instance_seg.py)（遮罩指標）。

## 擴充

- 為現有任務新增指標：在 `COCOEvaluator.score` 計算，並把名稱加進 `stat_names`，紀錄、日誌與介面就會採用。
- 新任務的評估：在 `TASKS` 為它設定 `iou_types` 與 `primary_metric`（[模型圖](model-graph.md#任務)）。

## 相關文件

[外部模型](external-models.md) · [訓練](data-and-training.md) · [偵測模型](detectors.md) · [追蹤](tracking.md)（HOTA／CLEAR／IDF1） · [`benchmarks/README.md`](../../../benchmarks/README.md)
