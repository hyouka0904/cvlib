# cvlib 開發文件

要開發 cvlib 請從這裡開始。使用者的指令在 [USAGE.md](USAGE.md)；這份文件說明程式怎麼運作、怎麼修改。

## 概觀

cvlib 用純 PyTorch 重現電腦視覺論文，並和發表的數字比較。它的網頁介面把整個流程放在同一處：編輯模型圖、排入訓練、跑基準、標註、預標註、分析錯誤、再訓練。支援的任務有物件偵測、實例分割、單標籤影像分類、語意分割、top-down 2D 關鍵點估計與骨架式動作辨識，偵測模型之上還有多目標追蹤，另有[任務套件](features/task-kits.md)的各項任務。

- 模型是由具名元件組成的 YAML 圖，加上一份寫明資料、loss、優化器與排程的 recipe。
- 每次執行都記錄來源；基準不會混用不同硬體的數字。
- 只有一個程式執行工作佇列：終端介面啟動的背景服務，或同時提供 API 與網頁介面的 `cvlib serve`。工作在各自的程序中執行。

目前狀態、待驗證項目與下一步記在 [HANDOFF.md](../../HANDOFF.md)。產品範圍與路線圖在 [PLAN.md](PLAN.md)。

## 架構摘要

```mermaid
flowchart LR
  CLI[cvlib CLI] & TUI[終端介面] & GUI["網頁介面 → 伺服器"] --> SCH[排程器] --> JOB["工作行程（cvlib train / eval / pipeline …）"]
  JOB --> ENG[引擎] --> DET["偵測模型 = 模型圖 + criterion + postprocess"]
  GUI --> ANN[標註] --> SNAP[快照] --> JOB
  JOB --> PIPE[pipeline] --> TRK[追蹤]
```

詳細說明：[architecture.md](architecture.md)。

## 功能文件

| 模組 | 程式碼 | 文件 |
|---|---|---|
| 註冊表、模型圖、元件、任務、recipe | `cvlib/core`, `cvlib/graph`, `cvlib/modules`, `cvlib/tasks.py` | [features/model-graph.md](features/model-graph.md) |
| 自己的 loss、指標與實驗；用一批資料試跑 | `cvlib/detectors/losses.py`, `cvlib/engine/own_metrics.py`, `cvlib/experiment.py`, `cvlib/kits/own.py`, `cvlib/engine/trial.py`, `examples/own_training` | [features/own-training.md](features/own-training.md) |
| 把自己的模組當元件 | `cvlib/custom`, `examples/own_modules` | [features/own-modules.md](features/own-modules.md) |
| 偵測模型系列（YOLOX、RT-DETR、D-FINE、FCOS、RTMDet、YOLOX-Seg） | `cvlib/detectors`, `cvlib/ops` | [features/detectors.md](features/detectors.md) |
| 資料集、增強、訓練器 | `cvlib/data`, `cvlib/engine` | [features/data-and-training.md](features/data-and-training.md) |
| COCO 評估、錯誤分解、基準 | `cvlib/engine`, `benchmarks/` | [features/evaluation-and-benchmarks.md](features/evaluation-and-benchmarks.md) |
| cvlib 以外的模型 | `cvlib/external` | [features/external-models.md](features/external-models.md) |
| 比較報告 | `cvlib/compare.py`, `cvlib/fairness.py` | [features/comparison-report.md](features/comparison-report.md) |
| 推論、ONNX 匯出、官方權重 | `cvlib/engine/predictor.py`, `cvlib/export`, `cvlib/weights` | [features/inference-export-weights.md](features/inference-export-weights.md) |
| 實驗排程器 | `cvlib/scheduler` | [features/scheduler.md](features/scheduler.md) |
| 隨機種子、消融、提早停止、顯著性、表格 | `cvlib/study.py`, `cvlib/study_report.py`, `cvlib/stats.py`, `cvlib/scheduler/stopping.py` | [features/experiment-design.md](features/experiment-design.md) |
| 逐樣本比較、抗干擾、特徵分布圖、熱力圖、論文圖 | `cvlib/analysis/`, `cvlib/engine/probe.py`, `cvlib/server/analysis_api.py` | [features/model-analysis.md](features/model-analysis.md) |
| ViT 與 DINO 骨幹、LoRA、蒸餾 | `cvlib/modules/vit.py`, `cvlib/weights/lora.py`, `cvlib/distill.py` | [features/fine-tuning.md](features/fine-tuning.md) |
| 輸入預覽、資料探索、訓練剖析 | `cvlib/engine/preview.py`, `cvlib/analysis/explore.py`, `cvlib/analysis/profile.py` | [features/data-exploration.md](features/data-exploration.md) |
| 3D 場景：相機、新視角、表面、檢視器 | `cvlib/scene/`, `cvlib/server/scenes_api.py`, `web/src/lib/viewer3d.ts` | [features/scenes.md](features/scenes.md) |
| 桌面 APP、以 SSH 使用其他主機 | `cvlib/app` | [features/desktop-app.md](features/desktop-app.md) |
| 安裝、更新、加裝套件 | `cvlib/selfinstall.py`, `install.sh`, `install.ps1`, `packaging/` | [guides/install.md](guides/install.md) |
| 終端介面 | `cvlib/tui` | [features/terminal-interface.md](features/terminal-interface.md) |
| 即時串流（攝影機、RTSP、影片檔） | `cvlib/stream.py`, `web/src/pages/Live.tsx` | [features/live-stream.md](features/live-stream.md) |
| 伺服器與網頁介面 | `cvlib/server`, `web/` | [features/server-and-gui.md](features/server-and-gui.md) |
| 標註工具 | `cvlib/annotate` | [features/annotation.md](features/annotation.md) |
| 多目標追蹤 | `cvlib/tracking` | [features/tracking.md](features/tracking.md) |
| 推論 pipeline | `cvlib/pipeline` | [features/pipelines.md](features/pipelines.md) |
| 影像分類（任務、訓練器、類別對照、裁切／分類節點） | `cvlib/engine/classify.py`, `cvlib/data/classification.py`, `cvlib/pipeline/classify_nodes.py` | [features/classification.md](features/classification.md) |
| 語意分割（遮罩編碼、分割器、mIoU 報告、遮罩編輯器、遮罩節點） | `cvlib/data/segmentation.py`, `cvlib/engine/segment.py`, `cvlib/annotate/semseg.py`, `cvlib/pipeline/seg_nodes.py` | [features/semantic-segmentation.md](features/semantic-segmentation.md) |
| 關鍵點估計（骨架、裁切幾何、PCK／OKS 報告、關鍵點編輯器、關鍵點節點） | `cvlib/data/keypoints.py`, `cvlib/engine/keypoint.py`, `cvlib/annotate/keypoints.py`, `cvlib/pipeline/kpt_nodes.py` | [features/keypoint-estimation.md](features/keypoint-estimation.md) |
| 影片骨架追蹤（每條軌跡的關鍵點、骨架 JSON Lines 與時間序列、骨架結果頁） | `cvlib/pipeline/pose.py`, `cvlib/pipeline/classify_nodes.py`（軌跡裁切）, `cvlib/tracking/synthetic_pose.py` | [features/video-pose-tracking.md](features/video-pose-tracking.md) |
| 骨架式動作辨識（軌跡區段、視窗、時間 CNN、動作節點、端到端分數） | `cvlib/data/action.py`, `cvlib/engine/action.py`, `cvlib/annotate/actions.py`, `cvlib/pipeline/action_nodes.py`, `cvlib/pipeline/action_eval.py` | [features/action-recognition.md](features/action-recognition.md) |
| 任務套件：下列任務共用的訓練器、報告、預測與介面頁面 | `cvlib/kits/base.py`, `cvlib/kits/run.py` | [features/task-kits.md](features/task-kits.md) |
| 多標籤分類 | `cvlib/kits/multilabel.py` | [features/multi-label.md](features/multi-label.md) |
| 影像檢索（Proxy-Anchor） | `cvlib/kits/retrieval.py`, `cvlib/modules/embed.py` | [features/image-retrieval.md](features/image-retrieval.md) |
| 異常偵測（PatchCore） | `cvlib/kits/anomaly.py`, `cvlib/modules/patchcore.py` | [features/anomaly-detection.md](features/anomaly-detection.md) |
| 單圖深度（MiDaS） | `cvlib/kits/depth.py`, `cvlib/modules/depth.py`, `efficientnet.py` | [features/depth.md](features/depth.md) |
| 光流（RAFT） | `cvlib/kits/flow.py`, `cvlib/modules/raft.py` | [features/optical-flow.md](features/optical-flow.md) |
| 影片分類、從像素辨識動作（R(2+1)D） | `cvlib/kits/video.py`, `cvlib/modules/video.py`, `cvlib/pipeline/person_nodes.py` | [features/video-classification.md](features/video-classification.md) |
| 雙人互動（ST-GCN） | `cvlib/kits/interaction.py`, `cvlib/modules/stgcn.py`, `cvlib/pipeline/person_nodes.py` | [features/interaction.md](features/interaction.md) |
| 旋轉框物件偵測（Rotated FCOS、KLD） | `cvlib/kits/rotated.py`, `cvlib/modules/rotated.py`, `cvlib/ops/rotated.py` | [features/rotated-detection.md](features/rotated-detection.md) |
| 全景分割（Panoptic-DeepLab） | `cvlib/kits/panoptic.py`, `cvlib/modules/panoptic.py` | [features/panoptic-segmentation.md](features/panoptic-segmentation.md) |
| 一個模型同時做分割與深度（不確定度加權） | `cvlib/kits/multitask.py` | [features/multi-task.md](features/multi-task.md) |
| 文字辨識（CRAFT 與 CRNN） | `cvlib/kits/ocr.py`, `cvlib/modules/ocr.py` | [features/text-recognition.md](features/text-recognition.md) |
| 影片物件分割（STCN） | `cvlib/kits/vos.py`, `cvlib/modules/stcn.py` | [features/video-object-segmentation.md](features/video-object-segmentation.md) |
| 3D 人體姿態（提升法） | `cvlib/kits/pose3d.py`, `cvlib/modules/lifting.py` | [features/pose-3d.md](features/pose-3d.md) |

## 目錄結構

```text
cvlib/          Python 套件（見上表）；cli/main.py 是 `cvlib` 指令
configs/        內建模型圖（models/）與 recipe（recipes/）
web/            React + TypeScript 介面，建置到 cvlib/server/static/
tests/          pytest 測試與測試資料（tests/data/）
packaging/      正式版的檔案、Windows 安裝程式
scripts/        準備資料集、產生設定檔（gen/）、與 TrackEval 交叉比對
benchmarks/     結果紀錄、產生的表格、論文數字（paper.yaml）、真實影片檢查（real_action/）
docs/           使用手冊、設計與開發文件；en/ 為英文，zh-TW/ 為繁體中文，images/ 為共用圖片
```

## 指南與設計

- [guides/install.md](guides/install.md)：安裝、更新與移除 cvlib；製作正式版。
- [guides/setup.md](guides/setup.md)：開發環境、選用套件、介面開發、`CVLIB_HOME`。
- [guides/testing.md](guides/testing.md)：pytest、Vitest、CI、與參考實作交叉比對。
- [guides/gpu-verification.md](guides/gpu-verification.md)：所有需要 GPU 的項目，以及為復現論文數字準備了什麼。
- [guides/real-action-check.md](guides/real-action-check.md)：在真實影片上重做動作辨識的檢查。
- [design/decisions.md](design/decisions.md)：技術決策、理由與取捨。
- [PLAN.md](PLAN.md)：產品決策、授權規則、基準規則、路線圖。
- [design/delivery-plan.md](design/delivery-plan.md)：各里程碑的交付物、驗收條件與狀態。
- [COMPARISON.md](COMPARISON.md)：cvlib 與相似專案的比較。
- [../AGENTS.md](../../AGENTS.md)：每次修改都要遵守的文件規範與完成定義。

## 閱讀順序

1. 這一頁，接著是 [architecture.md](architecture.md)。
2. [guides/setup.md](guides/setup.md) 與 [guides/testing.md](guides/testing.md)，建立可以開發的環境。
3. [features/model-graph.md](features/model-graph.md) 與 [features/detectors.md](features/detectors.md)：其他一切所依據的核心概念。
4. 你要修改的部分的功能文件；若要改變沿用參考實作的行為，先看 [design/decisions.md](design/decisions.md)。
