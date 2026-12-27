# GPU 驗證與論文復現

所有還需要 GPU 的項目都列在這一份清單。cvlib 實作已發表的模型；有了 GPU 機器之後復現它們公布的數字，讓使用者能拿自己的模型來比較。在有這樣的機器之前，模型只需要「能跑」：建立、載入官方權重、訓練幾步、評估並儲存紀錄。不會因此宣稱任何準確率，也不做任何調校。

數字的規則在 [PLAN.md](../PLAN.md#復現與基準規則)，紀錄檔與表格在[評估與基準](../features/evaluation-and-benchmarks.md)。

## 準備狀況

| 部分 | 狀態 |
|---|---|
| 有論文數字的偵測模型 | [`benchmarks/paper.yaml`](../../../benchmarks/paper.yaml) 中有 22 個：YOLOX 6、RTMDet 5、RT-DETR 5、D-FINE 5、FCOS 1 |
| 其他有論文數字的任務 | 實例分割 1（Mask R-CNN）、分類 4（ResNet A1）、語意分割 3（ADE20K 1 個；VOC 2 個，其數字屬於不公開的測試集）、關鍵點 2（SimpleBaseline） |
| 大小表（參數量、GFLOPs） | 22 個模型都完成：[`benchmarks/TABLE.md`](../../../benchmarks/TABLE.md) |
| Recipe | 以上全部都有 COCO recipe；只有 YOLOX-S、RT-DETR-R18 與 RT-DETR-R50 有 VOC recipe |
| 跑分表 | 每個任務一張表，可批次評估：[跑分表](../features/evaluation-and-benchmarks.md#跑分表) |
| TensorRT 測速 | 尚未實作 |
| 沒有公布的數字 | `resnet18_seg`、`keypoint_r18`、YOLOX-Seg 與 `pose_tcn` 是 cvlib 自己的小模型 |

需要連到的主機：`github.com`（YOLOX、RT-DETR、D-FINE 權重）、`download.openmmlab.com`（RTMDet）、`download.pytorch.org`（FCOS、torchvision 骨幹）、`s3.amazonaws.com`（COCO）。VOC 與 MOT17 另需 `host.robots.ox.ac.uk` 與 `motchallenge.net`。

```bash
mkdir -p "$CVLIB_HOME/datasets/coco" && cd "$CVLIB_HOME/datasets/coco"
curl -O https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip                              # 0.8 GB
curl -O https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip      # 0.25 GB
curl -O https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip                            # 只有訓練需要
unzip -q val2017.zip && unzip -q annotations_trainval2017.zip
```

在 CPU 上用 COCO val2017 的 24 張圖片試跑（只證明一切能執行；AP 沒有意義）：

| 檢查項目 | 結果 |
|---|---|
| 下載官方權重、評估、儲存紀錄 | 24 個模型中的 18 個：YOLOX 6、RT-DETR 5、D-FINE 5、SimplePose 2 |
| 同上，但這裡連不到權重主機 | RTMDet 5 與 FCOS 1：模型、資料與評估以訓練一個 epoch 的權重執行過（RTMDet tiny 與 S、FCOS）；沒有檢查官方檔案的載入 |
| 用 COCO recipe 訓練一個 epoch，再評估檢查點 | YOLOX-Nano、RTMDet-Tiny、RTMDet-S、RT-DETR-R18、D-FINE-N、FCOS（4 張圖片）、YOLOX-S-Seg、SimplePose-R18 |
| `cvlib bench` 與 `cvlib report` | 除 FCOS 外的相同 recipe；表格有寫出 |

## 清單

每一項都需要 Linux、NVIDIA GPU、CUDA 版 PyTorch（`nvidia-smi` 可用，且 `python -c "import torch; print(torch.cuda.is_available())"` 印出 `True`）與 `uv sync`。每筆紀錄都會自動保存 git commit、recipe 雜湊、GPU、驅動程式、CUDA 與 PyTorch 版本。

| # | 內容 | 硬體、資料、權重 | 指令 | 通過條件 | 紀錄 |
|---|---|---|---|---|---|
| G1 | 官方權重達到公布的 AP | 1 張 GPU；COCO val2017；官方權重 | 對 `paper.yaml` 的每個偵測模型與 `mask_rcnn_r50_fpn_coco`（遮罩 AP）執行 `cvlib eval configs/recipes/<name>.yaml --weights <weights> --save benchmarks/results/coco/<name>.json --errors`；或在介面的「比較 → 跑分表」全選後按「完整評估」 | \|AP − 公布值\| ≤ 0.3 | AP、AP50、AP75、APs/m/l |
| G2 | 推論速度 | 1 張 GPU，沒有其他程式在跑 | `cvlib bench configs/recipes/<name>.yaml --half --warmup 100 --iters 1000 --save benchmarks/results/<gpu>/<name>.json`，再不加 `--half` 跑一次 | 能執行；FP16 不比 FP32 慢 | 延遲、FPS |
| G3 | FP16 與 FP32 的 AP 相同 | 同 G1 | 在 YOLOX-S 與 RT-DETR-R18 上以 `--amp fp16`、`--amp bf16` 與 `--amp fp32` 執行 G1 | AP 相差 ≤ 0.1 | 各自的 AP |
| G4 | 單 GPU 搭配 AMP 訓練 | 1 張 GPU；COCO train2017；ImageNet 骨幹權重 | `cvlib train configs/recipes/yolox_s_coco.yaml --work-dir runs/yolox_s --set schedule.epochs=1` | 沒有 NaN；`last.pt` 能用 `--resume` 接續 | loss 曲線、每秒圖片數、VRAM 峰值、每個 epoch 的時間 |
| G5 | DDP | 2 張 GPU，Linux（NCCL） | `torchrun --standalone --nproc_per_node=2 -m cvlib train configs/recipes/yolox_s_coco.yaml --work-dir runs/yolox_s_ddp --set schedule.epochs=1` | 驗證計入 5000 張圖片；兩個 rank 都結束 | 每秒圖片數（對照 G4）、每張 GPU 的 VRAM |
| G6 | 以相同設定跑 VOC | 1 張 GPU；VOC 07+12 | `cvlib train configs/recipes/<name>_voc.yaml` | 能跑完；每個模型的 epoch、大小與增強相同 | AP50、AP |
| G7 | 完整復現 | 多張 GPU；COCO train2017 | 照原樣執行 `cvlib train configs/recipes/<name>.yaml`（YOLOX-S 為 300 epoch） | \|AP − 公布值\| ≤ 0.5 | AP、訓練時間 |
| G8 | COCO 關鍵點 | 1 張 GPU；COCO val2017 | `cvlib eval configs/recipes/simplepose_r50_coco.yaml --weights simplepose_r50_coco --det-recipe configs/recipes/yolox_x_coco.yaml --det-weights yolox_x --save benchmarks/results/coco/simplepose_r50.json`，以及 R18 | \|AP − 公布值\| ≤ 1.0（論文使用另一個人體偵測器） | OKS AP |
| G9 | 分割、分類、關鍵點與動作的訓練 | 1 張 GPU；合成資料集 | 以 `--device cuda` 執行 `*_synthetic_smoke` recipe | 指標與 CPU 相差在 0.02 以內 | 指標、時間、VRAM |
| G10 | 用長影片跑 pipeline | 1 張 GPU；30 分鐘以上的影片 | 介面 → Pipeline → 「追蹤影片中的物件及其骨架」 | 記憶體不隨時間增加；輸出完整 | 各階段每格毫秒數、VRAM、程序記憶體 |
| G11 | 排程器搭配真正的 GPU | 2 張 GPU | 介面：排入三個訓練工作；`cvlib serve --reserve 0` | 每張 GPU 一個工作；`--reserve 0` 時 GPU 0 保持空閒；取消後記憶體釋放 | — |
| G11b | GPU 面板與共用 | 與他人共用、有 2 張 GPU 的機器 | `cvlib`；在 GPU 1 啟動另一個程式，排入兩個訓練工作；`/gpu` | 使用率、記憶體、溫度與擁有者和 `nvidia-smi` 相同；那個程式結束前 GPU 1 不分配工作 | — |
| G12 | 即時串流 | 1 張 GPU；攝影機或 RTSP 位址 | `cvlib stream <source> configs/recipes/dfine_s_coco.yaml --weights dfine_s --seconds 600` | 延遲不會累積；拔掉攝影機後串流能恢復 | 延遲、略過的影格、FPS |
| G13 | ImageNet 分類器 | 1 張 GPU；以類別資料夾存放的 ImageNet-1k val | `cvlib eval configs/recipes/resnet50_imagenet.yaml --weights resnet50_a1_in1k --save benchmarks/results/imagenet/resnet50.json`，以及 R18、R34、R101 | \|top-1 − 公布值\| ≤ 0.3 | top-1、top-5 |
| G14 | ADE20K 分割器 | 1 張 GPU；用 `scripts/seg_dataset.py ade20k` 處理的 ADEChallengeData2016 | `cvlib eval configs/recipes/deeplabv3_r50_ade20k.yaml --weights deeplabv3_r50_ade20k --save benchmarks/results/ade20k/deeplabv3_r50.json` | \|mIoU − 42.5\| ≤ 0.5；用整張圖片而非滑動視窗可能損失更多：請記錄 | mIoU、像素準確率 |
| G28 | GPU 上的剖析與 LoRA | 1 張 GPU | `cvlib analyze profile configs/recipes/yolox_s_coco.yaml --steps 50`，再加 `--set train.batch=32`；在任一類別資料夾上執行 `cvlib train configs/recipes/dinov2_vits14_cls.yaml` | 每秒步數與一般訓練相差在 15 % 以內；記憶體峰值與 `nvidia-smi` 一致；LoRA 以 AMP 訓練沒有 NaN | 各階段、VRAM 峰值 |

### 第 4 步加入的任務

每項一張 GPU。執行 `cvlib train configs/recipes/<recipe>.yaml --work-dir runs/<recipe>`，再以 `best.pt` 與 `--save` 執行 `cvlib eval`；有官方權重的直接評估。比較用的數字請從論文本身取得，並在紀錄中註明來源：這些數字目前都還沒寫進 cvlib。在 cvlib 支援的範圍內，recipe 依照論文的設定；差異寫在各 recipe 的開頭。

| # | 內容 | 資料 | Recipe | 指標 |
|---|---|---|---|---|
| G15 | 多標籤 | 與論文相同的 COCO 2014 切分，或 2017 | `resnet101_multilabel_coco` | mAP |
| G16 | 影像檢索 | CUB-200-2011 | `proxy_anchor_r50_cub` | R@1 |
| G17 | 異常偵測 | MVTec AD，每個類別跑一次（不需訓練） | `patchcore_wrn50_mvtec` | 影像與像素 AUROC，各類別平均 |
| G18 | 深度 | NYU Depth v2 | `midas_small_nyu` | abs_rel, delta1 |
| G19 | 光流 | 用 Sintel 或 KITTI 評估 `raft_things`；用 FlyingChairs／FlyingThings3D 訓練 | `raft_things` | EPE |
| G20 | 影片分類 | Kinetics-400 val（評估官方權重）；UCF101（訓練） | `r2plus1d_r18_k400` | top-1, top-5 |
| G21 | 雙人互動 | 用 `scripts/convert_ntu_skeletons.py` 處理的 NTU RGB+D | `stgcn_interaction` | top-1 |
| G22 | 旋轉框 | DOTA v1.0 | `rotated_fcos_r50_dota` | AP50 |
| G23 | 全景分割 | COCO panoptic | `panoptic_deeplab_r50_coco` | PQ |
| G24 | 分割與深度 | 40 類的 NYU Depth v2 | `multitask_r50_nyu` | mIoU, abs_rel |
| G25 | 文字辨識 | 用 MJSynth 訓練，用 IIIT5K／SVT／IC13 評估 | `crnn_mjsynth` | 整字準確率 |
| G26 | 影片物件分割 | DAVIS 2017 val；權重 `stcn`，不訓練 | `stcn_davis` | JF |
| G27 | 3D 姿態 | 用 `scripts/convert_human36m.py` 處理的 Human3.6M | `lifting_mlp_h36m` | MPJPE, P-MPJPE |

VRAM 峰值：在工作執行時用 `nvidia-smi --query-gpu=memory.used --format=csv -l 1`，或看介面的系統卡片。完成後執行 `cvlib report benchmarks/results --output benchmarks/TABLE.md`；介面的跑分表讀取相同的紀錄。

## 已在 CPU 上檢查過

這些不再列入清單：官方 YOLOX、RT-DETR 與 D-FINE 檔案逐一張量載入，參數量與 GFLOPs 和論文一致，FCOS 與 torchvision 一致，DDP 邏輯（gloo，兩個程序）、接續訓練、以 CPU 工作執行排程器、用短影片執行所有 pipeline。數字見 [HANDOFF.md](../../../HANDOFF.md#verification-results)。
