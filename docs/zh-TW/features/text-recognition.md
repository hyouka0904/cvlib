# 文字辨識（OCR）

讀出圖片中的文字。辨識模型讀一個字詞或一行：CRNN（Shi et al., *An End-to-End Trainable Neural Network for Image-based Sequence Recognition*, TPAMI 2017）。對整張圖片，先用 CRAFT（Baek et al., *Character Region Awareness for Text Detection*, CVPR 2019）找出字詞。這是名為 `ocr` 的[任務套件](task-kits.md)。

| 檔案 | 職責 |
|---|---|
| [`cvlib/modules/ocr.py`](../../../cvlib/modules/ocr.py) | `TextVGG`, `CTCHead`, `CRAFT` |
| [`cvlib/kits/ocr.py`](../../../cvlib/kits/ocr.py) | 標籤檔、`CTCCriterion`、解碼、指標、`TextDetector` |
| [`crnn_english.yaml`](../../../configs/recipes/crnn_english.yaml) | 用公開權重偵測與辨識；微調 |
| [`crnn_mjsynth.yaml`](../../../configs/recipes/crnn_mjsynth.yaml) | 論文在 MJSynth 上的訓練 |
| [`crnn_synthetic_smoke.yaml`](../../../configs/recipes/crnn_synthetic_smoke.yaml) | CPU 試跑 |

登記了兩組權重：`crnn_english_g2`（EasyOCR 的英文模型，Apache-2.0）與 `craft_mlt_25k`（作者的通用偵測器，MIT）。有了它們就不需要訓練：

```bash
cvlib predict configs/recipes/crnn_english.yaml sign.jpg --weights crnn_english_g2 --output read.jpg --save read.json
```

結果包含依閱讀順序排列的完整 `text`，以及附分數與角點的 `words`。低於信心門檻的字詞不列出。

## 資料

`ann_file` 每列寫一張字詞或單行圖片：`path<TAB>text`、`path, "text"`（ICDAR）或 `path text`，路徑相對於 `root`（預設為該檔案所在的資料夾）。`format: mjsynth` 從 MJSynth 的檔名取得文字。想標註自己的圖片，請用任務為「文字辨識」的專案（[標註](annotation.md)）；快照會把文字裁切出來並寫出這份清單。

recipe 的 `charset` 列出字元；沒有設定時從訓練集取得。字元集不含大寫時，文字會轉成小寫。不在字元集內的字元會從訓練文字中去掉；所需欄數超過圖片欄數的文字會排除；兩者都在開始時印出。字元集存在檢查點裡。

`input.resize` 可以是 `stretch`（每張圖片都變成 `data.img_size`）或 `keep_ratio`（以最後一欄補齊，太長時才壓縮）。

## 偵測器

recipe 的 `detector` 區段指定偵測器的模型圖、權重與輸入、`canvas`（最長邊），以及門檻 `text_thr`、`link_thr` 與 `low_text`。沒有這個區段時，整張圖片當作一個字詞來讀。偵測器照公開的樣子使用：訓練 CRAFT 需要每個字元的框，這裡沒有提供。能讀直立與旋轉的字詞，不能讀直排文字。

## 指標

`word_acc`（用來挑檢查點）是完全正確的文字比例，`CER` 是編輯距離除以真實文字的長度。`eval: {alphanumeric: true}` 只比較字母與數字且不分大小寫，與場景文字論文的做法相同。
