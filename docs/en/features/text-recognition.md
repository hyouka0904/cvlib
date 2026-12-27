# Text recognition (OCR)

Reads text in pictures. A recognition model reads one word or line: CRNN (Shi et al., *An End-to-End Trainable Neural
Network for Image-based Sequence Recognition*, TPAMI 2017). For whole pictures, CRAFT (Baek et al., *Character Region
Awareness for Text Detection*, CVPR 2019) finds the words first. A [task kit](task-kits.md) named `ocr`.

| File | Role |
|---|---|
| [`cvlib/modules/ocr.py`](../../../cvlib/modules/ocr.py) | `TextVGG`, `CTCHead`, `CRAFT` |
| [`cvlib/kits/ocr.py`](../../../cvlib/kits/ocr.py) | Label files, `CTCCriterion`, decoding, metrics, `TextDetector` |
| [`crnn_english.yaml`](../../../configs/recipes/crnn_english.yaml) | Detection and recognition with published weights; fine-tuning |
| [`crnn_mjsynth.yaml`](../../../configs/recipes/crnn_mjsynth.yaml) | The paper's training on MJSynth |
| [`crnn_synthetic_smoke.yaml`](../../../configs/recipes/crnn_synthetic_smoke.yaml) | CPU smoke run |

Two sets of weights are registered: `crnn_english_g2` (EasyOCR's English model, Apache-2.0) and `craft_mlt_25k` (the
authors' general detector, MIT). With them no training is needed:

```bash
cvlib predict configs/recipes/crnn_english.yaml sign.jpg --weights crnn_english_g2 --output read.jpg --save read.json
```

The result has the whole `text` in reading order and `words` with score and corners. Words below the confidence are left
out.

## Data

`ann_file` lists one picture of a word or line per row: `path<TAB>text`, `path, "text"` (ICDAR) or `path text`, with paths
relative to `root` (default: the folder of the file). `format: mjsynth` takes the text from MJSynth's file names. Label
your own pictures in a project with the task *Text recognition* ([Annotation](annotation.md)); a snapshot cuts the texts out
and writes this list.

`charset` in the recipe lists the characters; without it they come from the training set. A charset without capitals makes
the texts lower case. Characters outside it are dropped from the training texts, and texts that need more columns than the
picture has are left out; both are printed at the start. The checkpoint stores the charset.

`input.resize` is `stretch` (every picture becomes `data.img_size`) or `keep_ratio` (padded with its last column, squeezed
only if it is longer).

## Detector

The `detector` section of a recipe names the graph, weights and input of the detector, `canvas` (longest side), and the
thresholds `text_thr`, `link_thr` and `low_text`. Without the section, the picture itself is read as one word. The detector
is used as published: training CRAFT needs boxes per character and is not available. Upright and turned words are read;
vertical text is not.

## Metrics

`word_acc` (picks the checkpoint) is the share of texts without an error, `CER` the edit distance divided by the length of
the true texts. `eval: {alphanumeric: true}` compares letters and digits only, without case, as papers on scene text do.
