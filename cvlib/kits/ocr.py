"""Text recognition, and reading a whole picture with a text detector in front.

**Recognition.** CRNN (Shi et al., TPAMI 2017): convolutions, two bidirectional LSTM layers and the CTC loss, for
pictures of one word or line. This is the model that is trained and evaluated.

**Detection.** With ``detector`` in the recipe, prediction first finds the words with CRAFT (Baek et al., CVPR 2019) and
reads each one. CRAFT is used with its published weights; training it needs boxes per character and is not available.

**Data.** ``ann_file``, a text file with one picture per line: ``path<TAB>text``, ``path, "text"`` (ICDAR) or ``path
text``; paths are relative to ``root`` (default: the folder of the file). ``format: mjsynth`` takes the text from the
file names of MJSynth (``12_Word_345.jpg``). The characters are the recipe's ``charset`` (default: those of the training
set); capitals are lowered when it has none.

**Metrics.** ``word_acc``: share of texts read without an error; ``CER``: edit distance divided by the length of the
true texts. ``eval: {alphanumeric: true}`` compares letters and digits only, without case, as the papers do.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cvlib.core.registry import CRITERIA
from cvlib.kits.base import BestSoFar, Kit, Metric, Prediction, Sample, chw, load_image, load_input
from cvlib.viz import _label


@CRITERIA.register("CTCCriterion")
class CTCCriterion(nn.Module):
    """Connectionist temporal classification; class 0 is the blank."""

    def forward(self, out: torch.Tensor, targets: list[dict[str, torch.Tensor]], **_: object
                ) -> dict[str, torch.Tensor]:
        logp = out.float().log_softmax(2).transpose(0, 1)
        lengths = torch.tensor([len(t["text"]) for t in targets])
        loss = F.ctc_loss(logp, torch.cat([t["text"] for t in targets]).to(out.device),
                          torch.full((out.shape[0],), out.shape[1]), lengths, zero_infinity=True)
        return {"loss": loss, "loss_ctc": loss.detach()}


# ---------------------------------------------------------------------------- text


def read_labels(cfg: dict[str, Any]) -> list[tuple[Path, str]]:
    f = Path(cfg.get("ann_file") or "")
    if not f.is_file():
        raise ValueError(f"no dataset file {f}: a text recognition dataset needs ann_file")
    root = Path(cfg.get("root") or f.parent)
    rows = []
    for n, line in enumerate(f.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        if cfg.get("format") == "mjsynth":
            path = line.split()[0]
            parts = Path(path).stem.split("_")
            text = parts[1] if len(parts) == 3 else ""
        elif "\t" in line:
            path, text = line.split("\t", 1)
        elif m := re.fullmatch(r'(\S+),\s*"(.*)"\s*', line):
            path, text = m[1], m[2].replace('\\"', '"')
        else:
            path, _, text = line.partition(" ")
        if not text.strip():
            raise ValueError(f"{f}: line {n} has no text")
        rows.append((root / path.strip(), text.strip()))
    return rows


def ctc_decode(logits: torch.Tensor, charset: str) -> tuple[str, float]:
    """Best path of [T, classes]: repeats joined, blanks removed; and the geometric mean of the probabilities of the
    characters."""
    p, k = logits.softmax(1).max(1)
    first = torch.ones_like(k, dtype=torch.bool)
    first[1:] = k[1:] != k[:-1]
    keep = first & (k > 0)
    text = "".join(charset[i - 1] for i in k[keep].tolist())
    return text, float(p[keep].log().mean().exp()) if keep.any() else 0.0


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def alphanumeric(s: str) -> str:
    return "".join(c for c in s.lower() if c.isascii() and c.isalnum())


def word_image(image: np.ndarray, size: tuple[int, int], keep_ratio: bool, pad: bool = True) -> torch.Tensor:
    """Gray [1, H, W] of the model's height. ``keep_ratio`` keeps the shape up to the width of ``size`` and repeats the
    last column; without ``pad`` the picture keeps its own width, however long."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = size
    if keep_ratio:
        nw = max(8, math.ceil(gray.shape[1] / gray.shape[0] * h))
        nw = min(nw, w) if pad else nw
        gray = cv2.resize(gray, (nw, h), interpolation=cv2.INTER_CUBIC)
        if pad and nw < w:
            gray = cv2.copyMakeBorder(gray, 0, 0, 0, w - nw, cv2.BORDER_REPLICATE)
    else:
        gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_LINEAR)
    return chw(gray)


class TextDataset:
    def __init__(self, cfg: dict[str, Any], size: tuple[int, int], keep_ratio: bool) -> None:
        self.rows, self.size, self.keep_ratio = read_labels(cfg), size, keep_ratio
        self.charset: str | None = None  # set by the kit
        self.left_out = 0

    def encode(self, text: str) -> list[int]:
        return [self.charset.index(c) + 1 for c in text if c in self.charset] if self.charset else []

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
        path, text = self.rows[i]
        x = word_image(load_input(path), self.size, self.keep_ratio)
        return x, {"text": torch.tensor(self.encode(text), dtype=torch.long)}, {"file": str(path), "text": text}


# ---------------------------------------------------------------------------- detection


def text_boxes(region: np.ndarray, link: np.ndarray, text_thr: float, link_thr: float, low_text: float
               ) -> list[np.ndarray]:
    """Four corners of every word in the maps of CRAFT, clockwise from the top left (after ``craft_utils.py`` of the
    authors, MIT License): connected areas of characters and gaps that hold a sure character, without the gaps, grown a
    little, in their smallest rectangle."""
    text, gap = region > low_text, link > link_thr
    n, labels, stats, _ = cv2.connectedComponentsWithStats((text | gap).astype(np.uint8), connectivity=4)
    boxes = []
    for k in range(1, n):
        x, y, w, h, size = (int(v) for v in stats[k])
        if size < 10:
            continue
        grow = int(math.sqrt(size * min(w, h) / (w * h)) * 2)
        x0, y0, x1, y1 = max(x - grow, 0), max(y - grow, 0), x + w + grow + 1, y + h + grow + 1
        mine = labels[y0:y1, x0:x1] == k
        if region[y0:y1, x0:x1][mine].max() < text_thr:
            continue
        seg = (mine & ~(gap[y0:y1, x0:x1] & ~text[y0:y1, x0:x1])).astype(np.uint8)
        seg = cv2.dilate(seg, np.ones((1 + grow, 1 + grow), np.uint8))
        ys, xs = np.nonzero(seg)
        points = np.stack([xs + x0, ys + y0], 1).astype(np.float32)
        box = cv2.boxPoints(cv2.minAreaRect(points))
        a, b = np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[1] - box[2])
        if abs(1 - max(a, b) / (min(a, b) + 1e-5)) <= 0.1:  # a square turned on its corner
            (left, top), (right, bottom) = points.min(0), points.max(0)
            box = np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])
        boxes.append(np.roll(box, 4 - int(box.sum(1).argmin()), 0))
    return boxes


def reading_order(boxes: list[np.ndarray]) -> list[int]:
    """Lines from top to bottom, words from left to right. A word belongs to a line when its middle is less than half
    of a word's height away from the middle of the line's last word."""
    middle = [float(b[:, 1].mean()) for b in boxes]
    height = [float(np.ptp(b[:, 1])) for b in boxes]
    lines: list[list[int]] = []
    for i in sorted(range(len(boxes)), key=lambda i: middle[i]):
        if lines and abs(middle[i] - middle[lines[-1][-1]]) < 0.5 * min(height[i], height[lines[-1][-1]]):
            lines[-1].append(i)
        else:
            lines.append([i])
    return [i for line in lines for i in sorted(line, key=lambda i: float(boxes[i][:, 0].min()))]


def cut_word(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The content of a four-cornered box as an upright picture."""
    w = max(1, round(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3]))))
    h = max(1, round(max(np.linalg.norm(box[1] - box[2]), np.linalg.norm(box[3] - box[0]))))
    m = cv2.getPerspectiveTransform(box.astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


class TextDetector:
    """CRAFT from the ``detector`` section of a recipe: ``model``, ``pretrained``, ``input``, ``canvas`` (longest side
    in pixels) and the thresholds ``text_thr``, ``link_thr``, ``low_text``."""

    def __init__(self, cfg: dict[str, Any], device: torch.device) -> None:
        from cvlib.api import detector_from_recipe, load_pretrained
        from cvlib.engine.predictor import check_whole_load

        self.net = detector_from_recipe({"model": cfg["model"], "input": cfg.get("input")}, with_criterion=False)
        if not cfg.get("pretrained"):
            raise ValueError("the recipe's detector needs pretrained weights")
        check_whole_load(load_pretrained(self.net, cfg["pretrained"]), "detector", "model")
        self.net.to(device).eval()
        self.device, self.canvas = device, int(cfg.get("canvas", 1280))
        self.thresholds = tuple(float(cfg.get(k, d)) for k, d in (("text_thr", 0.7), ("link_thr", 0.4),
                                                                  ("low_text", 0.4)))

    def __call__(self, image: np.ndarray) -> list[np.ndarray]:
        h, w = image.shape[:2]
        f = min(self.canvas / max(h, w), 1.0)
        nh, nw = max(1, round(h * f)), max(1, round(w * f))
        x = np.zeros((-(-nh // 32) * 32, -(-nw // 32) * 32, 3), np.uint8)
        x[:nh, :nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        region, link = self.net(chw(x)[None].to(self.device)).float().cpu().numpy()[0]
        return [b * 2 * np.float32((w / nw, h / nh)) for b in text_boxes(region, link, *self.thresholds)]


# ---------------------------------------------------------------------------- kit


class OCRKit(Kit):
    task = "ocr"
    onnx_outputs = ("probs",)
    onnx_input = "words"
    free_size = {3: "width"}
    best = "word_acc"
    sample_score = ("word_acc", "higher")
    metric_info = {"word_acc": Metric(), "CER": Metric("lower")}
    default_size = (32, 100)
    has_classes = False

    def __init__(self, recipe: dict[str, Any]) -> None:
        super().__init__(recipe)
        self.charset: str | None = None
        self.keep_ratio = (recipe.get("input") or {}).get("resize", "stretch") != "stretch"
        self._detector: TextDetector | None = None
        if recipe.get("charset"):
            self.set_charset(str(recipe["charset"]), "the recipe")

    @classmethod
    def check(cls, recipe, kind):  # noqa: ANN001
        errors = []
        size = (recipe.get("data") or {}).get("img_size", cls.default_size)
        if isinstance(size, int) or size[0] < 32 or size[1] < 16:
            errors.append("data.img_size has to be [height, width], at least [32, 16]")
        chars = recipe.get("charset")
        if chars is not None and (not str(chars) or len(set(str(chars))) != len(str(chars))):
            errors.append("charset is empty or repeats a character")
        return errors, []

    def set_charset(self, charset: str, what: str) -> None:
        if self.charset and self.charset != charset:
            raise ValueError(f"{what} has other characters than the model: '{charset}' instead of '{self.charset}'")
        self.charset = self.recipe["charset"] = charset
        self.recipe["num_classes"] = len(charset) + 1

    def dataset(self, cfg: dict[str, Any], train: bool) -> TextDataset:
        return TextDataset(cfg, self.size, self.keep_ratio)

    def adopt(self, train, val) -> None:  # noqa: ANN001
        if not self.charset:
            self.set_charset("".join(sorted({c for _, t in train.rows for c in t})), "the training set")
        lower = not any(c.isupper() for c in self.charset or "")
        for ds in (train, val):
            if ds is None:
                continue
            ds.charset = self.charset
            ds.rows = [(p, t.lower() if lower else t) for p, t in ds.rows]
        # CTC needs a column per character, and one more between two equal ones
        columns = self.size[1] // 4 - 1
        rows = [(p, t) for p, t in train.rows
                if train.encode(t) and len(t) + sum(a == b for a, b in zip(t, t[1:])) <= columns]
        train.left_out = len(train.rows) - len(rows)
        if train.left_out and val is not None:
            print(f"{train.left_out} training texts are left out: too long for the width of the pictures, or without a "
                  "character of the charset")
            train.rows = rows
            if not rows:
                raise ValueError("no training text can be used")

    def state(self) -> dict[str, Any]:
        return {"charset": self.charset}

    def load_state(self, ckpt: dict[str, Any]) -> None:
        if ckpt.get("charset"):
            self.set_charset(ckpt["charset"], "the checkpoint")

    def example(self) -> torch.Tensor:
        return torch.rand(1, 1, *self.size) * 255

    def evaluate(self, model, loader, device, amp, out):  # noqa: ANN001
        plain = bool((self.recipe.get("eval") or {}).get("alphanumeric"))
        right = errors = length = n = 0
        worst = BestSoFar()
        for x, _, metas in loader:
            for y, meta in zip(self.run(model, x, device, amp), metas):
                read, _ = ctc_decode(y, self.charset or "")
                a, b = (alphanumeric(read), alphanumeric(meta["text"])) if plain else (read, meta["text"])
                if not b:
                    continue
                d = edit_distance(a, b)
                right, errors, length, n = right + (d == 0), errors + d, length + len(b), n + 1
                worst.add(Sample(Path(meta["file"]).name, d, d / len(b),
                                 lambda f=meta["file"], t=read: self.caption(load_image(f), t),
                                 f"'{read}' instead of '{meta['text']}'" if d else read, float(d == 0),
                                 panels=lambda f=meta["file"], t=read, g=meta["text"]: (load_image(f), g, t)))
        if not n:
            raise ValueError("no text to evaluate")
        return self.report({"word_acc": right / n, "CER": errors / length}, worst, n, out)

    @staticmethod
    def caption(image: np.ndarray, text: str) -> np.ndarray:
        f = max(1.0, 64 / image.shape[0], 160 / image.shape[1])
        image = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        out = cv2.copyMakeBorder(image, 0, 30, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(out, text.encode("ascii", "replace").decode(), (4, out.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (120, 240, 120), 1, cv2.LINE_AA)
        return out

    def read(self, model: nn.Module, image: np.ndarray, device: torch.device) -> tuple[str, float]:
        x = word_image(image, self.size, self.keep_ratio, pad=False)
        return ctc_decode(model(x[None].to(device)).float().cpu()[0], self.charset or "")

    def deploy(self, y: torch.Tensor) -> torch.Tensor:
        return y.softmax(-1)

    def onnx_meta(self, size: tuple[int, int]) -> dict[str, Any]:
        return {"input": {"color": "gray", "resize": "word" if self.keep_ratio else "stretch"},
                "charset": self.charset}

    def predict(self, model, image, device):  # noqa: ANN001
        if not self.charset:
            raise ValueError("the characters of the model are unknown: set charset in the recipe or give the weights")
        if not self.recipe.get("detector"):
            text, score = self.read(model, image, device)
            return Prediction({"text": text, "score": round(score, 4)}, self.caption(image, text),
                              [{"title": "texts", "columns": ["text", "score"], "rows": [[text, round(score, 4)]]}])
        self._detector = self._detector or TextDetector(self.recipe["detector"], device)
        boxes = self._detector(image)
        words = []
        out = image.copy()
        width = max(1, round(max(image.shape[:2]) / 700))
        for i in reading_order(boxes):
            text, score = self.read(model, cut_word(image, boxes[i]), device)
            if not text or score < self.conf:
                continue
            words.append({"text": text, "score": round(score, 4),
                          "polygon": [[round(float(v), 1) for v in p] for p in boxes[i]]})
            cv2.polylines(out, [np.round(boxes[i]).astype(np.int32)], True, (80, 220, 80), width, cv2.LINE_AA)
        for w in words:  # above all the boxes
            _label(out, w["text"], int(w["polygon"][0][0]), int(w["polygon"][0][1]), (80, 220, 80), 0.45 * width)
        return Prediction({"text": " ".join(w["text"] for w in words), "words": words}, out,
                          [{"title": "texts", "columns": ["text", "score"],
                            "rows": [[w["text"], w["score"]] for w in words[:200]]}])
