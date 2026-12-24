"""A comparison figure for a paper from ``pictures.json``: one row for each sample; the input, the ground truth and the
models as columns. Every cell of a row shows the same part of the picture at the same scale.

PNG has the resolution asked for. SVG and PDF hold the pictures with their own pixels and the text as text; a label that
the standard fonts of PDF cannot write (Chinese, for example) becomes a picture there.
"""

from __future__ import annotations

import base64
import io
import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import cv2
import numpy as np

from cvlib.analysis import AnalysisError
from cvlib.analysis.pictures import FILE
from cvlib.imageio import imread

FORMATS = ("png", "svg", "pdf")
MEDIA = {"png": "image/png", "svg": "image/svg+xml", "pdf": "application/pdf"}
MAX_PIXELS = 100_000_000
# the widths of Helvetica from the space to the tilde, in thousandths of the size
_WIDTHS = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, *[556] * 10, 278, 278, 584,
           584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778,
           722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556,
           556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334,
           584]
_FONTS = ("NotoSansCJK-Regular.ttc", "NotoSansTC-Regular.otf", "msjh.ttc", "PingFang.ttc", "Arial Unicode.ttf",
          "wqy-zenhei.ttc", "wqy-microhei.ttc", "DroidSansFallbackFull.ttf", "DejaVuSans.ttf", "arial.ttf")


@dataclass
class Options:
    rows: list[str] | None = None  # the samples in this order; None: all
    columns: list[int] | None = None  # positions of the models; None: all
    show_input: bool = True
    show_truth: bool = True
    labels: dict[str, str] = field(default_factory=dict)  # "input", "truth" or the position of a model -> its heading
    crop: list[float] | None = None  # x, y, width, height as shares of the picture
    crops: dict[str, list[float]] = field(default_factory=dict)  # sample -> its own crop
    values: bool = True  # the line below a model's picture
    names: bool = False  # the name of the sample below the first picture
    width: float = 6.9  # inches: the text width of a page with two columns
    dpi: int = 300
    gap: float = 3.0  # points between the cells
    font: float = 8.0  # points

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Options:
        unknown = set(d) - set(Options.__dataclass_fields__)
        if unknown:
            raise AnalysisError(f"unknown option '{sorted(unknown)[0]}' (use "
                                f"{', '.join(Options.__dataclass_fields__)})")
        o = Options(**{k: v for k, v in d.items() if v is not None})
        for name, kind, item in (("rows", list, str), ("columns", list, int), ("labels", dict, str),
                                 ("crops", dict, (list, tuple))):
            v = getattr(o, name)
            if v is not None and not (isinstance(v, kind) and all(
                    isinstance(x, item) for x in (v.values() if isinstance(v, dict) else v))):
                raise AnalysisError(f"{name} is not a {'mapping' if kind is dict else 'list'} as the figure needs it")
        for name, lo, hi in (("width", 1, 40), ("dpi", 30, 1200), ("gap", 0, 72), ("font", 3, 48)):
            v = getattr(o, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                raise AnalysisError(f"{name} must be {lo} to {hi}")
        for c in [o.crop, *o.crops.values()]:
            if c is not None and not _good_crop(c):
                raise AnalysisError("a crop is x, y, width and height as shares of the picture, for example "
                                    "[0.25, 0.25, 0.5, 0.5]")
        return o


def _good_crop(c: Any) -> bool:
    return (isinstance(c, (list, tuple)) and len(c) == 4 and all(isinstance(v, (int, float)) for v in c)
            and c[0] >= 0 and c[1] >= 0 and c[2] > 0 and c[3] > 0 and c[0] + c[2] <= 1.001 and c[1] + c[3] <= 1.001)


@dataclass
class _Image:
    x: float
    y: float
    w: float
    h: float
    pixels: np.ndarray  # BGR


@dataclass
class _Text:
    x: float  # the middle
    y: float  # the line it stands on
    text: str
    size: float
    room: float  # the width it has


def text_width(text: str, size: float) -> float:
    return size / 1000 * sum(_WIDTHS[ord(c) - 32] if 32 <= ord(c) < 127 else 1000 if ord(c) > 0x2E7F else 600
                             for c in text)


def _fit(text: str, size: float, room: float) -> str:
    text = " ".join(str(text).split())
    if text_width(text, size) <= room:
        return text
    while text and text_width(text + "...", size) > room:
        text = text[:-1]
    return text.rstrip() + "..." if text else ""


def _cut(img: np.ndarray, crop: list[float] | None) -> np.ndarray:
    if crop is None:
        return img
    h, w = img.shape[:2]
    x1, y1 = min(int(round(crop[0] * w)), w - 1), min(int(round(crop[1] * h)), h - 1)
    x2, y2 = max(x1 + 1, round((crop[0] + crop[2]) * w)), max(y1 + 1, round((crop[1] + crop[3]) * h))
    return img[y1:y2, x1:x2]


def layout(folder: Path, o: Options) -> tuple[float, float, list[_Image | _Text], list[str]]:
    """``(width, height, what is on it, remarks)`` in points."""
    try:
        data = json.loads((folder / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise AnalysisError(f"{folder} has no {FILE}: draw the pictures first") from None
    by_key = {r["key"]: r for r in data["rows"]}
    for k in o.rows or ():
        if k not in by_key:
            raise AnalysisError(f"there is no sample '{k}' (there are {', '.join(list(by_key)[:8])})")
    rows = [by_key[k] for k in o.rows] if o.rows else data["rows"]
    models = list(range(len(data["models"]))) if o.columns is None else o.columns
    if any(isinstance(m, bool) or not isinstance(m, int) or not 0 <= m < len(data["models"]) for m in models):
        raise AnalysisError(f"models are numbered 0 to {len(data['models']) - 1}")
    columns: list[tuple[str, str]] = []
    for key, on, label in (("input", o.show_input, "Input"), ("truth", o.show_truth, "Ground truth")):
        if on and any(r[key] for r in rows):
            columns.append((key, o.labels.get(key, label)))
    columns += [(str(m), o.labels.get(str(m), data["models"][m]["name"])) for m in models]
    if not columns:
        raise AnalysisError("there is no column to show")
    width = o.width * 72
    cell = (width - o.gap * (len(columns) - 1)) / len(columns)
    if cell < 8:
        raise AnalysisError("the figure is too narrow for its columns")
    at = [i * (cell + o.gap) for i in range(len(columns))]
    items: list[_Image | _Text] = [_Text(x + cell / 2, o.font, _fit(label, o.font, cell), o.font, cell)
                                   for x, (_, label) in zip(at, columns)]
    y, small, notes = o.font * 1.4, max(3.0, o.font * 0.8), []
    for r in rows:
        cells = [r[k] if k in ("input", "truth") else r["models"][int(k)] for k, _ in columns]
        read: list[np.ndarray | None] = []
        for c in cells:
            img = imread(str(folder / c["image"])) if c and c["image"] else None
            if c and c["image"] and img is None:
                raise AnalysisError(f"cannot read {folder / c['image']}")
            read.append(img)
        first = next((i for i in read if i is not None), None)
        crop = o.crops.get(r["key"], o.crop)
        shapes = []
        for n, img in enumerate(read):
            if img is None:
                continue
            assert first is not None
            same = abs(img.shape[0] / img.shape[1] / (first.shape[0] / first.shape[1]) - 1) < 0.02
            if crop and not same:
                notes.append(f"{r['key']}: {columns[n][1]} has another shape than the first picture and is not cropped")
            cut = _cut(img, crop if same else None)
            read[n] = cut
            shapes.append(cut.shape[0] / cut.shape[1])
        high = cell * min(max(shapes, default=0.0), 2.0) or o.font * 3
        lines, middle = False, y + high / 2 + o.font / 3
        for n, (x, c, img) in enumerate(zip(at, cells, read)):
            if img is not None:
                f = min(cell / img.shape[1], high / img.shape[0])
                w, h = img.shape[1] * f, img.shape[0] * f
                items.append(_Image(x + (cell - w) / 2, y + (high - h) / 2, w, h, img))
            below = ""
            if o.names and n == 0:
                below = r["key"]
            elif c and c["text"] and img is not None and o.values:
                below = c["text"]
            if c and c["text"] and img is None:
                items.append(_Text(x + cell / 2, middle, _fit(c["text"], o.font, cell), o.font, cell))
            elif not c:
                items.append(_Text(x + cell / 2, middle, "-", o.font, cell))
            if below:
                items.append(_Text(x + cell / 2, y + high + small * 1.05, _fit(below, small, cell), small, cell))
                lines = True
        y += high + (small * 1.5 if lines else 0) + o.gap
    return width, y - o.gap, items, list(dict.fromkeys(notes))


def render(folder: Path, kind: str, options: Options | None = None) -> tuple[bytes, list[str]]:
    """The file and remarks about it."""
    if kind not in FORMATS:
        raise AnalysisError(f"the formats are {', '.join(FORMATS)}")
    o = options or Options()
    w, h, items, notes = layout(folder, o)
    if kind == "png" and w * h * (o.dpi / 72) ** 2 > MAX_PIXELS:
        raise AnalysisError("this many rows at this resolution make a picture that is too large; lower the dpi, take "
                            "fewer samples, or export PDF")
    data = {"png": _png, "svg": _svg, "pdf": _pdf}[kind](w, h, items, o)
    if any(isinstance(i, _Text) and not _latin(i.text) for i in items) and kind != "svg" and _font(8, "字") is None:
        notes.append("this computer has no font for some of the letters; export SVG, or use other labels")
    return data, notes


# ---------------------------------------------------------------------------- the three formats
def _latin(text: str) -> bool:
    try:
        text.encode("cp1252")
    except UnicodeEncodeError:
        return False
    return True


def _font(size: float, text: str) -> Any:
    """A font that can write ``text``, or ``None``."""
    from PIL import ImageFont, features

    if text.isascii() and features.check("freetype2"):
        return ImageFont.load_default(size)
    for name in _FONTS:
        try:
            f = ImageFont.truetype(name, size)
        except OSError:
            continue
        missing = bytes(f.getmask("\U0010fffd"))
        if all(bytes(f.getmask(c)) != missing for c in set(text) if not c.isspace()):
            return f
    return None


def _draw(text: str, size: float) -> np.ndarray:
    """Black on white, ``size`` pixels high letters; the line they stand on is 0.3 ``size`` above the lower edge."""
    from PIL import Image, ImageDraw, ImageFont

    font = _font(size, text) or ImageFont.load_default(size)
    w = max(1, int(np.ceil(font.getlength(text))) + 2)
    img = Image.new("L", (w, max(1, round(size * 1.4))), 255)
    ImageDraw.Draw(img).text((w / 2, round(size * 1.1)), text, fill=0, font=font, anchor="ms")
    return np.asarray(img)


def _png(w: float, h: float, items: list[_Image | _Text], o: Options) -> bytes:
    from PIL import Image

    f = o.dpi / 72
    page = np.full((max(1, round(h * f)), max(1, round(w * f)), 3), 255, np.uint8)
    for i in items:
        if isinstance(i, _Image):
            tw, th = max(1, round(i.w * f)), max(1, round(i.h * f))
            img = cv2.resize(i.pixels, (tw, th), interpolation=cv2.INTER_AREA if tw < i.pixels.shape[1]
                             else cv2.INTER_CUBIC)
            x, y = round(i.x * f), round(i.y * f)
        elif i.text:
            g = _draw(i.text, i.size * f)
            if g.shape[1] > i.room * f:  # the letters are a little wider than counted
                g = cv2.resize(g, (max(1, int(i.room * f)), g.shape[0]), interpolation=cv2.INTER_AREA)
            img = np.repeat(g[..., None], 3, 2)
            x, y = round(i.x * f - g.shape[1] / 2), round((i.y - i.size * 1.1) * f)
        else:
            continue
        x, y = max(0, x), max(0, y)
        room = page[y:y + img.shape[0], x:x + img.shape[1]]
        img = img[:room.shape[0], :room.shape[1]]
        room[:] = img if isinstance(i, _Image) else np.minimum(room, img)  # letters may touch a picture
    out = io.BytesIO()
    Image.fromarray(page[..., ::-1]).save(out, "PNG", dpi=(o.dpi, o.dpi))
    return out.getvalue()


def _svg(w: float, h: float, items: list[_Image | _Text], o: Options) -> bytes:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2f}pt" height="{h:.2f}pt" '
           f'viewBox="0 0 {w:.2f} {h:.2f}">', f'<rect width="{w:.2f}" height="{h:.2f}" fill="#fff"/>']
    for i in items:
        if isinstance(i, _Image):
            ok, png = cv2.imencode(".png", i.pixels)
            if not ok:
                raise AnalysisError("a picture cannot be written")
            out.append(f'<image x="{i.x:.2f}" y="{i.y:.2f}" width="{i.w:.2f}" height="{i.h:.2f}" '
                       f'preserveAspectRatio="none" href="data:image/png;base64,{base64.b64encode(png).decode()}"/>')
        elif i.text:
            out.append(f'<text x="{i.x:.2f}" y="{i.y:.2f}" font-size="{i.size:g}" text-anchor="middle" '
                       f'font-family="Helvetica, Arial, sans-serif">{escape(_plain(i.text))}</text>')
    return "\n".join([*out, "</svg>", ""]).encode()


def _plain(text: str) -> str:
    return "".join(c for c in text if c.isprintable())


def _pdf(w: float, h: float, items: list[_Image | _Text], o: Options) -> bytes:
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    def picture(rgb: np.ndarray) -> int:
        gray = rgb.ndim == 2
        data = zlib.compress(np.ascontiguousarray(rgb).tobytes(), 6)
        return add(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /%s /BitsPerComponent 8 "
                   b"/Filter /FlateDecode /Length %d >>\nstream\n" % (rgb.shape[1], rgb.shape[0], b"DeviceGray" if gray
                                                                      else b"DeviceRGB", len(data))
                   + data + b"\nendstream")

    page, names = [], []
    for i in items:
        if isinstance(i, _Text) and not i.text:
            continue
        if isinstance(i, _Text) and _latin(i.text):
            x = i.x - text_width(i.text, i.size) / 2
            text = _plain(i.text).encode("cp1252", "replace")
            for a in (b"\\", b"(", b")"):
                text = text.replace(a, b"\\" + a)
            page.append(b"BT /F1 %.2f Tf %.2f %.2f Td (" % (i.size, x, h - i.y) + text + b") Tj ET")
            continue
        if isinstance(i, _Text):
            f = 300 / 72
            g = _draw(i.text, i.size * f)
            tw = min(g.shape[1] / f, i.room)
            box = (tw, g.shape[0] / f, i.x - tw / 2, h - (i.y - i.size * 1.1) - g.shape[0] / f)
            n = picture(g)
        else:
            box = (i.w, i.h, i.x, h - i.y - i.h)
            n = picture(i.pixels[..., ::-1])
        names.append(b"/I%d %d 0 R" % (n, n))
        page.append(b"q %.3f 0 0 %.3f %.3f %.3f cm /I%d Do Q" % (*box, n))
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    body = zlib.compress(b"\n".join(page), 6)
    content = add(b"<< /Filter /FlateDecode /Length %d >>\nstream\n" % len(body) + body + b"\nendstream")
    n = len(objects)
    add(b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.2f %.2f] /Contents %d 0 R /Resources << /Font "
        b"<< /F1 %d 0 R >> /XObject << %s >> >> >>" % (n + 2, w, h, content, font, b" ".join(names)))
    add(b"<< /Type /Pages /Kids [%d 0 R] /Count 1 >>" % (n + 1))
    add(b"<< /Type /Catalog /Pages %d 0 R >>" % (n + 2))
    out, at = bytearray(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n"), []
    for k, o_ in enumerate(objects, 1):
        at.append(len(out))
        out += b"%d 0 obj\n" % k + o_ + b"\nendobj\n"
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % a for a in at)
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, len(objects), start)
    return bytes(out)
