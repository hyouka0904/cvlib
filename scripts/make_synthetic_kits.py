"""Tiny synthetic datasets for the CPU smoke runs of the task kits (docs/en/features/task-kits.md).

    python scripts/make_synthetic_kits.py OUT_DIR [--only anomaly ...]

Each dataset goes to ``OUT_DIR/synthetic_<name>``. They show that a task runs from data to report; a score on them says
nothing about real images.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from cvlib.imageio import imwrite

MAKERS: dict[str, Callable[[Path, float, int], None]] = {}


def maker(fn: Callable[[Path, float, int], None]) -> Callable[[Path, float, int], None]:
    MAKERS[fn.__name__] = fn
    return fn


def count(n: int, scale: float) -> int:
    return max(2, round(n * scale))


@maker
def anomaly(out: Path, scale: float, seed: int) -> None:
    """MVTec layout: striped tiles; the defects are dark spots and scratches, with masks."""
    rng = np.random.default_rng(seed)

    def tile() -> np.ndarray:
        x = np.arange(128) + rng.uniform(0, 16)
        img = np.repeat((150 + 40 * np.sin(x * np.pi / 8))[None], 128, 0)[..., None] * np.array([0.8, 0.9, 1.0])
        return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)

    for d in ("train/good", "test/good", "test/spot", "test/scratch", "ground_truth/spot", "ground_truth/scratch"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for i in range(count(16, scale)):
        imwrite(out / f"train/good/{i:03d}.png", tile())
    for i in range(count(6, scale)):
        imwrite(out / f"test/good/{i:03d}.png", tile())
        for kind in ("spot", "scratch"):
            img, mask = tile(), np.zeros((128, 128), np.uint8)
            a = rng.integers(24, 104, 2)
            if kind == "spot":
                cv2.circle(mask, tuple(int(v) for v in a), int(rng.integers(7, 13)), 255, -1)
            else:
                b = a + rng.integers(-24, 25, 2) + 8
                cv2.line(mask, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, 4)
            img[mask > 0] = (30, 40, 60)
            imwrite(out / f"test/{kind}/{i:03d}.png", img)
            imwrite(out / f"ground_truth/{kind}/{i:03d}_mask.png", mask)


def texture(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    small = rng.integers(0, 256, (h // 8, w // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


@maker
def depth(out: Path, scale: float, seed: int) -> None:
    """Boxes in front of a sloping floor; what is nearer is brighter. Depth in millimetres, 0 where unknown."""
    rng = np.random.default_rng(seed)
    for split, n in (("train", count(8, scale)), ("val", count(4, scale))):
        for d in ("images", "depth"):
            (out / split / d).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            z = np.repeat(np.linspace(6, 2, 128)[:, None], 160, 1)
            for _ in range(3):
                x, y, s = int(rng.integers(0, 120)), int(rng.integers(0, 90)), int(rng.integers(20, 50))
                z[y:y + s, x:x + s] = np.minimum(z[y:y + s, x:x + s], rng.uniform(1, 3))
            img = np.clip(300 / z[..., None] * (0.7 + texture(rng, 128, 160) / 850), 0, 255).astype(np.uint8)
            z[:6] = 0
            imwrite(out / split / "images" / f"{i:03d}.png", img)
            imwrite(out / split / "depth" / f"{i:03d}.png", (z * 1000).astype(np.uint16))


@maker
def flow(out: Path, scale: float, seed: int) -> None:
    """FlyingChairs layout: a textured background and a textured square that move by different whole pixels."""
    from cvlib.kits.flow import write_flo

    rng = np.random.default_rng(seed)
    for split, n in (("train", count(8, scale)), ("val", count(4, scale))):
        (out / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            back, front = texture(rng, 176, 208), texture(rng, 48, 48)
            (du, dv), (u, v) = rng.integers(-5, 6, 2), rng.integers(-8, 9, 2)
            x, y = rng.integers(30, 80, 2)
            a, b = back[8:152, 8:184].copy(), back[8 - dv:152 - dv, 8 - du:184 - du].copy()
            motion = np.empty((144, 176, 2), np.float32)
            motion[:] = du, dv
            a[y:y + 48, x:x + 48], motion[y:y + 48, x:x + 48] = front, (u, v)
            b[y + v:y + v + 48, x + u:x + u + 48] = front
            imwrite(out / split / f"{i:05d}_img1.png", a)
            imwrite(out / split / f"{i:05d}_img2.png", b)
            write_flo(out / split / f"{i:05d}_flow.flo", motion)


@maker
def video(out: Path, scale: float, seed: int) -> None:
    """Folders per class; the class is the direction in which a square moves."""
    from cvlib.viz import video_writer

    rng = np.random.default_rng(seed)
    for split, n in (("train", count(6, scale)), ("val", count(3, scale))):
        for name, (dx, dy) in {"down": (0, 3), "left": (-3, 0), "right": (3, 0)}.items():
            (out / split / name).mkdir(parents=True, exist_ok=True)
            for i in range(n):
                back, x, y = texture(rng, 64, 80) // 4, 40 - 10 * dx, 32 - 9 * dy
                w = video_writer(out / split / name / f"{i:02d}.mp4", 10.0, (80, 64))
                for t in range(20):
                    im = back.copy()
                    cx, cy = int(x + dx * t), int(y + dy * t)
                    cv2.rectangle(im, (cx - 8, cy - 8), (cx + 8, cy + 8), (60, 220, 250), -1)
                    w.write(im)
                w.release()


@maker
def interaction(out: Path, scale: float, seed: int) -> None:
    """Action snapshot with two kites that approach or part, and one far away that carries no class of a pair."""
    import json

    from cvlib.data.action import dataset_json, write_tracks
    from cvlib.data.keypoints import Skeleton
    from cvlib.data.synthetic_kpt import category, kite_points

    rng = np.random.default_rng(seed)
    names = ["approach", "part"]
    for split, n in (("train", count(16, scale)), ("val", count(6, scale))):
        sources, segments = [], []
        for i in range(n):
            c, y = i % 2, float(rng.uniform(70, 120))
            tracks = {}
            for tid in (1, 2, 3):
                s: dict = {k: [] for k in ("frames", "time", "state", "track_box", "box", "score", "keypoints",
                                           "skip_reason")}
                for f in range(30):
                    t = f / 29
                    gap = 90 * (1 - t if c == 0 else t) + 15
                    x = {1: 160 - gap, 2: 160 + gap, 3: 600}[tid] + rng.normal(0, 0.5)
                    pts = np.asarray(kite_points(x, y, 20, 0.0), float)[:, :2] + rng.normal(0, 0.5, (5, 2))
                    x0, y0, x1, y1 = (float(v) for v in (*pts.min(0), *pts.max(0)))
                    for k, v in (("frames", f), ("time", f / 10), ("state", "tracked"),
                                 ("track_box", [x0, y0, x1, y1]), ("box", [x0, y0, x1 - x0, y1 - y0]),
                                 ("score", 0.9), ("keypoints", [[float(a), float(b), 0.9] for a, b in pts]),
                                 ("skip_reason", None)):
                        s[k].append(v)
                tracks[tid] = {"track_id": tid, "class": 0, "name": "kite", **s}
                segments.append({"id": len(segments) + 1, "source": i + 1, "track_id": tid, "start_frame": 0,
                                 "end_frame": 29, "category_id": (c if tid < 3 else 1 - c) + 1})
            rel = f"poses/{split}-{i:03d}.json"
            write_tracks(out / rel, tracks)
            sources.append({"id": i + 1, "video": f"{split}-{i:03d}.mp4", "sequence": f"{split}-{i:03d}", "job": None,
                            "node": None, "group": f"{split}-{i}", "fps": 10.0, "frames": 30, "step": 1, "poses": rel})
        cats = [{"id": i + 1, "name": v} for i, v in enumerate(names)]
        data = dataset_json(Skeleton.from_category(category()).to_dict(), cats, sources, segments, "synthetic pairs")
        (out / f"{split}.json").write_text(json.dumps(data), encoding="utf-8")


@maker
def rotated(out: Path, scale: float, seed: int) -> None:
    """COCO JSON with ``obb``: long bars and squat blocks at any angle."""
    import json

    from cvlib.ops.rotated import corners, rotated_iou

    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for split, n in (("train", count(24, scale)), ("val", count(8, scale))):
        images, anns = [], []
        for i in range(n):
            img, boxes = texture(rng, 128, 160) // 3, np.zeros((0, 5))
            for _ in range(8):
                c = int(rng.integers(2))
                w, h = ((rng.uniform(40, 60), rng.uniform(9, 13)), (rng.uniform(24, 30), rng.uniform(17, 21)))[c]
                b = np.array([[rng.uniform(30, 130), rng.uniform(30, 98), w, h, rng.uniform(-np.pi / 2, np.pi / 2)]])
                if len(boxes) == 4 or rotated_iou(b, boxes).any():
                    continue
                boxes = np.concatenate([boxes, b])
                p = corners(b)[0]
                cv2.fillPoly(img, [np.round(p).astype(np.int32)], ((60, 200, 250), (240, 140, 60))[c])
                x0, y0, x1, y1 = (float(v) for v in (*p.min(0), *p.max(0)))
                anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": c + 1, "iscrowd": 0,
                             "bbox": [x0, y0, x1 - x0, y1 - y0], "area": float(w * h),
                             "obb": [*(float(v) for v in b[0, :4]), float(np.rad2deg(b[0, 4]))]})
            name = f"{split}_{i:03d}.png"
            imwrite(out / "images" / name, img)
            images.append({"id": i + 1, "file_name": name, "width": 160, "height": 128})
        (out / f"{split}.json").write_text(json.dumps(
            {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "bar"},
                                                                   {"id": 2, "name": "block"}]}), encoding="utf-8")


@maker
def panoptic(out: Path, scale: float, seed: int) -> None:
    """COCO panoptic format: discs and squares (things) before sky and ground (stuff), and one crowd region."""
    import json

    rng = np.random.default_rng(seed)
    for d in ("images", "panoptic"):
        (out / d).mkdir(parents=True, exist_ok=True)
    cats = [{"id": 1, "name": "disc", "isthing": 1, "color": [220, 60, 60]},
            {"id": 3, "name": "square", "isthing": 1, "color": [60, 180, 75]},
            {"id": 7, "name": "sky", "isthing": 0, "color": [70, 130, 180]},
            {"id": 9, "name": "ground", "isthing": 0, "color": [150, 110, 60]}]
    for split, n in (("train", count(24, scale)), ("val", count(6, scale))):
        images, anns = [], []
        for i in range(n):
            img, ids = texture(rng, 96, 128) // 6, np.zeros((96, 128), np.int64)
            y = int(rng.integers(35, 60))
            img[:y] += np.uint8((150, 90, 30))
            img[y:] += np.uint8((20, 70, 110))
            ids[:y], ids[y:] = 1007, 2009
            segs = [{"id": 1007, "category_id": 7, "iscrowd": 0}, {"id": 2009, "category_id": 9, "iscrowd": 0}]
            for k in range(3):
                c = int(rng.integers(2))
                x, v, r = (int(rng.integers(a, b)) for a, b in ((18 + 34 * k, 28 + 34 * k), (20, 76), (9, 14)))
                m = np.zeros((96, 128), np.uint8)
                if c:
                    cv2.rectangle(m, (x - r, v - r), (x + r, v + r), 1, -1)
                else:
                    cv2.circle(m, (x, v), r, 1, -1)
                img[m > 0] = ((60, 60, 230), (70, 230, 90))[c]
                sid = 70000 * (k + 1) + i  # needs all three colour channels
                ids[m > 0] = sid
                segs.append({"id": sid, "category_id": (1, 3)[c], "iscrowd": int(i == 0 and k == 2)})
            name = f"{split}_{i:03d}"
            imwrite(out / "images" / f"{name}.jpg", img)
            rgb = np.stack([ids % 256, ids // 256 % 256, ids // 65536], 2).astype(np.uint8)
            imwrite(out / "panoptic" / f"{name}.png", rgb[..., ::-1])
            for s in segs:
                s["area"] = int((ids == s["id"]).sum())
            images.append({"id": i + 1, "file_name": f"{name}.jpg", "width": 128, "height": 96})
            anns.append({"image_id": i + 1, "file_name": f"{name}.png", "segments_info": segs})
        (out / f"{split}.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}),
                                           encoding="utf-8")


@maker
def multitask(out: Path, scale: float, seed: int) -> None:
    """A segmentation dataset with depth: boxes of two colours before a sloping floor; near is bright."""
    import json

    rng = np.random.default_rng(seed)
    for d in ("images", "masks", "depth"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for split, n in (("train", count(16, scale)), ("val", count(4, scale))):
        images = []
        for i in range(n):
            z, mask = np.repeat(np.linspace(6, 2, 128)[:, None], 160, 1), np.ones((128, 160), np.uint8)
            color = np.ones((128, 160, 3)) * (0.5, 0.5, 0.5)
            for _ in range(3):
                x, y, s, c = (int(rng.integers(a, b)) for a, b in ((0, 120), (0, 90), (20, 50), (2, 4)))
                d = rng.uniform(1, 3)
                near = z[y:y + s, x:x + s] > d
                for a, v in ((z, d), (mask, c), (color, ((0.2, 0.3, 1.0), (1.0, 0.5, 0.2))[c - 2])):
                    a[y:y + s, x:x + s][near] = v
            img = np.clip(420 / z[..., None] * color * (0.8 + texture(rng, 128, 160) / 1275), 0, 255).astype(np.uint8)
            z[:6], mask[:6] = 0, 0
            name = f"{split}_{i:03d}"
            imwrite(out / "images" / f"{name}.png", img)
            imwrite(out / "masks" / f"{name}.png", mask)
            if i != 1:  # one image without a depth map
                (out / "depth/images").mkdir(exist_ok=True)
                imwrite(out / "depth/images" / f"{name}.png", (z * 1000).astype(np.uint16))
            images.append({"id": i + 1, "file_name": f"images/{name}.png", "width": 160, "height": 128,
                           "mask_file": f"masks/{name}.png"})
        (out / f"{split}.json").write_text(json.dumps({
            "task": "semantic_seg", "ignore_value": 0, "images": images,
            "categories": [{"id": 1, "name": "floor"}, {"id": 2, "name": "red box"}, {"id": 3, "name": "blue box"}]}),
            encoding="utf-8")


@maker
def vos(out: Path, scale: float, seed: int) -> None:
    """DAVIS layout: a disc and a square cross a textured background; their masks have the numbers 1 and 2."""
    from PIL import Image

    from cvlib.viz import video_writer

    rng = np.random.default_rng(seed)
    for split, n in (("train", count(8, scale)), ("val", count(3, scale))):
        names = [f"{split}{i:02d}" for i in range(n)]
        (out / f"{split}.txt").parent.mkdir(parents=True, exist_ok=True)
        (out / f"{split}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        for name in names:
            for d in ("images", "masks"):
                (out / d / name).mkdir(parents=True, exist_ok=True)
            back = texture(rng, 96, 128) // 4
            y, v = rng.uniform(20, 76, 2), rng.uniform(-2, 2, 2)
            w = video_writer(out / f"{name}.mp4", 10.0, (128, 96))
            for t in range(10):
                m = np.zeros((96, 128), np.uint8)
                cv2.circle(m, (24 + 8 * t, int(y[0] + v[0] * t)), 13, 1, -1)
                x, u = 104 - 8 * t, int(y[1] + v[1] * t)
                cv2.rectangle(m, (x - 11, u - 11), (x + 11, u + 11), 2, -1)
                img = back.copy()
                img[m == 1], img[m == 2] = (60, 90, 240), (240, 200, 60)
                imwrite(out / "images" / name / f"{t:05d}.jpg", img)
                p = Image.fromarray(m, mode="P")  # DAVIS masks have a palette
                p.putpalette([0, 0, 0, 128, 0, 0, 0, 128, 0])
                p.save(out / "masks" / name / f"{t:05d}.png")
                w.write(img)
            w.release()


@maker
def pose3d(out: Path, scale: float, seed: int) -> None:
    """Stick figures of people who stand or bend, seen by a camera with a focal length of 1145 pixels."""
    from cvlib.kits.pose3d import H36M, H36M_EDGES, H36M_FLIP

    rng = np.random.default_rng(seed)
    # bone from the parent keypoint, in millimetres (x right, y down, z away)
    bone = np.zeros((17, 3))
    bone[[1, 4]] = [[-130, 0, 0], [130, 0, 0]]
    bone[[2, 3, 5, 6]] = [0, 440, 0]
    bone[[7, 8, 9, 10]] = [[0, -230, 0], [0, -250, 0], [0, -110, -60], [0, -120, 50]]
    bone[[11, 14]] = [[150, 20, 0], [-150, 20, 0]]
    bone[[12, 13, 15, 16]] = [0, 265, 0]

    def turn(a: float, axis: int) -> np.ndarray:
        c, s, m = np.cos(a), np.sin(a), np.eye(3)
        i, j = [k for k in range(3) if k != axis]
        m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
        return m

    out.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", count(2000, scale)), ("val", count(200, scale))):
        p3, action = np.zeros((n, 17, 3)), rng.integers(0, 2, n)
        for i in range(n):
            whole = turn(rng.uniform(-np.pi, np.pi), 1)
            rot = {0: whole @ turn(action[i] * rng.uniform(0.5, 1.0), 0)}
            for a, b in H36M_EDGES:
                bend = rng.normal(0, 0.35, 2) if b in (2, 3, 5, 6, 12, 13, 15, 16) else (0, 0)
                rot[b] = (whole if b in (1, 4) else rot[a]) @ turn(bend[0], 0) @ turn(bend[1], 2)
                p3[i, b] = p3[i, a] + rot[b] @ bone[b]
        p3 += np.stack([rng.uniform(-600, 600, n), rng.uniform(-200, 200, n), rng.uniform(4000, 5500, n)], 1)[:, None]
        np.savez(out / f"{split}.npz", pose2d=(p3[..., :2] / p3[..., 2:] * 1145 + 500).astype(np.float32),
                 pose3d=p3.astype(np.float32), size=np.full((n, 2), 1000, np.float32), action=action,
                 actions=np.asarray(["stand", "bend"]), keypoints=np.asarray(H36M), edges=np.asarray(H36M_EDGES),
                 flip_pairs=np.asarray(H36M_FLIP))


def write_word(rng: np.random.Generator, text: str) -> np.ndarray:
    """A word in one of OpenCV's fonts, dark on bright, cut close."""
    font = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX][int(rng.integers(3))]
    size, thick = float(rng.uniform(0.9, 1.3)), int(rng.integers(1, 3))
    (w, h), base = cv2.getTextSize(text, font, size, thick)
    img = np.full((h + base + 10, w + 12, 3), rng.integers(170, 256, 3), np.uint8)
    cv2.putText(img, text, (6, h + 4), font, size, tuple(int(v) for v in rng.integers(0, 90, 3)), thick, cv2.LINE_AA)
    return np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)


@maker
def ocr(out: Path, scale: float, seed: int) -> None:
    """Pictures of words of three to six characters, and their texts."""
    rng = np.random.default_rng(seed)
    (out / "words").mkdir(parents=True, exist_ok=True)
    for split, n in (("train", count(480, scale)), ("val", count(24, scale))):
        rows = []
        for i in range(n):
            text = "".join(rng.choice(list("acehnorstu27"), int(rng.integers(3, 7))))
            imwrite(out / "words" / f"{split}_{i:04d}.png", write_word(rng, text))
            rows.append(f"words/{split}_{i:04d}.png\t{text}\n")
        (out / f"{split}.txt").write_text("".join(rows), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", nargs="+", choices=list(MAKERS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the number of samples")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for name in args.only or MAKERS:
        MAKERS[name](args.out / f"synthetic_{name}", args.scale, args.seed)
        print(f"wrote {args.out / f'synthetic_{name}'}")


if __name__ == "__main__":
    main()
