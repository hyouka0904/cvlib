"""3-D files: point clouds, meshes and Gaussian splats in PLY, OBJ and GLB. Read here once for the scores and the
viewer."""

from __future__ import annotations

import base64
import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cvlib.scene import SceneError

ENDS = (".ply", ".obj", ".glb", ".gltf")
C0 = 0.28209479177387814  # the constant spherical harmonic


@dataclass
class Shape:
    """``faces`` ``None``: a point cloud. ``splats``: scales, rotations (w, x, y, z) and opacities of Gaussians."""

    vertices: np.ndarray
    faces: np.ndarray | None = None
    colors: np.ndarray | None = None
    normals: np.ndarray | None = None
    splats: dict[str, np.ndarray] | None = None
    note: str = ""

    @property
    def kind(self) -> str:
        if self.splats is not None:
            return "splats"
        return "mesh" if self.faces is not None and len(self.faces) else "points"


def load_shape(path: str | Path) -> Shape:
    path = Path(path)
    if not path.is_file():
        raise SceneError(f"{path} does not exist")
    reader = {".ply": read_ply, ".obj": read_obj, ".glb": read_gltf, ".gltf": read_gltf}.get(path.suffix.lower())
    if reader is None:
        raise SceneError(f"{path.name}: 3-D files are {', '.join(ENDS)}")
    try:
        s = reader(path)
    except SceneError:
        raise
    except OSError as e:
        raise SceneError(f"{path.name} cannot be read: {e.strerror or e}") from None
    except MemoryError:
        raise SceneError(f"{path.name} does not fit into the memory") from None
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, struct.error, OverflowError) as e:
        raise SceneError(f"{path.name} cannot be read; the file is damaged ({e or type(e).__name__})") from None
    if not len(s.vertices):
        raise SceneError(f"{path.name} holds no points")
    if not np.isfinite(s.vertices).all():
        raise SceneError(f"{path.name} has points whose place is no number")
    if s.faces is not None and len(s.faces) and (s.faces.min() < 0 or s.faces.max() >= len(s.vertices)):
        raise SceneError(f"{path.name} has faces with points that do not exist")
    return s


# ---------------------------------------------------------------------------- PLY
_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2",
          "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
          "double": "f8", "float64": "f8"}


def _ply(path: Path) -> dict[str, dict[str, Any]]:
    data = path.read_bytes()
    end = re.search(rb"end_header\r?\n", data[:1 << 20])
    if not data.startswith(b"ply") or not end:
        raise SceneError(f"{path.name} is no PLY file")
    kind, elements = "", []
    for line in data[: end.start()].decode("latin-1").splitlines():
        w = line.split()
        if w[:1] == ["format"]:
            kind = w[1]
        elif w[:1] == ["element"]:
            elements.append((w[1], max(int(w[2]), 0), []))
        elif w[:1] == ["property"]:
            types = [w[2], w[3]] if w[1] == "list" else [w[1]]
            if any(t not in _TYPES for t in types):
                raise SceneError(f"{path.name}: unknown type in '{line.strip()}'")
            elements[-1][2].append((w[-1], *types))
    at, out = end.end(), {}
    if kind == "ascii":
        words = data[at:].split()
        n = 0
        for name, count, props in elements:
            if all(len(p) == 2 for p in props):
                if n + count * len(props) > len(words):
                    raise SceneError(f"{path.name}: the file ends too early")
                block = np.array(words[n:n + count * len(props)], np.float64).reshape(count, len(props))
                n += count * len(props)
                out[name] = {p[0]: block[:, i].astype(_TYPES[p[1]]) for i, p in enumerate(props)}
                continue
            rows: dict[str, list] = {p[0]: [] for p in props}
            for _ in range(count):
                for p in props:
                    if len(p) == 2:
                        rows[p[0]].append(float(words[n]))
                        n += 1
                    else:
                        m = int(words[n])
                        rows[p[0]].append(np.array(words[n + 1:n + 1 + m], np.float64).astype(np.int64))
                        n += 1 + m
            out[name] = rows
        return out
    if kind not in ("binary_little_endian", "binary_big_endian"):
        raise SceneError(f"{path.name}: unknown PLY format '{kind}'")
    e = "<" if kind == "binary_little_endian" else ">"
    for name, count, props in elements:
        if all(len(p) == 2 for p in props):
            dt = np.dtype([(p[0], e + _TYPES[p[1]]) for p in props])
            if at + count * dt.itemsize > len(data):
                raise SceneError(f"{path.name}: the file ends too early")
            block = np.frombuffer(data, dt, count, at)
            at += count * dt.itemsize
            out[name] = {p[0]: block[p[0]].astype(_TYPES[p[1]]) for p in props}
            continue
        # a list: usually every face has three corners, which reads at once
        lists = [p for p in props if len(p) == 3]
        if count and len(lists) == 1:
            sizes = []
            pos = at
            for p in props:
                if len(p) == 3:
                    m = int(np.frombuffer(data, e + _TYPES[p[1]], 1, pos)[0])
                    sizes.append((p[0] + "#", e + _TYPES[p[1]]))
                    sizes.append((p[0], e + _TYPES[p[2]], (m,)))
                    break
                sizes.append((p[0], e + _TYPES[p[1]]))
                pos += np.dtype(_TYPES[p[1]]).itemsize
            sizes += [(p[0], e + _TYPES[p[1]]) for p in props[props.index(lists[0]) + 1:]]
            dt = np.dtype(sizes)
            if 0 <= m < 1000 and at + count * dt.itemsize <= len(data):
                block = np.frombuffer(data, dt, count, at)
                if (block[lists[0][0] + "#"] == m).all():
                    at += count * dt.itemsize
                    out[name] = {p[0]: block[p[0]] for p in props}
                    continue
        rows = {p[0]: [] for p in props}
        for _ in range(count):
            for p in props:
                dt = np.dtype(e + _TYPES[p[1]])
                v = np.frombuffer(data, dt, 1, at)[0]
                at += dt.itemsize
                if len(p) == 3:
                    dt = np.dtype(e + _TYPES[p[2]])
                    rows[p[0]].append(np.frombuffer(data, dt, int(v), at))
                    at += int(v) * dt.itemsize
                else:
                    rows[p[0]].append(v)
        out[name] = rows
    return out


def triangles(faces: Any) -> np.ndarray:
    """Polygons as fans of triangles."""
    if isinstance(faces, np.ndarray) and faces.ndim == 2:
        f = faces.astype(np.int64)
        n = f.shape[1]
        if n < 3:
            return np.zeros((0, 3), np.int64)
        return f if n == 3 else np.concatenate([f[:, [0, i, i + 1]] for i in range(1, n - 1)])
    out = [(int(f[0]), int(f[i]), int(f[i + 1])) for f in faces for i in range(1, len(f) - 1)]
    return np.array(out, np.int64).reshape(-1, 3)


def read_ply(path: Path) -> Shape:
    parts = _ply(path)
    v = parts.get("vertex")
    if not v or not {"x", "y", "z"} <= set(v):
        raise SceneError(f"{path.name} has no points with x, y and z")
    v = {k: np.asarray(a) if not isinstance(a, list) or not a or np.ndim(a[0]) == 0 else a for k, a in v.items()}

    def pick(*names: str) -> np.ndarray | None:
        return np.stack([np.asarray(v[n], np.float64) for n in names], 1) if set(names) <= set(v) else None

    xyz = pick("x", "y", "z")
    normals = pick("nx", "ny", "nz")
    if {"scale_0", "scale_1", "opacity", *(f"rot_{i}" for i in range(4)), *(f"f_dc_{i}" for i in range(3))} <= set(v):
        dc = pick("f_dc_0", "f_dc_1", "f_dc_2")
        scales = pick(*[f"scale_{i}" for i in range(3 if "scale_2" in v else 2)])
        if scales.shape[1] == 2:  # flat splats (2-D Gaussian Splatting)
            scales = np.concatenate([scales, np.full((len(scales), 1), -20.0)], 1)
        rot = pick("rot_0", "rot_1", "rot_2", "rot_3")
        with np.errstate(over="ignore"):
            splats = {"scales": np.exp(scales),
                      "rotations": rot / np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-12),
                      "opacity": 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))}
        keep = np.isfinite(np.concatenate([xyz, splats["scales"], dc, rot, splats["opacity"][:, None]], 1)).all(1)
        note = "" if keep.all() else f"{int((~keep).sum())} splats without numbers were left out"
        return Shape(xyz[keep], colors=np.clip((0.5 + C0 * dc[keep]) * 255 + 0.5, 0, 255).astype(np.uint8),
                     splats={k: a[keep] for k, a in splats.items()}, note=note)
    colors = None
    for names in (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if set(names) <= set(v):
            c = pick(*names)
            floats = np.asarray(v[names[0]]).dtype.kind == "f" and c.max(initial=0) <= 1
            colors = np.clip(c * (255 if floats else 1) + (0.5 if floats else 0), 0, 255).astype(np.uint8)
            break
    f = parts.get("face") or {}
    rows = f.get("vertex_indices", f.get("vertex_index"))
    faces = triangles(rows) if rows is not None and len(rows) else None
    return Shape(xyz, faces, colors, normals)


def write_ply(path: Path, s: Shape) -> None:
    cols = [(n, "<f4", s.vertices[:, i]) for i, n in enumerate("xyz")]
    if s.normals is not None:
        cols += [(n, "<f4", s.normals[:, i]) for i, n in enumerate(("nx", "ny", "nz"))]
    if s.colors is not None:
        cols += [(n, "u1", s.colors[:, i]) for i, n in enumerate(("red", "green", "blue"))]
    v = np.zeros(len(s.vertices), [(n, t) for n, t, _ in cols])
    for n, _, a in cols:
        v[n] = a
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(v)}",
            *(f"property {'uchar' if t == 'u1' else 'float'} {n}" for n, t, _ in cols)]
    tail = b""
    if s.faces is not None:
        f = np.zeros(len(s.faces), [("n", "u1"), ("v", "<i4", 3)])
        f["n"], f["v"] = 3, s.faces
        head += [f"element face {len(f)}", "property list uchar int vertex_indices"]
        tail = f.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join([*head, "end_header"]) + "\n").encode() + v.tobytes() + tail)


# ---------------------------------------------------------------------------- OBJ
def _materials(path: Path) -> dict[str, tuple[int, int, int]]:
    out, name = {}, ""
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            w = line.split()
            if w[:1] == ["newmtl"]:
                name = line.split(None, 1)[1].strip()
            elif w[:1] == ["Kd"] and len(w) >= 4:
                out[name] = tuple(int(np.clip(float(x) * 255 + 0.5, 0, 255)) for x in w[1:4])
    except (OSError, ValueError, IndexError):
        pass
    return out  # type: ignore[return-value]


def read_obj(path: Path) -> Shape:
    xyz, rgb, faces, paint = [], [], [], []
    colors: dict[str, tuple[int, int, int]] = {}
    now, textured = None, False
    for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        w = line.split()
        if not w:
            continue
        try:
            if w[0] == "v":
                xyz.append([float(x) for x in w[1:4]])
                if len(xyz[-1]) != 3:
                    raise ValueError
                if len(w) >= 7:
                    rgb.append([float(x) for x in w[4:7]])
            elif w[0] == "f":
                ids = [int(x.split("/")[0]) for x in w[1:]]
                if 0 in ids:
                    raise ValueError
                ids = [i - 1 if i > 0 else len(xyz) + i for i in ids]
                for k in range(1, len(ids) - 1):
                    faces.append((ids[0], ids[k], ids[k + 1]))
                    paint.append(now)
            elif w[0] == "mtllib":
                f = path.parent / line.split(None, 1)[1].strip()
                if f.resolve().is_relative_to(path.parent.resolve()):
                    colors |= _materials(f)
            elif w[0] == "usemtl":
                now = line.split(None, 1)[1].strip()
            elif w[0] == "vt":
                textured = True
        except (ValueError, IndexError):
            raise SceneError(f"{path.name}: line {n} cannot be read") from None
    v = np.array(xyz, float).reshape(-1, 3)
    f = np.array(faces, np.int64).reshape(-1, 3) if faces else None
    c = None
    if len(rgb) == len(xyz) and rgb:
        a = np.array(rgb)
        c = np.clip(a * (255 if a.max() <= 1 else 1) + 0.5, 0, 255).astype(np.uint8)
    elif f is not None and any(p in colors for p in paint) and f.min() >= 0 and f.max() < len(v):
        c = np.full((len(v), 3), 200, np.uint8)
        c[f.ravel()] = np.repeat([colors.get(p, (200, 200, 200)) for p in paint], 3, 0)  # type: ignore[arg-type]
    return Shape(v, f, c, note="textures of OBJ files are not shown" if textured else "")


# ---------------------------------------------------------------------------- glTF
_COMP = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _gltf(path: Path) -> tuple[dict[str, Any], list[bytes]]:
    data = path.read_bytes()
    chunk = None
    if data[:4] == b"glTF":
        n = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20:20 + n])
        if len(data) > 28 + n:
            m = struct.unpack_from("<I", data, 20 + n)[0]
            chunk = data[28 + n:28 + n + m]
    else:
        doc = json.loads(data)
    needs = [e for e in doc.get("extensionsRequired", []) if "draco" in e.lower() or "meshopt" in e.lower()]
    if needs:
        raise SceneError(f"{path.name} is compressed with {needs[0]}, which is not supported; export it without "
                         f"compression")
    buffers = []
    for b in doc.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(chunk or b"")
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            f = path.parent / uri
            if not f.resolve().is_relative_to(path.parent.resolve()) or not f.is_file():
                raise SceneError(f"{path.name}: the file {uri} that belongs to it is missing")
            buffers.append(f.read_bytes())
    return doc, buffers


def _accessor(doc: dict[str, Any], buffers: list[bytes], i: int) -> np.ndarray:
    a = doc["accessors"][i]
    if "sparse" in a or "bufferView" not in a:
        raise SceneError("sparse data in glTF files is not supported")
    view, dt, w = doc["bufferViews"][a["bufferView"]], np.dtype(_COMP[a["componentType"]]), _WIDTH[a["type"]]
    at, step = view.get("byteOffset", 0) + a.get("byteOffset", 0), view.get("byteStride") or dt.itemsize * w
    buf = np.frombuffer(buffers[view["buffer"]], np.uint8)
    n = a["count"]
    if n < 0 or at < 0 or step < dt.itemsize * w or at + step * max(n - 1, 0) + dt.itemsize * w > len(buf) and n:
        raise SceneError("a glTF file ends too early")
    rows = np.lib.stride_tricks.as_strided(buf[at:], (n, dt.itemsize * w), (step, 1), writeable=False)
    out = np.frombuffer(rows.tobytes(), dt).reshape(n, w)
    if a.get("normalized"):
        out = out.astype(np.float64) / np.iinfo(dt).max
    return out


def _local(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    from cvlib.scene.cameras import quat_to_rot

    m = np.eye(4)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    m[:3, :3] = quat_to_rot(np.array([w, x, y, z])) * node.get("scale", [1, 1, 1])
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def read_gltf(path: Path) -> Shape:
    """All meshes of the scene in one, with every node's place. A texture is not read here: the viewer shows it
    itself."""
    doc, buffers = _gltf(path)
    nodes = doc.get("nodes", [])
    xyz, faces, colors, loose, count = [], [], [], [], 0
    scene = doc.get("scenes", [{}])[doc.get("scene", 0)] if doc.get("scenes") else {}
    todo = [(i, np.eye(4)) for i in scene.get("nodes", range(len(nodes)))]
    visits = 0
    while todo:
        i, m = todo.pop()
        visits += 1
        if visits > 2 * len(nodes) + 100:
            raise SceneError(f"{path.name}: its nodes hang in a circle")
        node = nodes[i]
        m = m @ _local(node)
        todo += [(c, m) for c in node.get("children", [])]
        if "mesh" not in node:
            continue
        for p in doc["meshes"][node["mesh"]]["primitives"]:
            mode = p.get("mode", 4)
            if mode not in (0, 4, 5, 6):
                continue
            v = _accessor(doc, buffers, p["attributes"]["POSITION"]).astype(float)
            v = v @ m[:3, :3].T + m[:3, 3]
            painted = "COLOR_0" in p["attributes"]
            c = np.full(3, 1.0 if painted else 0.58)  # linear light, as glTF stores colours
            if "material" in p:
                pbr = doc["materials"][p["material"]].get("pbrMetallicRoughness", {})
                c = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3], float)
            c = np.broadcast_to(c, (len(v), 3))
            if painted:
                c = c * np.clip(_accessor(doc, buffers, p["attributes"]["COLOR_0"])[:, :3], 0, 1)
            c = 255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)
            ids = np.arange(len(v))
            if "indices" in p:
                ids = _accessor(doc, buffers, p["indices"]).ravel().astype(np.int64)
            if mode == 0:
                loose.append((v, c))
                continue
            if mode == 4:
                f = ids[: len(ids) // 3 * 3].reshape(-1, 3)
            elif mode == 5:
                f = np.stack([ids[:-2], ids[1:-1], ids[2:]], 1)
                f[1::2] = f[1::2, [1, 0, 2]]
            else:
                f = np.stack([np.full(len(ids) - 2, ids[0]), ids[1:-1], ids[2:]], 1)
            if np.linalg.det(m[:3, :3]) < 0:
                f = f[:, ::-1]
            faces.append(f + count)
            xyz.append(v)
            colors.append(c)
            count += len(v)
    if not xyz and loose:
        xyz, colors = [v for v, _ in loose], [c for _, c in loose]
    if not xyz:
        raise SceneError(f"{path.name} holds no mesh")
    return Shape(np.concatenate(xyz), np.concatenate(faces) if faces else None,
                 np.clip(np.concatenate(colors) + 0.5, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------------------- sampling
def face_normals(s: Shape) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals and areas of the triangles."""
    a, b, c = (s.vertices[s.faces[:, i]] for i in range(3))  # type: ignore[index]
    n = np.cross(b - a, c - a)
    size = np.linalg.norm(n, axis=1)
    return n / np.maximum(size, 1e-300)[:, None], size / 2


def sample(s: Shape, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """``n`` points spread evenly over a surface with their normals and colours; of a cloud ``n`` of its points."""
    rng = np.random.default_rng(seed)
    if s.kind != "mesh":
        keep = np.arange(len(s.vertices)) if n >= len(s.vertices) else np.sort(rng.choice(len(s.vertices), n, False))
        return (s.vertices[keep], None if s.normals is None else s.normals[keep],
                None if s.colors is None else s.colors[keep])
    normals, area = face_normals(s)
    if not area.sum() > 0:
        raise SceneError("the mesh has no surface")
    f = np.searchsorted(np.cumsum(area) / area.sum(), rng.random(n), side="right").clip(max=len(area) - 1)
    u, v = rng.random(n), rng.random(n)
    over = u + v > 1
    u, v = np.where(over, 1 - u, u), np.where(over, 1 - v, v)
    w = np.stack([1 - u - v, u, v], 1)
    corner = s.faces[f]  # type: ignore[index]
    p = (s.vertices[corner] * w[..., None]).sum(1)
    c = None if s.colors is None else np.clip((s.colors[corner] * w[..., None]).sum(1) + 0.5, 0, 255).astype(np.uint8)
    return p, normals[f], c
