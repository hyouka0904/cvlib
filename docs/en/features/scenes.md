# 3-D scenes

Photos of one place with the camera of each: import or estimate them, check them, train on them, look at results in 3-D
and score new views and surfaces.

## Purpose and scope

- Input: COLMAP's result (text or binary), `transforms.json` (nerfstudio, Blender/NeRF), or only photos or a video.
- Scores: PSNR, SSIM and LPIPS of new views; Chamfer distance, F-score and normal consistency of surfaces. The same code
  measures [own models](#own-models) and [results from elsewhere](#results-from-elsewhere).
- Not included: built-in reconstruction or generation models, editing 3-D files, labelling in 3-D, LiDAR.

## Quick start

A small made-up scene with exact cameras, a NeRF on it, and its scores on the test photos:

```bash
cvlib scene practice
cvlib modules add examples/scenes/nerf.py
cvlib train examples/scenes/nerf.yaml --device cpu
```

Your own photos:

```bash
cvlib scene import path/to/colmap/output --name yard     # cameras are known
cvlib scene estimate photos/ --name yard --queue         # or find them with COLMAP
cvlib scene check yard
cvlib scene split yard --every 8
cvlib scene snapshot yard
```

- **GUI**: *Data* → *3-D scenes*. A scene's page shows cameras and points, the check, the photos with the points drawn on
  them, and the split. *Open a 3-D file* shows one file, or two side by side.
- **Terminal interface**: `/scene` with the same arguments. 3-D pictures are only in the GUI.

## Import

| Source | Files |
|---|---|
| COLMAP | `cameras`, `images`, `points3D` as `.bin` or `.txt`, in the folder itself or in `sparse/0` |
| `transforms.json` | also `transforms_train.json`, `transforms_val.json`, `transforms_test.json`; a `.ply` it names gives the points |

- Photos stay where they are unless `--copy` is given. `--images` names their folder if it is not beside the cameras.
- A split in the source is kept; otherwise every 8th photo, beginning with the first, is for the test.
- Camera models: pinhole, radial, OpenCV and OpenCV fisheye. Others are refused by name.
- Smaller photos than the cameras were made for (e.g. `images_4`) are accepted: the cameras are scaled, and a note says so.
- `--unit m` records what a length of 1 is. Without it, lengths are reported without a unit.

**Convention.** Everywhere in cvlib `x_camera = R · x_world + t`, x to the right, y down, z forwards (as COLMAP and
OpenCV). Pixel centres lie at 0.5. `transforms.json` (y up, z backwards) is converted at import and export.

`cvlib scene export yard out/ --format colmap|transforms` writes a scene for other programs; `--undistort` also takes the
lens distortion out of the photos, which many Gaussian-splatting programs need.

## Estimate cameras

Needs [COLMAP](https://colmap.github.io/) as a program or the package `pycolmap`; `cvlib scene colmap` says whether one is
there and how to get it. Everything else works without. The search is a job of kind `cameras`: progress and COLMAP's log
are on its page and it can be cancelled. From a video, `--frames` photos are taken at even distances.

COLMAP cannot know the size of things: lengths in an estimated scene have no unit.

## Check

`cvlib scene check` follows image details from photo to photo and tests whether they agree with the cameras.

| Verdict | Meaning |
|---|---|
| `ok` | they agree |
| `bad` | they do not; the advice names what would fit better: other axes, inverted poses, another resolution or focal length |
| `unsure` | too little detail or overlap to tell |

## Split and snapshot

Each photo is for training, for the test, or unused. A snapshot freezes cameras, split and the content of the photos under
one hash; the same content gives the same snapshot. Training and scoring always use a snapshot: a scene without one gets it
at that moment. If a photo changes later, its use is refused.

## Own models

A subclass of `SceneExperiment` (an [own experiment](own-training.md)) says how to train and how to draw a view:

```python
from cvlib.scene.experiment import SceneExperiment

class Mine(SceneExperiment):
    def build(self):
        ...                                                     # the model; see own-training.md

    def training_step(self, batch):
        rays = self.rays(1024)                                  # random pixels of the training photos
        return ((self.render_rays(rays.origins, rays.directions) - rays.colors) ** 2).mean()

    def render_rays(self, origins, directions):                 # [N, 3] each
        ...                                                     # colours [N, 3], from 0 to 1
```

| Member | |
|---|---|
| `self.rays(n)` | `Rays(origins, directions, colors)`; lens distortion is taken into account |
| `self.train_views()` | the training photos as tensors: `image`, `K`, `R`, `t`, `world_to_camera`, `distortion` |
| `self.scene` | cameras, views, `points` and `colors` (a start for splatting) |
| `render_rays(o, d)` or `render(view)` | to write: colours of rays, or a whole picture `[H, W, 3]` |

In the GUI, *Components* → *My modules* → *Make a recipe* asks for the scene and writes the recipe. It names the scene twice: `data: {train: {scene: yard}, val: {scene: yard, lpips: vgg}}`. `ssim` and `lpips` are
the options of the [metrics](#metrics-of-new-views); `lpips` is off unless written. The experiment only gets the training
photos through these members, and `evaluate` is cvlib's own, so the scores compare with imported results.
Complete example: [`examples/scenes/nerf.py`](../../../examples/scenes/nerf.py).

## Results from elsewhere

Rules of [external models](external-models.md): marked as external, every test photo must be covered.

```bash
cvlib external run renders/ --task novel_view --scene yard --name splatting
cvlib external run mesh.ply --task shape --shape reference.ply --name mine
```

- `novel_view`: a folder with one picture per test photo, with its name (any image ending) and size. Pictures numbered
  `00000.png`, … in the order of the test photos, as the Gaussian-splatting code writes them, need `views: {order: true}`.
- `shape`: a file, or a folder whose files have the names of the references.

## Metrics of new views

| Metric | Definition |
|---|---|
| PSNR | per photo, then averaged; equal pictures count as 100 |
| SSIM | Gaussian window 11, σ 1.5, on RGB. `valid`: only whole windows (scikit-image, TensorFlow); `padded`: with black edges (3-D Gaussian Splatting) |
| LPIPS | version 0.1, `vgg` or `alex`, inputs from −1 to 1. Weights are downloaded at the first use; without them the other scores are still given, with a warning |

Tests compare them with `lpips` and `scikit-image` on the same inputs. Many papers use `padded` SSIM; the variant is stored,
and the comparison report does not rank across variants.

## Metrics of surfaces

Points are drawn evenly over both surfaces (100 000, fixed seed) and each looks for the nearest on the other.

| Metric | Definition |
|---|---|
| `accuracy`, `completeness` | mean distance from the result to the reference, and back |
| `chamfer` | mean of the two |
| `chamfer_sq` | sum of the two mean squared distances |
| `precision`, `recall`, `F-score` | share of points closer than the threshold (default 1 % of the reference's size) |
| `normals` | mean absolute cosine between the normals of neighbours |

`align: rigid` or `similarity` moves the result onto the reference first (ICP; it needs a rough fit to begin with). Unit,
number of points, threshold and alignment are stored; the comparison report points out differences in them.

Two samples of the same surface are not at distance 0. The report gives this *floor*: differences below it mean nothing.

## Viewer

| File | Shown |
|---|---|
| PLY | points, mesh, or Gaussian splats (recognised by their fields) |
| OBJ | mesh with vertex colours or plain material colours |
| GLB, glTF | mesh; a GLB up to 100 MB with its textures |

- Splats are drawn with their base colour; colour that changes with the direction is left out.
- Above 1.5 million points, 600 000 splats or 1 million triangles a part is shown (a mesh as points on its surface), and
  the page says so. Scores always use the whole file.
- It needs WebGL 2. Without it the page says so, and everything else works.
- Files of a job (`report.json`) and both sides of a `shape` score have a link into the viewer.

**Format.** The server sends `CVS1`, the length of a JSON header (uint32, little endian), the header, then the arrays:
`position` (float32 × 3), `color` (uint8 × 3, for splats × 4 with opacity), `index` (uint32), `covariance` (float32 × 6).
The header gives `kind`, `count`, `total`, `shown`, `center`, `radius`, `note` and `arrays: {name: [type, offset, length]}`.

## API

All under `/api`; `?snapshot=v1` chooses a snapshot.

| Route | |
|---|---|
| `GET /scenes`, `POST /scenes`, `POST /scenes/practice` | list, import `{source, name, images, every, copy_photos, unit}`, practice scene |
| `GET /colmap`, `POST /scenes/estimate` | whether COLMAP is there; queue `{spec: {source, name, frames, matching, …}}` |
| `GET /scenes/{name}`, `DELETE /scenes/{name}` | cameras, views, snapshots; remove |
| `GET /scenes/{name}/points`, `/photo?view=…&points=true`, `/check` | point cloud, photo as JPEG, check |
| `PUT /scenes/{name}/split`, `POST /scenes/{name}/snapshots`, `POST /scenes/{name}/export` | split, freeze, write for others |
| `GET /shape?path=…` or `?job=…&file=…`, `GET /shape/raw` | a 3-D file in the viewer's format; a GLB as it is |

In Python:

```python
from cvlib.scene.scene import load

scene = load("practice")
view = scene.split("test")[0]
origins, directions = scene.rays(view)   # [H·W, 3], row by row
photo = scene.image(view)                # RGB bytes [H, W, 3]
```

## How it works

| File | Role |
|---|---|
| [`cameras.py`](../../../cvlib/scene/cameras.py) | camera models, projection and its inverse |
| [`colmap.py`](../../../cvlib/scene/colmap.py), [`transforms.py`](../../../cvlib/scene/transforms.py) | reading and writing both formats |
| [`scene.py`](../../../cvlib/scene/scene.py) | import, split, snapshots, export; scenes are in `$CVLIB_HOME/scenes` |
| [`check.py`](../../../cvlib/scene/check.py), [`estimate.py`](../../../cvlib/scene/estimate.py) | the check; COLMAP as a job |
| [`shapes.py`](../../../cvlib/scene/shapes.py), [`viewer.py`](../../../cvlib/scene/viewer.py) | 3-D files, points on surfaces; the viewer's format |
| [`image_metrics.py`](../../../cvlib/scene/image_metrics.py), [`shape_metrics.py`](../../../cvlib/scene/shape_metrics.py), [`evaluate.py`](../../../cvlib/scene/evaluate.py) | metrics and reports |
| [`experiment.py`](../../../cvlib/scene/experiment.py), [`synthetic.py`](../../../cvlib/scene/synthetic.py) | `SceneExperiment`; the practice scene |
| [`viewer3d.ts`](../../../web/src/lib/viewer3d.ts), [`Shape3D.tsx`](../../../web/src/components/Shape3D.tsx) | drawing with three.js |

## Limits

- Drawing was tested with a software renderer; the speed of large files depends on the graphics card.
- The practice scene is far simpler than photos: scores on it say nothing about a method.

## Tests

`tests/test_scene.py`, `tests/test_scene_api.py`, `web/src/lib/scenes.test.ts`, `web/src/pages/ScenePage.test.tsx`,
`web/e2e/scenes.spec.ts`. Decision: [D43](../design/decisions.md).
