# 3D 場景

同一個地方的多張照片與各自的相機：匯入或估計相機、檢查、用來訓練、以 3D 檢視結果，並為新視角與表面計分。

## 用途與範圍

- 輸入：COLMAP 的結果（文字或二進位）、`transforms.json`（nerfstudio、Blender/NeRF），或只有照片或影片。
- 分數：新視角的 PSNR、SSIM 與 LPIPS；表面的 Chamfer 距離、F-score 與法線一致性。[自己的模型](#自己的模型)與[別處的結果](#別處的結果)用同一套程式計算。
- 不包含：內建的重建或生成模型、編輯 3D 檔案、在 3D 中標註、LiDAR。

## 快速開始

一個相機完全準確的小型虛構場景、在上面訓練的 NeRF，以及它在測試照片上的分數：

```bash
cvlib scene practice
cvlib modules add examples/scenes/nerf.py
cvlib train examples/scenes/nerf.yaml --device cpu
```

你自己的照片：

```bash
cvlib scene import path/to/colmap/output --name yard     # 已知相機
cvlib scene estimate photos/ --name yard --queue         # 或用 COLMAP 找出相機
cvlib scene check yard
cvlib scene split yard --every 8
cvlib scene snapshot yard
```

- **介面**：「資料與標註」→「3D 場景」。場景頁顯示相機與點、檢查結果、畫上點的照片，以及切分。「開啟 3D 檔案」可以看一個檔案，或兩個並排。
- **終端介面**：`/scene`，引數相同。3D 畫面只在圖形介面中提供。

## 匯入

| 來源 | 檔案 |
|---|---|
| COLMAP | `.bin` 或 `.txt` 的 `cameras`、`images`、`points3D`，在資料夾本身或 `sparse/0` |
| `transforms.json` | 也可以是 `transforms_train.json`、`transforms_val.json`、`transforms_test.json`；其中指定的 `.ply` 提供點 |

- 除非加上 `--copy`，否則照片留在原處。照片不在相機檔旁邊時，用 `--images` 指定資料夾。
- 來源有切分時沿用；否則從第一張開始，每 8 張取一張作測試。
- 相機模型：pinhole、radial、OpenCV 與 OpenCV fisheye。其他的會指名拒絕。
- 可以使用比相機設定更小的照片（例如 `images_4`）：相機會跟著縮放，並有提示說明。
- `--unit m` 記錄長度 1 代表什麼。沒有設定時，回報的長度不帶單位。

**座標慣例。** cvlib 中一律是 `x_camera = R · x_world + t`，x 向右、y 向下、z 向前（同 COLMAP 與 OpenCV）。像素中心在 0.5。`transforms.json`（y 向上、z 向後）在匯入與匯出時轉換。

`cvlib scene export yard out/ --format colmap|transforms` 為其他程式寫出場景；`--undistort` 另外去除照片的鏡頭畸變，許多 Gaussian Splatting 程式需要這樣做。

## 估計相機

需要 [COLMAP](https://colmap.github.io/) 程式或 `pycolmap` 套件；`cvlib scene colmap` 會告訴你有沒有，以及如何取得。沒有它時其他功能都照常可用。估計是種類為 `cameras` 的工作：進度與 COLMAP 的日誌在它的頁面上，也可以取消。從影片估計時，會以固定間隔取出 `--frames` 張照片。

COLMAP 無法得知東西的實際大小：估計出來的場景，長度沒有單位。

## 檢查

`cvlib scene check` 追蹤影像細節在各照片之間的位置，並檢查它們是否與相機吻合。

| 結論 | 意義 |
|---|---|
| `ok` | 吻合 |
| `bad` | 不吻合；建議會指出什麼比較符合：其他座標軸、反向的姿態、另一種解析度或焦距 |
| `unsure` | 細節或重疊太少，無法判斷 |

## 切分與快照

每張照片用於訓練、用於測試，或不使用。快照以一個雜湊凍結相機、切分與照片內容；內容相同就得到相同的快照。訓練與計分一律使用快照：沒有快照的場景會在那時建立一個。照片後來有變動時，會拒絕使用。

## 自己的模型

`SceneExperiment`（一種[自訂實驗](own-training.md)）的子類別說明如何訓練與如何畫出一個視角：

```python
from cvlib.scene.experiment import SceneExperiment

class Mine(SceneExperiment):
    def build(self):
        ...                                                     # 模型；見 own-training.md

    def training_step(self, batch):
        rays = self.rays(1024)                                  # 訓練照片的隨機像素
        return ((self.render_rays(rays.origins, rays.directions) - rays.colors) ** 2).mean()

    def render_rays(self, origins, directions):                 # 各為 [N, 3]
        ...                                                     # 顏色 [N, 3]，0 到 1
```

| 成員 | |
|---|---|
| `self.rays(n)` | `Rays(origins, directions, colors)`；已考慮鏡頭畸變 |
| `self.train_views()` | 以張量表示的訓練照片：`image`、`K`、`R`、`t`、`world_to_camera`、`distortion` |
| `self.scene` | 相機、視角、`points` 與 `colors`（可作為 splatting 的起點） |
| `render_rays(o, d)` 或 `render(view)` | 由你撰寫：光線的顏色，或整張圖 `[H, W, 3]` |

在圖形介面中，「元件庫」→「我的模組」→「建立設定檔」會詢問場景並寫出 recipe。recipe 兩次指定場景：`data: {train: {scene: yard}, val: {scene: yard, lpips: vgg}}`。`ssim` 與 `lpips` 是[指標](#新視角的指標)的選項；沒有寫 `lpips` 就不計算。實驗只能透過這些成員取得訓練照片，`evaluate` 則是 cvlib 自己的，所以分數可以和匯入的結果相比。完整範例：[`examples/scenes/nerf.py`](../../../examples/scenes/nerf.py)。

## 別處的結果

依照[外部模型](external-models.md)的規則：標示為外部，且必須涵蓋每張測試照片。

```bash
cvlib external run renders/ --task novel_view --scene yard --name splatting
cvlib external run mesh.ply --task shape --shape reference.ply --name mine
```

- `novel_view`：資料夾，每張測試照片一張圖，名稱相同（副檔名不拘）、大小相同。依測試照片順序編號為 `00000.png`……的圖（Gaussian Splatting 程式的寫法）需要 `views: {order: true}`。
- `shape`：一個檔案，或一個資料夾，裡面的檔名與參考檔相同。

## 新視角的指標

| 指標 | 定義 |
|---|---|
| PSNR | 每張照片計算後取平均；完全相同的圖算 100 |
| SSIM | 高斯視窗 11、σ 1.5，在 RGB 上計算。`valid`：只用完整的視窗（scikit-image、TensorFlow）；`padded`：邊緣補黑（3D Gaussian Splatting） |
| LPIPS | 0.1 版，`vgg` 或 `alex`，輸入為 −1 到 1。權重在第一次使用時下載；沒有權重時仍會給出其他分數，並附警告 |

測試以相同輸入和 `lpips` 與 `scikit-image` 比對。許多論文使用 `padded` 的 SSIM；使用的版本會記錄下來，比較報告不會跨版本排名。

## 表面的指標

在兩個表面上均勻取點（100,000 個，固定種子），每個點在另一個表面上找最近的點。

| 指標 | 定義 |
|---|---|
| `accuracy`, `completeness` | 從結果到參考的平均距離，以及反方向 |
| `chamfer` | 兩者的平均 |
| `chamfer_sq` | 兩個平均平方距離的和 |
| `precision`, `recall`, `F-score` | 距離小於門檻的點的比例（門檻預設為參考大小的 1 %） |
| `normals` | 相鄰點法線夾角餘弦絕對值的平均 |

`align: rigid` 或 `similarity` 會先把結果移到參考上（ICP；一開始需要大致對準）。單位、點數、門檻與對齊方式都會記錄；比較報告會指出它們的差異。

同一個表面的兩次取樣，距離也不會是 0。報告會給出這個「可分辨下限」：比它小的差異沒有意義。

## 檢視器

| 檔案 | 顯示 |
|---|---|
| PLY | 點、網格或 Gaussian splat（依欄位辨認） |
| OBJ | 帶頂點顏色或單純材質顏色的網格 |
| GLB, glTF | 網格；100 MB 以下的 GLB 會帶貼圖 |

- splat 以基本顏色繪製；隨方向改變的顏色不顯示。
- 超過 150 萬個點、60 萬個 splat 或 100 萬個三角形時只顯示一部分（網格改以表面上的點顯示），頁面會說明。計分一律使用整個檔案。
- 需要 WebGL 2。沒有時頁面會說明，其他功能照常可用。
- 工作的檔案（`report.json`）與 `shape` 計分的兩邊都有連到檢視器的連結。

**格式。** 伺服器依序送出 `CVS1`、JSON 標頭的長度（uint32，little endian）、標頭，再來是各陣列：`position`（float32 × 3）、`color`（uint8 × 3，splat 為 × 4，含不透明度）、`index`（uint32）、`covariance`（float32 × 6）。標頭包含 `kind`、`count`、`total`、`shown`、`center`、`radius`、`note` 與 `arrays: {name: [type, offset, length]}`。

## API

全部在 `/api` 之下；`?snapshot=v1` 選擇快照。

| 路由 | |
|---|---|
| `GET /scenes`, `POST /scenes`, `POST /scenes/practice` | 清單、匯入 `{source, name, images, every, copy_photos, unit}`、練習場景 |
| `GET /colmap`, `POST /scenes/estimate` | 有沒有 COLMAP；排入 `{spec: {source, name, frames, matching, …}}` |
| `GET /scenes/{name}`, `DELETE /scenes/{name}` | 相機、視角、快照；移除 |
| `GET /scenes/{name}/points`, `/photo?view=…&points=true`, `/check` | 點雲、JPEG 照片、檢查 |
| `PUT /scenes/{name}/split`, `POST /scenes/{name}/snapshots`, `POST /scenes/{name}/export` | 切分、凍結、為其他程式寫出 |
| `GET /shape?path=…` 或 `?job=…&file=…`, `GET /shape/raw` | 以檢視器格式表示的 3D 檔案；原樣的 GLB |

在 Python 中：

```python
from cvlib.scene.scene import load

scene = load("practice")
view = scene.split("test")[0]
origins, directions = scene.rays(view)   # [H·W, 3]，逐列
photo = scene.image(view)                # RGB 位元組 [H, W, 3]
```

## 運作方式

| 檔案 | 職責 |
|---|---|
| [`cameras.py`](../../../cvlib/scene/cameras.py) | 相機模型、投影與反投影 |
| [`colmap.py`](../../../cvlib/scene/colmap.py)、[`transforms.py`](../../../cvlib/scene/transforms.py) | 讀寫兩種格式 |
| [`scene.py`](../../../cvlib/scene/scene.py) | 匯入、切分、快照、匯出；場景放在 `$CVLIB_HOME/scenes` |
| [`check.py`](../../../cvlib/scene/check.py)、[`estimate.py`](../../../cvlib/scene/estimate.py) | 檢查；以工作執行 COLMAP |
| [`shapes.py`](../../../cvlib/scene/shapes.py)、[`viewer.py`](../../../cvlib/scene/viewer.py) | 3D 檔案、表面取點；檢視器格式 |
| [`image_metrics.py`](../../../cvlib/scene/image_metrics.py)、[`shape_metrics.py`](../../../cvlib/scene/shape_metrics.py)、[`evaluate.py`](../../../cvlib/scene/evaluate.py) | 指標與報告 |
| [`experiment.py`](../../../cvlib/scene/experiment.py)、[`synthetic.py`](../../../cvlib/scene/synthetic.py) | `SceneExperiment`；練習場景 |
| [`viewer3d.ts`](../../../web/src/lib/viewer3d.ts)、[`Shape3D.tsx`](../../../web/src/components/Shape3D.tsx) | 以 three.js 繪製 |

## 限制

- 繪圖以軟體繪圖器測試過；大檔案的速度取決於顯示卡。
- 練習場景遠比真實照片簡單：它的分數不能說明任何方法的好壞。

## 測試

`tests/test_scene.py`, `tests/test_scene_api.py`, `web/src/lib/scenes.test.ts`, `web/src/pages/ScenePage.test.tsx`, `web/e2e/scenes.spec.ts`。決策：[D43](../design/decisions.md)。
