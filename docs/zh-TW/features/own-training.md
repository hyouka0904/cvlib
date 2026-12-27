# 自己的訓練方式

在內建任務中使用自己的 loss 與指標，以及不屬於任何內建任務的完整實驗：你的資料集、訓練步驟、優化器與評估，搭配 cvlib 的佇列、檢查點、曲線、報告與比較。

## 用途與範圍

| 你想要 | 你要寫 | 在 recipe 中 |
|---|---|---|
| 內建任務用另一種 loss | 函式或類別 | `losses:` |
| 每次評估多一個數字 | 函式或類別 | `metrics:` |
| 不屬於內建任務的東西 | 具有 `training_step` 的類別 | `experiment:` |

- 程式碼在你自己的檔案裡，加入方式和[自己的模組](own-modules.md)相同：`cvlib modules add my_file.py`。每次執行保留副本、來自別處的程式碼，以及別台機器能連到的伺服器，規則都相同。
- 訓練排進佇列之前可以先試一批資料（[見下](#試跑一批資料)）。
- 限制：一個實驗只在一張 GPU 上訓練，不能匯出，也不能測速度。以步數切段的執行只在評估時存檔，段落之間不存。

## 教學：自己的 loss

`my_losses.py`：

```python
import torch.nn.functional as F


def focal(logits, labels, gamma=2.0):
    ce = F.cross_entropy(logits, labels, reduction="none")
    return ((1 - (-ce).exp()) ** gamma * ce).mean()
```

```bash
cvlib modules add my_losses.py
```

```yaml
# 在分類器的 recipe 中
losses:
  - criterion                                          # 保留 recipe 原本的 loss
  - {type: my_losses.focal, weight: 0.5, args: {gamma: 3}}
```

清單中沒有 `criterion` 時，你的 loss 會取代它。每一項都有自己的曲線（數值乘上權重；全部相加就是 `loss`）。在圖形介面中：「新實驗」→「損失函數」→「加入自己的損失」。在指令列：

```bash
cvlib train recipe.yaml --set "losses=[criterion, {type: my_losses.focal, weight: 0.5}]"
cvlib train recipe.yaml --set losses.focal.weight=0      # 以名稱指定 recipe 清單中的一項；0 表示關閉
```

[`examples/own_training/losses.py`](../../../examples/own_training/losses.py) 有分類、分割與偵測各一個例子。

## Loss 與指標

### 項目

| 鍵 | 意義 |
|---|---|
| `type` | `<file>.<name>`（`<folder>.<file>.<name>`），`losses` 中也可以是 `criterion` |
| `args` | 函式的引數，或類別建構子的引數 |
| `weight` | loss：一個數字，預設 1 |
| `better` | 指標，必填：`higher` 或 `lower` |
| `name` | 曲線的名稱；預設為函式名稱 |
| `node` | 模型圖的節點編號：函式得到該節點的輸出，而不是模型的輸出 |

### 函式收到什麼

第一個引數是模型的輸出。其他引數依名稱填入：

| 名稱 | 值 |
|---|---|
| 任務的某個標準答案（見下表） | 整批合成一個張量 `[B, …]`；各圖形狀或數量不同時為清單 |
| `targets` | 所有標準答案：每張圖一個字典的清單 |
| 其他沒有預設值的名稱 | 任務只有一種標準答案時就是它，否則為 `targets` |
| `images` | 模型收到的整批圖片，正規化之前 |
| `image_size`, `epoch`, `step`, `progress`（0 到 1）, `model` | 如名稱所示 |
| `predictions` | 有框的任務的指標：最終的偵測 |

| 任務 | 模型的輸出 | 標準答案 |
|---|---|---|
| 分類 | `[B, classes]` | `labels` |
| 語意分割 | `[B, classes, H, W]` | `mask`，255：沒有標籤 |
| 偵測 | head 的原始輸出（YOLOX 為 `preds`） | `boxes`, `labels` |
| 其他 | head 給出的內容 | 試跑會印出名稱與形狀 |

- loss 回傳一個數字或一個字典：有 `loss` 鍵時最小化它，其餘只記錄；沒有時最小化總和。
- 自己的 loss 以 32 位元精度執行。繼承 `nn.Module` 的類別可以有參數；它們會一起訓練與存檔。
- 指標回傳整批一個數字或每張圖一個數字；回報的是所有圖片的平均。不是有限值的數字會排除。針對整個資料集的指標寫成類別：

```python
class Calibration:
    def __init__(self, bins=10): ...
    def update(self, logits, labels): ...   # 每一批，引數同上
    def compute(self): return error         # 一個數字或字典
```

自己的指標會出現在曲線、報告與結果檔中。最佳檢查點仍由任務的指標決定。

三種評估不同：

- **影片分類**對每部影片執行多個片段。指標對每部影片呼叫一次，所有片段合成一列：平均機率的對數（`softmax` 會還原平均）。`images` 是各片段。
- **影片物件分割**以模型的各部分追蹤整部影片，使用 `eval.flip` 或 `eval.scales` 的語意分割則平均多次執行：這些情況下有自己指標的 recipe 會被拒絕。自己的 loss 可以使用。
- **異常偵測**的 PatchCore 不以 loss 訓練：只有指標。

## 教學：自己的實驗

```python
import torch
from cvlib.experiment import Experiment


class Regression(Experiment):
    metrics = {"mse": "lower"}                    # 哪個方向較好；第一個決定 best.pt

    def __init__(self, width=64):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(1, width), torch.nn.ReLU(), torch.nn.Linear(width, 1))

    def dataset(self, split, data):               # "train" 或 "val"；data：recipe 為它寫的內容
        x = torch.linspace(-3, 3, 200 if split == "train" else 50)[:, None]
        return torch.utils.data.TensorDataset(x, x.sin())

    def training_step(self, batch):
        x, y = batch
        return ((self.net(x) - y) ** 2).mean()

    def validation_step(self, batch):
        x, y = batch
        return {"mse": ((self.net(x) - y) ** 2).mean()}
```

```bash
cvlib modules add regression.py
cvlib modules recipe regression.Regression    # 寫出 user/recipes/Regression.yaml
cvlib try <that file>
cvlib queue add <that file>
```

「我的模組」（元件庫頁）有對應的「建立設定檔」按鈕。之後它就和其他實驗一樣：暫停、接續、曲線、報告、比較。

[`examples/own_training/curves.py`](../../../examples/own_training/curves.py) 有兩個例子：學會一張圖片的網路，以及由數量會變動的色塊組成、使用兩個優化器的圖片。[`examples/scenes/nerf.py`](../../../examples/scenes/nerf.py) 從照片學習一個場景（[3D 場景](scenes.md#自己的模型)）。

## 實驗

### 類別

繼承 `cvlib.experiment.Experiment`，或只繼承 `nn.Module`。只有 `training_step` 是必要的。

| 方法 | 意義 |
|---|---|
| `dataset(split, data)` | PyTorch 資料集、iterable 資料集或 `DataLoader`；`None`：沒有資料 |
| `collate(items)` | 把項目合成一批；預設用 PyTorch 的 |
| `setup()` | 訓練前在該裝置上執行；評估前不執行，所以層應該寫在 `__init__` |
| `optimizers()` | 一個優化器或 `{name: optimizer}`；預設用 recipe 的 `optim` |
| `training_step(batch)` | loss，同上。`None` 表示略過這一步 |
| `training_step(batch, optimizer)` | 有多個優化器時：每一步對每個優化器各呼叫一次，傳入它的名稱。只有它的參數得到梯度 |
| `after_step(optimizers)` | 每一步之後，不計算梯度 |
| `validation_step(batch)` | 一批的指標，對樣本取平均 |
| `evaluate(loader)` | 取代上者：整個資料集的指標，可附圖片、表格與檔案 |
| `predict(image)` | 供 `cvlib predict` 與推論頁使用：輸入 RGB 位元組，輸出字典 |

`self.run` 有 `recipe`、`device`、`seed`、`epoch`、`step`、`steps`、`progress`、`work_dir`。批次已經在該裝置上。

`evaluate` 除了指標之外還可以回傳：

```python
{"psnr": 31.2,
 "images": [{"name": "view 1", "image": picture, "score": 31.0, "note": "..."}],   # RGB，[H, W, 3] 或 [3, H, W]
 "tables": [{"title": "Views", "columns": ["view", "psnr"], "rows": [["1", 31.0]]}],
 "files": {"scene.ply": data}}                                                      # 位元組、路徑或 function(path)
```

### Recipe

```yaml
experiment: regression.Regression
args: {width: 128}                # __init__ 的引數；其中的文字絕不當作路徑
data:
  train: {root: ../data/a}        # 傳給 dataset()；root、path、img_dir、ann_file、list 等鍵的路徑相對於 recipe
  val: {root: ../data/b}
  num_workers: 4                  # 預設 0
train: {batch: 32, seed: 0}       # accumulate、amp（預設關閉）、clip_grad、ema、save_interval、log_interval
schedule: {epochs: 20}            # 有 type（cosine 等）時調整學習率，沒有時維持不變
optim: {type: AdamW, lr: 0.001}   # 類別沒有 optimizers() 時使用；沒寫 weight_decay 就沒有
```

`train: {steps: 30000, eval_steps: 1000}` 以步數取代 epoch：訓練切成多段，每段之後存檢查點並評估。

### 會增減的參數

```python
from cvlib.experiment import resize_parameter

def after_step(self, optimizers):
    if self.run.step % 100 == 0:
        keep = torch.arange(len(self.points), device=self.points.device)[self.opacity[:, 0] > 0.01]
        new = self.points[keep[:10]] + 0.01
        source = torch.cat([keep, torch.full((len(new),), -1, device=keep.device)])   # 每個新列對應的舊列，-1：沒有
        resize_parameter(optimizers, self.points, torch.cat([self.points[keep], new]), source)
```

優化器的記憶會一起搬移。檢查點以參數當時的大小保存；載入時會調整第一個維度。

### 各樣本的分數

每個樣本有一個數字時，cvlib 能判斷兩個模型的差異是否超過測試樣本挑選造成的變動（[實驗設計](experiment-design.md#表格)）。`validation_step` 可以回傳每個樣本一個值的張量，而不是平均：

```python
def validation_step(self, batch):
    x, y = batch
    return {"mse": ((self.net(x) - y) ** 2).mean(1)}      # [B]
```

`evaluate` 可以加上 `"scores"`：從樣本名稱到第一個指標數值的字典，或依驗證集順序排列的清單。

### 分析實驗

[模型分析](model-analysis.md)同樣適用於實驗：

- [預覽、資料探索與效能剖析](data-exploration.md)也不需要額外準備；探索需要每個樣本都有圖片。[LoRA](fine-tuning.md#lora) 可以用 `lora` 區段，[教師模型](fine-tuning.md#蒸餾)則寫在你的程式碼中。
- 熱力圖與特徵分布圖不需要準備。它們使用 `predict` 與 `evaluate` 呼叫的網路。
- 比較圖：`evaluate` 的 `images` 也可以有 `"input"` 與 `"truth"`，形式和 `"image"` 相同。
- 抗干擾：把每張*送進*模型的圖片經過 `as_input`，標準答案保持原樣：

```python
from cvlib.imageio import as_input

def __getitem__(self, i):
    clean = read(self.files[i])                          # 位元組，[H, W, 3]
    given = as_input(clean, self.files[i].name)          # 抗干擾分析執行時加上干擾，否則不變
```

### 接續訓練

暫停或失敗的執行會從最後的檢查點繼續，數字與沒有中斷時相同：權重、優化器與亂數狀態都在檢查點中，每個 epoch 以自己的種子抽取批次。其他會影響訓練過程的東西必須是參數、buffer（`register_buffer`）或放在 `get_extra_state`。檢查點只能保存張量、數字、文字、清單與字典。

## 試跑一批資料

```bash
cvlib try recipe.yaml [--set …] [--device cuda] [--json]
cvlib queue add recipe.yaml --try        # 通過才排入
```

終端介面的 `/try` 與訓練視窗的「先用一批資料試跑」做的是同一件事。用到你自己的程式碼時，視窗會自動執行；失敗的訓練仍然可以選擇排入。

- [場景](scenes.md)的實驗以縮小到 96 像素的測試照片評估（`shrink`）。
- 每份 recipe 都能試跑。它在 CPU 上以 2 張圖片（自訂實驗則用 recipe 的批次）、隨機權重，在暫存資料夾中執行。
- 遇到這些情況會停止：錯誤（指出你檔案中的行與呼叫時的形狀）、loss 不是單一有限數字、loss 沒有梯度、梯度不是有限值。
- 會提醒：模型中沒有得到梯度的部分、梯度為零的項目。
- 對實驗還會評估（大型驗證集只用一批）並寫入與讀回檢查點。

## 比較

- 自己的指標屬於它的程式碼。只有當函式以及它呼叫的你的所有程式碼都相同時，[比較報告](comparison-report.md)才會把兩個同名分數放在一起排名；註解與檔案的其他部分不影響。對實驗而言，`evaluate` 以 `self.<name>` 讀取的 `args` 也算在內。
- 實驗的資料在這些情況下算相同：同一個標註檔，或相同的 `dataset` 程式碼、相同的 `data.val` 以及它讀取的 `args` 數值相同。其他不同的 `args` 與 loss 會列出來。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/detectors/losses.py`](../../../cvlib/detectors/losses.py) | `losses` 區段；取代 criterion 的加權總和 |
| [`cvlib/engine/own_metrics.py`](../../../cvlib/engine/own_metrics.py) | `metrics` 區段；觀察評估過程 |
| [`cvlib/custom/binding.py`](../../../cvlib/custom/binding.py) | 依名稱填入引數 |
| [`cvlib/custom/identity.py`](../../../cvlib/custom/identity.py) | 數字背後程式碼的雜湊 |
| [`cvlib/custom/listing.py`](../../../cvlib/custom/listing.py) | 檔案中的函式與實驗，供各介面使用 |
| [`cvlib/experiment.py`](../../../cvlib/experiment.py) | `Experiment`, `resize_parameter` |
| [`cvlib/kits/own.py`](../../../cvlib/kits/own.py) | 實驗的訓練器、評估與預測 |
| [`cvlib/engine/trial.py`](../../../cvlib/engine/trial.py) | 以一批資料走過訓練 |
| [`web/src/components/OwnTerms.tsx`](../../../web/src/components/OwnTerms.tsx)、[`TrialResult.tsx`](../../../web/src/components/TrialResult.tsx) | 訓練視窗 |

| API | |
|---|---|
| `GET /api/modules` | 每個來源另有 `functions`（`{name, line, args, doc, collects, likely}`）與 `experiments`（`{name, line, args, doc, metrics, data, optimizers}`） |
| `POST /api/modules/recipes` `{experiment, name, overwrite?, scene?}` | 為實驗寫出 recipe；[場景](scenes.md)的實驗以 `scene` 指定場景，預設為最後加入的 |
| `POST /api/try` `{recipe, overrides}` | `{ok, steps, problems, notes, losses, metrics}`；在獨立行程中執行，5 分鐘後結束 |

## 測試

[`tests/test_own_training.py`](../../../tests/test_own_training.py)：三個內建任務中的例子與作為實驗的例子、各種錯誤的程式碼、接續與不中斷執行的比對、數量會變動的參數、佇列、比較。[`web/src/components/OwnTerms.test.tsx`](../../../web/src/components/OwnTerms.test.tsx)：訓練視窗。

## 相關文件

[實驗設計](experiment-design.md) · [自己的模組](own-modules.md) · [資料與訓練](data-and-training.md) · [比較報告](comparison-report.md) · [決策 D40](../design/decisions.md)
