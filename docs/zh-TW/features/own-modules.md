# 自己的模組

把你自己 Python 檔中的 `nn.Module` 類別當成內建元件使用：在模型編輯器、模型圖檔案、訓練、評估、匯出與佇列中都可以。

![模型編輯器中的自訂區塊](../../images/own-modules.webp)

## 用途與範圍

- 一般的 PyTorch 類別不必修改就能用；不需要匯入或繼承 cvlib 的任何東西。
- 檔案留在原處。內容改變時會重新讀取，所以你可以繼續用自己的編輯器修改。
- 每次訓練都會保存當時使用的程式碼；舊的檢查點用那份副本評估。
- 自己的 loss、指標與完整的實驗有專屬的文件：[自己的訓練](own-training.md)。搭配內建 loss 時，自己的 head 必須給出和內建 head 相同的輸出（[見下方](#head)）。

## 教學

把下面的內容存成 `attention.py`，放在哪裡都可以：

```python
from torch import nn


class ChannelGate(nn.Module):
    """Weights every channel by its average over the image."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.gate = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(),
                                  nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x.mean((2, 3), keepdim=True))
```

加入並試用（在終端介面用 `/modules …` 也一樣）：

```bash
cvlib modules add attention.py
cvlib modules check attention.ChannelGate --in 256/16
```

回答是 `output 0: (C=256, stride=16)`：輸入 256 個通道、大小為圖片的十六分之一，輸出相同。

在編輯器中（模型 → 開啟一張模型圖），這個類別列在「我的模組」。點它就會接在選取的節點後面；儲存模型圖後選「訓練」。在模型圖檔案中，它和其他節點一樣，類型寫成 `<file>.<Class>`：

```yaml
  - {id: gate, type: attention.ChannelGate, in: [C3_n4], args: {reduction: 8}, group: neck}
```

[`examples/own_modules/`](../../../examples/own_modules/) 有一個完全由自訂模組組成的分類器。

## 規則

### 引數

引數取自建構函式：名稱、預設值與型別標註。不是數字、文字、開關或清單的引數（類別、函式、模組）會保留預設值且不顯示；沒有預設值時，這個類別就不能用在模型圖中。

輸入通道數會從連線取得，條件是引數名稱為 `in_channels`、`in_ch`、`in_planes`、`in_dim`、`c1` 之類，或第一個引數沒有預設值且名稱為 `channels`、`dim`、`planes`、`embed_dim` 之類。`in_channels_list` 會得到所有輸入的通道數。手動設定的值優先。

### 輸入與輸出

| `forward` | 連線 |
|---|---|
| `forward(self, x: Tensor)`, `forward(self, a, b)` | 每個沒有預設值的引數一條 |
| `forward(self, *xs)`, `forward(self, xs: list[Tensor])` | 任意數量 |
| 沒有型別標註的 `forward(self, x)` | 任意數量：一條時傳入張量，多條時傳入一個清單 |
| 名為 `targets`、`image_size` 的引數 | 由 cvlib 填入，與內建 head 相同 |

- `[B, C, H, W]`、`[B, C, T, H, W]` 與 `[B, C]` 可以連到其他元件。其他形式（字典、`[B, N, C]`）只能作為模型的輸出。
- 回傳多個張量的模組，每個要使用的輸出都需要一個 `Pick` 元件（`index: 0`、`1`……）。

### 形狀

cvlib 用全零輸入執行模組一次，得知輸出的通道數與 stride；盡可能使用 PyTorch 的 `meta` 裝置，所以不會真的計算。試跑使用的是副本：不影響訓練的權重與亂數。沒有 padding 的模組會被拒絕，因為它的輸出沒有固定的 stride。試跑行不通時，請自己寫明：

```python
class Odd(nn.Module):
    @staticmethod
    def cvlib_shapes(inputs, **arguments):  # 輸入與結果：[(channels, stride), ...]
        return [(channels * 2, stride * 2) for channels, stride in inputs]
```

寫法與內建元件相同的類別（[模型圖](model-graph.md#元件)），或繼承內建元件的類別，會照原樣使用。

### Head

recipe 的 loss 與 postprocess 會讀取模型的輸出，所以自己的 head 要給出和內建 head 相同的東西：

| 任務 | 輸出 |
|---|---|
| 分類 | `[B, num_classes]`，softmax 之前的分數 |
| 語意分割 | `[B, num_classes, H, W]`，與輸入圖片同大小的分數 |
| 關鍵點 | `[B, num_keypoints, H, W]`，stride 符合 recipe 的熱圖 |
| 偵測與其他所有任務 | 繼承內建 head，例如 `from cvlib.modules.yolox import YOLOXHead` |

類別數由資料集決定：建構函式需要名為 `num_classes`（或 `nc`、`n_classes`、`classes`）的引數。

### 檔案與資料夾

- 檔案可以匯入同一個資料夾的其他檔案。那些檔案也會被監看與複製；它讀取的資料檔不會。
- 加入資料夾時，會載入每個含有 `nn.Module` 類別的檔案，類型是 `<folder>.<file>.<Class>`。沒有這種類別的檔案（例如訓練腳本）不會執行。兩個來源可以有同名的檔案。
- 加入檔案就會執行它。那時不該執行的程式碼請放在 `if __name__ == "__main__":` 之下。

### 一次執行的程式碼

- `<run>/code/` 保存副本。排入的訓練使用排入當時的程式碼；接續、評估、預測與匯出 `<run>/best.pt` 時，使用旁邊的副本。微調（`cvlib train --weights`）使用現在的檔案。
- 只有你的 cvlib 製作的副本才會執行。對於別人給的或你改過的執行結果，請先看過程式碼，再用 `cvlib modules trust <run>` 允許它。

### 安全

其他機器連得到的伺服器（`--host`）不會載入自己的模組，因為擁有金鑰的人就能執行那台機器上的任何檔案；`--own-modules` 可以允許它。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/custom/sources.py`](../../../cvlib/custom/sources.py) | `$CVLIB_HOME/modules.json` 的清單、哪些檔案屬於一個來源；不執行任何程式碼 |
| [`cvlib/custom/loader.py`](../../../cvlib/custom/loader.py) | 匯入，`component(type, code)` |
| [`cvlib/custom/adapt.py`](../../../cvlib/custom/adapt.py) | `OwnComponent`：從建構函式取得引數、試跑 |
| [`cvlib/custom/snapshot.py`](../../../cvlib/custom/snapshot.py) | 每次執行的副本、哪些副本可以執行 |
| [`cvlib/custom/helper.py`](../../../cvlib/custom/helper.py) | 介面用來載入與試用自訂程式碼的程序 |
| [`cvlib/custom/report.py`](../../../cvlib/custom/report.py) | `cvlib modules`, `/modules` |
| [`web/src/components/OwnModules.tsx`](../../../web/src/components/OwnModules.tsx) | 編輯器與元件庫中的「我的模組」 |

| API | |
|---|---|
| `GET /api/modules` | `{enabled, sources: [{name, path, stamp, components, problems: [{message, file, line, component}]}]}` |
| `POST /api/modules` `{path, name?}` | 加入伺服器所在機器上的檔案或資料夾（功能關閉時 403，失敗時 422 與原因） |
| `DELETE /api/modules/{name}` | 移出清單 |

## 運作方式

- 節點類型中的點代表自己的模組。`resolve()` 向 `component()` 取得具有內建元件屬性的替身；`GraphModel` 保存的是使用者的物件本身，所以參數名稱就是類別裡的名稱。
- 伺服器與終端介面絕不為了查看而匯入自己的檔案：由輔助程序匯入，無窮迴圈或當掉只會結束那個程序（最多 60 秒後），其他檔案仍可使用。工作在自己的程序中載入程式碼。介面中的快速推論則在伺服器內執行模型。
- 匯入期間，檔案所在的資料夾排在 `sys.path` 的最前面；之後它的模組會離開 `sys.modules`。

## 測試

[`tests/test_custom.py`](../../../tests/test_custom.py)：教學的程式碼、引數、形狀、匯入、檔案變更、輔助程序、伺服器，以及完整流程（訓練、修改檔案、評估、接續、預測、匯出、排入佇列）。

## 相關文件

[模型圖](model-graph.md) · [自己的訓練](own-training.md) · [終端介面](terminal-interface.md) · [決策 D33](../design/decisions.md)
