# 安裝 cvlib

這份文件給使用 cvlib 的人。要修改程式碼，請改為建立[開發環境](setup.md)。為什麼這樣設計：[決策 D38](../design/decisions.md)。

## 需要什麼

- Linux（x86-64）或 Windows 10/11（64 位元），約 5 GB 磁碟空間，使用 CUDA 版 PyTorch 時最多 10 GB。macOS 的部分已寫好但沒有測試過。
- 不需要 Python、Node.js、Docker，也不需要系統管理員權限。NVIDIA 顯示卡只需要驅動程式。

> [!NOTE]
> 下面的指令會下載最新的[正式版](https://github.com/hyouka0904/cvlib/releases)。那一頁還是空的時候，請使用[開發環境](setup.md)。

## 安裝

Linux，透過 SSH 也可以：

```bash
curl -LsSf https://github.com/hyouka0904/cvlib/releases/latest/download/install.sh | sh
```

Windows：從[正式版頁面](https://github.com/hyouka0904/cvlib/releases)下載並開啟 `cvlib-setup.exe`。它還沒有簽章，所以 Windows 會顯示警告：選「其他資訊」再選「仍要執行」。或在 PowerShell 執行：

```powershell
irm https://github.com/hyouka0904/cvlib/releases/latest/download/install.ps1 | iex
```

接著在新的終端輸入 `cvlib`，或從系統選單開啟 *cvlib*。APP 的首頁和終端裡的 `/guide` 會帶你從資料走到第一次比較。

安裝程式會自己下載 Python、依顯示卡選擇 PyTorch 版本，電腦有螢幕時也會裝桌面 APP。選項寫在 `sh -s --` 後面；在 Windows 則放進 `$env:CVLIB_OPTIONS`：

| 選項 | 意義 |
|---|---|
| `--app`, `--no-app` | 要或不要桌面 APP |
| `--torch auto` | `auto` 依顯示卡與驅動程式決定；也可以是 `cpu`、某個 CUDA 版本如 `cu126`，或用 `pypi` 取得 PyPI 上的版本 |
| `--version 0.2.0` | 安裝這個版本而不是最新版 |
| `--wheel FILE` | 使用檔案而不是正式版（套件仍會下載） |

```bash
curl -LsSf https://github.com/hyouka0904/cvlib/releases/latest/download/install.sh | sh -s -- --no-app --torch cpu
```

## 更新、加裝套件、移除

在 APP 的「設定 → 安裝」，或用指令：

```bash
cvlib self                  # 版本、資料夾、加裝的套件
cvlib self update           # 更新到最新版
cvlib self add timm         # 加裝你自己的模組需要的套件
cvlib self remove timm
cvlib self repair           # 用相同的版本與套件重建環境
cvlib self uninstall        # 只移除程式；~/.cvlib 裡的資料會留著
```

- 更新時先在旁邊準備好新版，最後才切換。失敗的話舊版照常運作。正在跑的工作會用開始時的版本跑完。
- 加裝的套件在更新後保留。PyTorch 不能用這個方式加裝或更換：請在安裝時用 `--torch`。
- 伺服器開放給其他機器時，只有以 `cvlib serve --own-modules` 啟動才能從頁面加裝套件。

## 東西放在哪裡

| | Linux | Windows |
|---|---|---|
| 程式 | `~/.local/share/cvlib` | `%LOCALAPPDATA%\cvlib` |
| 指令 | `~/.local/bin/cvlib` | `%LOCALAPPDATA%\cvlib\bin\cvlib.cmd` |
| 你的資料 | `~/.cvlib` | `%USERPROFILE%\.cvlib` |

`CVLIB_INSTALL_DIR` 改變第一項，`CVLIB_BIN_DIR`（Windows 不適用）改變第二項，`CVLIB_HOME` 改變最後一項。`CVLIB_RELEASES` 指定另一個放正式版檔案的位置（網址或 `file://…`），給連不到 GitHub 的機器使用。

## 運作方式

`install.sh` 與 `install.ps1` 從 GitHub 取得 [uv](https://docs.astral.sh/uv/)、核對 SHA-256，再用 uv 提供的 Python 執行 [`cvlib/selfinstall.py`](../../../cvlib/selfinstall.py)。這個檔案只用標準函式庫；`cvlib self` 與設定頁（`/api/install`）呼叫的是同一批函式。它讀取正式版的 `latest.json`、核對 wheel 的 SHA-256，並建立環境 `envs/<n>`。每個版本的內建 recipe 保存在 `share/<n>`，因為較舊的工作會用到它們。

## 製作正式版

1. 設定 `cvlib/__init__.py` 的 `__version__`，在 `claude` 上手動執行 *Release* 流程（試跑，不會發布），再合併進 `main`。
2. 推送標籤 `v<version>`。[`release.yml`](../../../.github/workflows/release.yml) 會建置介面、wheel 與 `cvlib-setup.exe`，在乾淨的 Ubuntu 映像與 Windows 上安裝，成功才發布。

`claude` 上的安裝程式檔案有變動時，同一個流程會執行但不發布。在 `web/` 執行 `npm run build` 之後，也可以自己製作這些檔案：

```bash
python packaging/make_release.py dist-release
```
