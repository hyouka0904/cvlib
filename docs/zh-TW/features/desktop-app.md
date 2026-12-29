# 桌面 APP

`cvlib app` 在自己的視窗開啟介面，可以使用這台電腦，也可以透過 SSH 使用實驗室主機。

![第一頁：這台電腦，或透過 SSH 使用另一台主機](../../images/desktop-app.webp)

## 用途與範圍

- 頁面和瀏覽器中的相同（[伺服器與介面](server-and-gui.md)），但不必複製網址、連接埠或金鑰。
- 檔案在系統的檔案視窗中選擇；工作結束時會出現通知。
- 另一台主機只需要 SSH：它不必開放連接埠，也不會複製任何東西過去。那裡必須裝好帶 `server` 套件組的 cvlib 與建置好的介面。
- 關閉視窗不會停止訓練：工作屬於[背景服務](scheduler.md#每個佇列一個排程器)。
- `cvlib serve` 搭配瀏覽器仍然可用。
- 已在 Linux（虛擬螢幕）以及 CI 的 Ubuntu 與 Windows 上檢查過。未檢查：macOS，以及 Windows 上通知的外觀。

## 使用

電腦有螢幕時，[安裝程式](../guides/install.md)會一併裝上 APP；在開發環境中請安裝 `app` 套件組。

```bash
cvlib app                          # 第一頁會詢問使用哪台主機
cvlib app --local                  # 直接使用這台電腦
cvlib app me@lab-machine           # 或 ~/.ssh/config 裡的名稱，或 host:port
cvlib app lab --command "~/envs/cv/bin/cvlib"   # 找不到 cvlib 時，指定那裡如何啟動它
```

- **登入**使用系統的 `ssh`，以及你的金鑰、agent 與 `~/.ssh/config`。`ssh` 詢問密碼、金鑰密語或是否信任新主機時，問題會出現在視窗中。答案不會儲存。
- **尋找另一台主機上的 cvlib**：依序看登入 shell 的 `PATH`、`~/.local/bin/cvlib`、`~/cvlib/.venv/bin/cvlib`；都沒有時，請在「進階」輸入指令。
- **連線中斷**會顯示在頁面上方。只要不需要密碼，APP 會自己重試（立刻，然後在 3、10、30 與 60 秒後），你也可以按「重新連線」。頁面維持原狀，未儲存的內容也在。
- **切換**到另一台主機：按「設定」上方的按鈕。
- **檔案視窗**：路徑旁的「瀏覽…」（或「檔案…」與「資料夾…」）。使用另一台主機時，同一個按鈕顯示的是那台主機的資料夾。
- 在 Linux 上，視窗需要一些系統函式庫；缺少時 `cvlib app` 會列出要安裝的套件。
- 有未儲存的變更時，關閉前會先詢問。

## 原始碼

| 檔案 | 職責 |
|---|---|
| [`cvlib/app/window.py`](../../../cvlib/app/window.py) | `run()`、`App`（狀態、重新連線、通知）、`Bridge`（頁面可以呼叫的函式） |
| [`cvlib/app/connection.py`](../../../cvlib/app/connection.py) | `Connection`：這裡或 `ssh` 另一端的伺服器程序 |
| [`cvlib/app/server.py`](../../../cvlib/app/server.py) | `cvlib serve --for-app`：一個視窗專用的伺服器 |
| [`cvlib/app/askpass.py`](../../../cvlib/app/askpass.py) | `ssh` 需要詢問時執行的程式（`cvlib-askpass`） |
| [`cvlib/app/hosts.py`](../../../cvlib/app/hosts.py) | 主機名稱，`$CVLIB_HOME/app.json` |
| [`cvlib/app/notify.py`](../../../cvlib/app/notify.py) | 系統通知 |
| [`cvlib/app/start.html`](../../../cvlib/app/start.html)、[`page.js`](../../../cvlib/app/page.js) | 第一頁；加到介面頁面上的部分 |
| [`web/src/lib/desktop.ts`](../../../web/src/lib/desktop.ts)、[`Browse.tsx`](../../../web/src/components/Browse.tsx) | 介面這一側：`useAppWindow()`、檔案按鈕 |

## 運作方式

```mermaid
flowchart LR
  W[視窗] -->|帶金鑰的 HTTP，127.0.0.1| P[本機連接埠]
  P -->|ssh -L| S[cvlib serve --for-app]
  S --> D[(資料庫)]
  B[背景服務] --> D
```

- 一個 `ssh` 程序負責登入、轉送一個本機連接埠並啟動伺服器；伺服器只在那台主機的 `127.0.0.1` 上監聽。使用這台電腦時直接啟動伺服器。
- 伺服器印出一行 JSON（`cvlib_app`、`port`、`token`、`version`、`host`、`pid`，或 `error`），並在輸入關閉時結束，所以連線中斷時不會有伺服器留在那裡。
  Windows 上改為每秒查看輸入四次，不停在讀取上，否則會擋住函式庫載入。
- 每台主機在這台電腦上使用固定的連接埠（第二個視窗用下一個），所以頁面能保留設定，重新連線後可以繼續。
- `ssh` 會啟動 `cvlib-askpass`，它透過以隨機密語保護的本機 socket 把問題交給視窗。
- 每個視窗在 `$CVLIB_HOME/app/` 有自己的儲存資料夾。`app.json`（只有擁有者能讀）保存主機的名稱、指令、連接埠與語言，不含密碼。
- 第一頁跟著系統語言，直到用右上角的按鈕切換。之後主機的頁面也從那個語言開始，直到在那裡另選語言。
- 頁面只能呼叫 `pick`、`home`、`reconnect` 等少數函式。`pick` 只在頁面來自這台電腦時可用。
- Linux：系統禁止程式建立沙箱時（以非 apt 方式安裝的 Ubuntu 24.04，或以 root 執行），網頁引擎會在沒有自己沙箱的情況下執行。它只顯示 cvlib 的頁面。

`CVLIB_SSH` 可以替換 `ssh` 程式（測試使用）。

## 測試

[`tests/test_app.py`](../../../tests/test_app.py)（沒有視窗；以替身代替 `ssh`）、[`tests/test_app_window.py`](../../../tests/test_app_window.py)（真正的視窗），以及對 APP 的伺服器執行的[瀏覽器流程](../guides/testing.md)。

## 相關文件

[伺服器與介面](server-and-gui.md) · [排程器](scheduler.md) · [終端介面](terminal-interface.md) · [決策 D34](../design/decisions.md#d34-桌面-app系統的網頁檢視與使用者的-ssh)
