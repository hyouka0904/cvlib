"""Texts of the terminal interface in English and Traditional Chinese."""

from __future__ import annotations

import os

TEXTS: dict[str, tuple[str, str]] = {
    "tagline": ("Computer vision research toolkit", "電腦視覺研究工具"),
    "flow": ("dataset → model → queue → compare", "資料集 → 模型 → 排程 → 比較"),
    "service_on": ("{who} runs the queue", "{who}執行佇列中"),
    "service_off": ("nobody runs the queue: /service start", "沒有程式在執行佇列：/service start"),
    "service_starting": ("starting the background service …", "正在啟動背景服務 …"),
    "service_stopped": ("the background service has stopped; running jobs keep going",
                        "背景服務已停止；執行中的工作會繼續"),
    "service_none": ("no background service is running", "沒有背景服務在執行"),
    "by_daemon": ("background service", "背景服務"),
    "by_serve": ("cvlib serve", " cvlib serve "),
    "by_queue": ("cvlib queue run", " cvlib queue run "),
    "by_unknown": ("another program", "其他程式"),
    "stays": ("training continues without you", "離開後訓練會繼續"),
    "gpu": ("gpu", "gpu"),
    "system": ("system", "系統"),
    "queue": ("queue", "佇列"),
    "run": ("run", "實驗"),
    "command": ("command", "指令"),
    "cores": ("{n} cores", "{n} 核心"),
    "memory": ("memory", "記憶體"), "disk": ("disk", "磁碟"), "cpu_history": ("CPU history", "CPU 歷史"),
    "no_gpu": ("no NVIDIA GPU found: jobs run on the CPU", "找不到 NVIDIA GPU：工作在 CPU 上執行"),
    "gpu_free": ("free", "閒置"), "gpu_reserved": ("reserved", "保留不用"),
    "gpu_others": ("in use by {who}: gets no job", "{who} 使用中：不分配"),
    "someone": ("others", "其他人"),
    "counts": ("{running} running · {queued} waiting", "執行 {running} · 等待 {queued}"),
    "name": ("name", "名稱"),
    "status": ("status", "狀態"),
    "progress": ("progress", "進度"),
    "metric": ("metric", "指標"),
    "queued": ("waiting", "等待"), "running": ("running", "執行中"), "paused": ("paused", "已暫停"),
    "done": ("done", "完成"), "failed": ("failed", "失敗"), "cancelled": ("cancelled", "已取消"),
    "pausing": ("pausing", "暫停中"), "cancelling": ("stopping", "取消中"),
    "no_jobs": ("No experiments yet. First time here? Type /guide", "還沒有實驗。第一次使用？輸入 /guide"),
    "no_run": ("Select an experiment in the queue", "在佇列選一個實驗"),
    "no_metrics": ("no measurements yet", "還沒有數據"), "no_log": ("the log is empty", "沒有日誌"),
    "waiting_gpu": ("waits for {n} free GPU(s)", "等待 {n} 張空閒的 GPU"),
    "train_loss": ("training loss", "訓練 loss"), "val": ("validation {name}", "驗證 {name}"),
    "best": ("best", "最佳"), "paper": ("paper", "論文"), "left": ("{t} left", "剩餘 {t}"),
    "epoch": ("epoch", "epoch"),
    "select": ("select", "選擇"),
    "pause": ("pause", "暫停"),
    "resume": ("resume", "續跑"),
    "cancel": ("cancel", "取消"),
    "priority": ("priority", "優先順序"), "details": ("details", "詳細"), "log": ("log", "日誌"),
    "k_command": ("command", "指令"), "k_panel": ("panels", "面板"), "k_new": ("new", "新實驗"),
    "k_compare": ("compare", "比較"),
    "k_theme": ("colours", "配色"),
    "k_help": ("help", "說明"),
    "k_quit": ("quit", "離開"),
    "k_complete": ("complete", "補完"), "k_run": ("run", "執行"), "k_close": ("close", "關閉"),
    "k_scroll": ("scroll", "捲動"), "k_follow": ("follow the log", "跟著最新的一行"),
    "k_next": ("next", "下一步"), "k_back": ("back", "上一步"),
    "k_mark": ("mark", "標記"),
    "prompt": ("Type / for the commands", "輸入 / 列出指令"),
    "small": ("The terminal is too small: at least 80 × 24, now {w} × {h}", "終端太小：至少要 80 × 24，目前 {w} × {h}"),
    "sure_cancel": ("Cancel job {id} ({name})?", "要取消工作 {id}（{name}）嗎？"),
    "yes": ("Yes", "是"), "no": ("No", "否"),
    "unknown": ("unknown command {name}; /help lists them", "沒有 {name} 這個指令；/help 列出全部"),
    "usage": ("usage: {text}", "用法：{text}"),
    "bad_id": ("'{text}' is not a job number", "「{text}」不是工作編號"),
    "need_job": ("which job? Select one or give its number", "哪個工作？請選一個或輸入編號"),
    "added": ("queued job {id}: {name}", "已排入工作 {id}：{name}"),
    "added_many": ("queued {n} jobs: {first}–{last}", "已排入 {n} 個工作：{first}–{last}"),
    "warning": ("warning: {text}", "注意：{text}"),
    "job_now": ("job {id}: {status}", "工作 {id}：{status}"),
    "priority_now": ("job {id}: priority {n}", "工作 {id}：優先順序 {n}"),
    "working": ("working …", "處理中 …"),
    "theme_now": ("colours: {name}", "配色：{name}"), "lang_now": ("language: English", "語言：繁體中文"),
    "no_recipe": ("no recipe '{name}'; Tab completes its name", "沒有配方「{name}」；按 Tab 可補完名稱"),
    "wrote": ("wrote {path}", "已寫入 {path}"),
    "nothing_to_compare": ("no finished experiment to compare", "沒有已完成的實驗可以比較"),
    "compare": ("Comparison", "比較"), "task": ("task", "任務"), "params": ("params", "參數量"),
    "model": ("model", "模型"), "recipe": ("recipe", "配方"), "weights": ("weights", "權重"),
    "output_ok": ("finished", "完成"), "output_failed": ("ended with code {code}", "以代碼 {code} 結束"),
    "new_title": ("New experiment", "新實驗"),
    "new_task": ("1  Task", "1  任務"), "new_recipe": ("2  Model recipe", "2  模型配方"),
    "new_data": ("3  Data", "3  資料"),
    "new_settings": ("4  Training", "4  訓練設定"),
    "new_job": ("5  Job", "5  工作"),
    "data_recipe": ("as the recipe says", "使用配方的設定"),
    "data_missing": ("not found: {path}", "找不到：{path}"),
    "data_found": ("found: {path}", "已找到：{path}"),
    "epochs": ("epochs", "epochs"), "batch": ("batch", "batch"), "lr": ("learning rate", "學習率"),
    "other_sets": ("other settings, e.g. data.img_size=640", "其他設定，例如 data.img_size=640"),
    "gpus": ("GPUs", "GPU 數"), "start": ("Queue it", "排入佇列"), "back": ("Close", "關閉"),
    "checking": ("checking the recipe …", "正在檢查配方 …"),
    "not_number": ("{field}: '{text}' is not a number", "{field}：「{text}」不是數字"),
    "pick_recipe": ("choose a recipe", "請選一個配方"),
    "filter_now": ("showing: {what}", "顯示：{what}"), "all": ("all", "全部"),
    "help_title": ("Help", "說明"), "help_keys": ("Keys", "快捷鍵"), "help_commands": ("Commands", "指令"),
    "help_mouse": ("The mouse works too. To select text with it, hold Shift.",
                   "也可以用滑鼠。要用滑鼠選取文字，請按住 Shift。"),
    "needs_value": ("{option} needs a value", "{option} 需要一個值"),
    "active": ("active", "進行中"),
    "marked": ("{n} marked for comparison", "已標記 {n} 個來比較"),
    "filter": ("type to filter", "輸入文字篩選"),
    "data_snapshot": ("snapshot {name} of dataset {dataset} ({train} + {val} images)",
                      "資料集 {dataset} 的快照 {name}（{train} + {val} 張）"),
    "data_path": ("other files …", "其他檔案 …"),
    "data_train": ("training annotations (.json)", "訓練標註（.json）"),
    "data_train_dir": ("training images (folder)", "訓練圖片（資料夾）"),
    "data_val": ("validation annotations (.json)", "驗證標註（.json）"),
    "data_val_dir": ("validation images (folder)", "驗證圖片（資料夾）"),
    "name_field": ("name", "名稱"),
    "weights_field": ("start weights (empty: as the recipe says)", "起始權重（空白：照配方）"),
    "overview": ("Overview", "確認"),
    "unchanged": ("recipe: {value}", "配方：{value}"),
    "more": ("{n} more", "還有 {n} 個"),
    # commands
    "c_new": ("queue an experiment step by step", "逐步建立並排入一個實驗"),
    "c_try": ("send one batch through a training first", "先用一批資料試跑訓練"),
    "try_ok": ("one batch went through: ready to train", "一批資料順利跑完，可以開始訓練"),
    "try_bad": ("this will not train: {text}", "這樣無法訓練：{text}"),
    "c_train": ("queue a training", "排入訓練"), "c_eval": ("queue an evaluation", "排入評估"),
    "c_predict": ("queue inference on an image or video", "對圖片或影片推論"),
    "c_bench": ("queue a size and speed measurement", "量測大小與速度"),
    "c_export": ("queue an ONNX export", "匯出 ONNX"),
    "c_analyze": ("how models behave: disturbances, features, pictures", "分析模型：抗干擾、特徵分布、並排對照"),
    "c_scene": ("photos with cameras for 3-D work: import, estimate, check, split", "3D 場景：照片與相機"),
    "c_study": ("several seeds, ablations and their tables", "多個隨機種子、消融實驗與表格"),
    "c_sweep": ("queue one training per combination of values", "多組參數一次排入"),
    "c_external": ("evaluate a model from outside cvlib: its predictions or its ONNX file",
                   "評測外部模型：匯入預測結果或執行 ONNX"),
    "external": ("[ext]", "[外部]"),
    "c_queue": ("show all, active, done or failed jobs", "篩選佇列：全部、進行中、完成、失敗"),
    "c_pause": ("pause a job", "暫停工作"),
    "c_resume": ("continue a job", "續跑工作"),
    "c_cancel": ("cancel a job", "取消工作"),
    "c_priority": ("move a waiting job; higher runs first", "調整優先順序，數字大的先跑"),
    "c_watch": ("curves of a job", "看工作的曲線"), "c_log": ("log of a job", "看工作的日誌"),
    "c_guide": ("the first steps: data, model, training, comparison", "第一次使用的步驟：資料、模型、訓練、比較"),
    "guide_intro": ("From data to a comparison in four steps. Type each command below.",
                    "四個步驟，從資料到比較。照著輸入下面的指令即可。"),
    "guide_1": ("Make a dataset", "準備資料集"),
    "guide_1_how": ("/data practice                  a small labelled one to try with\n"
                    "/data new cars --labels car     your own; then\n"
                    "/data add-images ID FOLDER      its pictures, and their labels with\n"
                    "/data import ID FILE --format coco    (or label in the desktop app)",
                    "/data practice                  先用內建的小型練習資料\n"
                    "/data new cars --labels car     用自己的：建立後接著\n"
                    "/data add-images 編號 資料夾    加入圖片，再匯入標註\n"
                    "/data import 編號 檔案 --format coco    （或在桌面 APP 裡標註）"),
    "guide_2": ("Choose a model and queue the training", "選擇模型並排入訓練"),
    "guide_2_how": ("/data ls                        the number of your dataset\n"
                    "/data train 1 yolox_synthetic_smoke   tiny: minutes on a CPU\n"
                    "/models                         all models; /modules for your own code",
                    "/data ls                        查看資料集編號\n"
                    "/data train 1 yolox_synthetic_smoke   很小，CPU 幾分鐘跑完\n"
                    "/models                         所有模型；自己寫的用 /modules"),
    "guide_3": ("Watch it train", "觀看訓練"),
    "guide_3_how": ("/watch {id}                        curves and time left; you can close the terminal meanwhile",
                    "/watch {id}                        曲線與剩餘時間；期間可以關閉終端機"),
    "guide_4": ("Compare", "比較結果"),
    "guide_4_how": ("/compare {id} yolox_s_coco         beside a published model, with what differs\n"
                    "/data train 1 RECIPE            train another model, then compare both",
                    "/compare {id} yolox_s_coco         和論文模型並排，並列出條件差異\n"
                    "/data train 1 配方              再訓練另一個模型，然後比較兩者"),
    "guide_end": ("Every command: /help", "所有指令：/help"),
    "c_compare": ("compare experiments and paper numbers", "並排比較實驗和論文數字"),
    "c_data": ("projects and datasets: list, import, export, snapshot", "專案與資料集：清單、匯入、匯出、快照"),
    "c_models": ("built-in models and their published results", "內建模型與論文數字"),
    "c_modules": ("your own nn.Module files: list, add, remove, check", "自己的模組：清單、加入、移除、檢查"),
    "own_modules": ("own modules", "我的模組"),
    "c_weights": ("official weights: list, fetch", "官方權重：清單、下載"),
    "c_gpu": ("GPUs and who uses them", "GPU 與使用者"),
    "c_service": ("the background service: status, start, stop", "背景服務：狀態、啟動、停止"),
    "c_theme": ("change the colours", "更換配色"), "c_lang": ("change the language", "切換語言"),
    "c_help": ("keys and commands", "快捷鍵與指令"), "c_exit": ("leave; jobs keep running", "離開，工作會繼續"),
}
LANGS = {"en": 0, "zh-TW": 1}


def system_language() -> str:
    for var in ("LC_ALL", "LC_MESSAGES", "LANG"):
        if value := os.environ.get(var):
            return "zh-TW" if value.lower().startswith("zh") else "en"
    return "en"


class Translator:
    def __init__(self, lang: str) -> None:
        self.lang = lang if lang in LANGS else "en"

    def __call__(self, key: str, **values: object) -> str:
        text = TEXTS[key][LANGS[self.lang]]
        return text.format(**values) if values else text
