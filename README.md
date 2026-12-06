# Driver Monitoring System

本專題使用 YOLOv8 偵測睜眼、閉眼與打哈欠，使用 MobileNetV3 辨識駕駛分心動作，並將判斷結果整合至預警邏輯與監測介面。

## 準備本機資料

每位組員先複製專案，再於專案根目錄執行以下 PowerShell 指令，建立本機資料夾。

```powershell
New-Item -ItemType Directory -Force -Path datasets/State_Farm, datasets/Eyes_Yawning, weights, runs, results
```

| 資料夾 | 用途 |
| --- | --- |
| `datasets/State_Farm/` | State Farm 駕駛影像及分類標註 |
| `datasets/Eyes_Yawning/` | 睜眼、閉眼、打哈欠的影像及 YOLO 標註 |
| `weights/` | 模型權重與部署檔 |
| `runs/`、`results/` | 訓練紀錄與實驗輸出 |

各自取得資料集，將壓縮檔、解壓後的影像與標註都放在對應的資料夾。Git 會忽略上表中的目錄。程式請以專案根目錄為基準組合路徑，避免寫入個人電腦的磁碟代號。

## 程式分工

| 路徑 | 工作 |
| --- | --- |
| `src/fatigue/` | 眼嘴偵測與疲勞判斷 |
| `src/distraction/` | 分心動作分類 |
| `src/warning/` | 事件時間窗及預警規則 |
| `src/ui/` | 即時監測介面與視覺化 |
| `training/`、`configs/` | 訓練腳本及可共用的設定 |
| `docs/` | 測試方法與專題文件 |

## 協作流程

每項工作從最新的 `main` 開一個分支。以下以分心辨識為例。

```powershell
git switch main
git pull --ff-only
git switch -c feature/distraction
```

完成修改後，檢查暫存清單，再提交並推送分支。

```powershell
git add src/distraction
git diff --cached --name-only
git commit -m "新增分心辨識功能"
git push -u origin feature/distraction
```

在 GitHub 建立合併到 `main` 的 Pull Request，註明修改內容與測試方式，請組員確認後合併。
