# Git 操作與團隊協作指南

本專案以 `main` 保存已整合的版本。接手既有功能時先找原分支，新功能才從最新的 `main` 開分支。完成後用 Pull Request（PR）讓組員檢查修改並合併。

## 第一次加入專案

1. 用受邀的 GitHub 帳號[接受協作邀請](https://github.com/JackyHongLC/Driver-Monitoring-System/invitations)。公開專案可直接下載，推送分支則需要寫入權限。
2. 已有連接此儲存庫的 `Final Project` 資料夾時，直接在該資料夾開啟 PowerShell，跳到下一段。首次下載時，在想存放專案的**上層資料夾**執行以下指令。

```powershell
git clone https://github.com/JackyHongLC/Driver-Monitoring-System.git "Final Project"
cd "Final Project"
```

在專案根目錄確認遠端位置，並建立本機資料夾。以下指令可重複執行。

```powershell
git remote -v
New-Item -ItemType Directory -Force -Path datasets/State_Farm, datasets/Eyes_Yawning, weights, runs, results
```

`origin` 應指向 `JackyHongLC/Driver-Monitoring-System`。每台電腦各自準備資料，程式以專案根目錄為基準讀取檔案。

| 本機路徑 | 放置內容 |
| --- | --- |
| `datasets/State_Farm/` | 分心駕駛影像與分類標註 |
| `datasets/Eyes_Yawning/` | 睜眼、閉眼、哈欠影像與 YOLO 標註 |
| `weights/` | 訓練權重、ONNX 與 TensorRT 模型 |
| `runs/`、`results/` | 訓練紀錄、推論結果與測試影片 |

上述目錄由 `.gitignore` 排除。若要分享模型，可透過團隊共用空間提供檔案，並在 PR 註明模型版本、檔名和放置位置。

## 三人怎麼接手

從 [README 的功能表](README.md) 找程式入口。期中分工可調整，提交作者只代表歷史貢獻。每次按實際任務決定誰改、誰接收結果。可在分支交接或 PR 用一行說清楚。

> 本次接手人或待認領 ｜ 要改的檔案 ｜ 交給哪個模組 ｜ 如何驗證 ｜ 分支或 PR

只改模組內部且輸出相容時，照常開發和測試即可。遇到以下情況再協調。

| 時機 | 要確認什麼 |
| --- | --- |
| 兩人正在改同一檔案 | 先核對分支與改動範圍，決定拆開修改或由一人整合 |
| 要改共用輸入或輸出 | 列出舊值、新值和受影響的使用端。附一筆範例，說明舊版能否繼續讀取 |
| 要串接、換人或合併 | 留下提交編號、測試命令、尚未驗證的項目。接手者用相同輸入重跑 |

例如調整分心模型內部權重，可沿用原單幀輸出。若要改時間單位，先與預警和事件紀錄的接手者確認，避免同一段閉眼時間被算錯。

## 日常開發流程

以下以分心分類為例。GitHub Desktop 和 PowerShell 擇一操作即可。

### 使用 GitHub Desktop

1. **開啟專案**。選擇 **File → Add local repository**，指定已下載的 `Final Project`。首次下載也可選 **File → Clone repository**。
2. **同步分支**。按 **Fetch origin**。接手分心分類時從 **Current branch** 選取既有的 `feature/distraction`，有更新時按 **Pull origin**。開新功能才切回最新的 `main`，用 **New branch** 取新名稱。
3. **提交修改**。在 **Changes** 勾選這次要交的程式，逐檔確認差異，填寫 **Summary**，再按 **Commit to feature/distraction**。這一步會先把版本存在本機。
4. **推送分支**。首次按 **Publish branch**，後續按 **Push origin**。接著到 GitHub 開啟 PR。

### 使用 PowerShell

**開始新工作。** 先看 `git status`，若還有未提交的修改，先在原分支完成提交或暫存工作，再切換分支。

```powershell
git status
git switch main
git pull --ff-only
git switch -c feature/new-task
```

**接手現有工作。** 以下以已推送的分心分支為例，省略上面的新分支步驟。

```powershell
git fetch origin
git switch feature/distraction
git pull --ff-only
```

上面的 `git pull` 適用於已推送且設定好上游的分支。若尚未首次推送，切換分支後即可繼續修改。

**完成修改並測試後。** 依實際工作替換路徑和提交說明，先核對即將提交的檔案，再推送。

```powershell
git status
git add -- src/distraction/
git diff --cached --name-only
git diff --cached
git commit -m "新增分心動作分類與類別對照"
git push -u origin feature/distraction
```

首次推送的 `-u` 會建立本機與遠端分支的對應。後續每次修改都要重新執行 `git add`、檢查及 `git commit`，再用 `git push` 更新同一個 PR。

## 提出 PR 與整合

當成果可以獨立使用、其他模組需要它，或準備聯合展示時，再評估是否合併。逐個分支列出要合到哪裡、能解決什麼、已測與未測項目，以及相依或衝突。檢查待合併的提交歷史，尤其留意本機路徑、權重和影像。即使 Git 能自動合併，仍需測試模組是否接得起來。待團隊確認後再合併。

1. 前往 [Pull requests](https://github.com/JackyHongLC/Driver-Monitoring-System/pulls)，選 **New pull request**。確認 **base** 為 `main`，**compare** 為自己的功能分支。
2. 在 **Files changed** 核對差異。這是公開專案，請檢查是否含有訓練影像、個人資料、金鑰或私人分享連結。
3. 說明改了什麼、如何測試、實際結果，以及是否需要新權重或套件。請另一位組員確認後合併。
4. 合併後，在各自電腦切回 `main` 並同步最新版本。

```powershell
git switch main
git pull --ff-only
```

## 常見狀況

| 狀況 | 處理方式 |
| --- | --- |
| 不確定資料集會不會被提交 | 執行 `git check-ignore -v datasets/State_Farm/train/example.jpg`，應顯示符合的忽略規則。再用 `git diff --cached --name-only` 確認提交清單。 |
| 檔案誤加到暫存區，尚未提交 | 執行 `git restore --staged -- 檔案路徑`，本機檔案會保留。把資料移到對應的忽略目錄。 |
| 推送出現 403 | 確認目前登入的是受邀帳號、已接受邀請，且 `git remote -v` 指向本專案。 |
| PR 顯示合併衝突 | 在功能分支提交手上的修改後，執行 `git fetch origin` 和 `git merge origin/main`。與修改同檔案的組員確認內容，解決衝突後再加入檔案、提交並推送。若要取消這次進行中的合併，可用 `git merge --abort`。 |
