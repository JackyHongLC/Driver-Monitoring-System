# MobileNetV3 駕駛分心辨識

第一階段用車內側拍 RGB 畫面辨識十種動作，先以未見過的駕駛人做驗證，再用預定安裝位置拍攝的影片檢查視角差異。單幀分類只提供觀測值，警示與解除由預警模組累積時間後決定。

## 跨電腦開發

以下命令取得本次雙路整合版本。PR 合併後請將分支名稱換成 `main`。原本的 `feature/distraction` 保留分心模組的開發歷史。

```sh
git clone -b integration/dual-camera https://github.com/JackyHongLC/Driver-Monitoring-System.git
cd Driver-Monitoring-System
```

已下載時先用 `git status` 確認自己的修改已保存，再執行以下指令。若兩台電腦各有新提交，快轉會停止，請保留兩邊的工作並比對提交。

```sh
git fetch origin
git switch integration/dual-camera
git pull --ff-only
git rev-parse HEAD
```

兩台電腦各自複製專案並建立環境。開發機用 GTX 1060 進行小規模驗證；RTX 4060 用於全量訓練與比較。訓練前在兩台電腦分別執行 `git rev-parse HEAD` 確認程式版本，記錄資料版本、類別表、種子與訓練參數。透過 Git 交換程式及文件，依資料來源授權管理樣本與權重。

### 已訓練的側拍權重

[distraction-sam-dd-20261211.pt](../weights/distraction-sam-dd-20261211.pt) 是使用 SAM-DD 側拍影像訓練的 MobileNetV3-Small，供課程研究使用。檔案含模型參數、類別表名稱、代碼與中文標籤。原始訓練檔 `best.pt` 另留本機，只有原始檔能用下方的 `training.evaluate_distraction` 重建訓練分割。

在專案根目錄核對 SHA-256，再把範例路徑換成自己的側拍影像。正面 YOLO 的 `best.pt` 可依[雙路權重說明](../README.md#換機後核對雙路權重)一同檢查。

```powershell
$model = 'weights/distraction-sam-dd-20261211.pt'
python -S -m src.check_weights --distraction $model
if ($LASTEXITCODE -ne 0) { throw '請核對分心權重版本' }
python -m src.distraction $model 'data/side.jpg'
```

使用訓練程式 `d4e2801`，分類層 5 輪，微調第 18 輪早停，依驗證 macro F1 選中微調第 12 輪。選模用的 6 位 Tester 共 8,279 張影像，準確率 89.13%、macro F1 0.7994、正常駕駛單幀誤報率 1.76%。同一推論檔在 RTX 4060 重測答對 7,379 張，重現原混淆矩陣。兩套 CPU 環境均答對 7,378 張，準確率 89.12%、macro F1 0.7991。

### Val 獨立評估

固定上述權重後，使用原始 RGB ZIP 中未參與訓練或選模的 14 組 Val 側拍。RTX 4060 答對 11,516 / 14,336 張，**準確率 80.33%、macro F1 0.7479**。6,371 張正常駕駛影像中有 669 張被判成其他動作，單幀誤報率 **10.50%**，其中 501 張被判成低頭。相鄰影格可能高度相似，實際警示次數仍要以連續錄影和預警計時器驗證。

| 類別 | Tester 選模召回率 | Val 召回率 | Val 正確張數 / 該類張數 |
| --- | ---: | ---: | ---: |
| sam0 正常駕駛 | 98.24% | 89.50% | 5,702 / 6,371 |
| sam1 喝水 | 84.47% | 68.05% | 786 / 1,155 |
| sam2 左手講電話 | 94.85% | 76.20% | 762 / 1,000 |
| sam3 右手講電話 | 98.49% | 76.39% | 770 / 1,008 |
| sam4 左手傳訊息 | 83.33% | 86.71% | 887 / 1,023 |
| sam5 右手傳訊息 | 40.38% | 60.56% | 668 / 1,103 |
| sam6 整理頭髮 | 76.32% | 76.76% | 568 / 740 |
| sam7 調整眼鏡 | 29.28% | 57.12% | 317 / 555 |
| sam8 伸手到後座 | 87.95% | 78.29% | 476 / 608 |
| sam9 低頭 | 62.85% | 75.03% | 580 / 773 |

調整眼鏡有 93 張被判成右手講電話，右手傳訊息有 176 張被判成喝水。後續用訓練組及選模驗證組分析這些混淆，另以實拍驗收。若依 Val 結果調整模型或門檻，須另留新資料做獨立測試。

重現時準備原始 RGB ZIP 和[全量轉換檔](#sam-dd-側拍全量訓練)。在專案根目錄執行下列命令。使用 CPU 時改成 `--device cpu`，報告請用新檔名。

```powershell
python -m training.evaluate_sam_dd --data 'datasets/SAM-DD/SAM-DD(RGB).zip' --tester datasets/SAM-DD/sam-tester-side-full.zip --device cuda --report results/sam-val.json
```

程式會驗證已發布權重和 Tester 分割雜湊。Val 影像沿用訓練時的 JPEG 縮圖流程，暫存檔結束後關閉刪除。全部 36,839 張 Tester 與 Val 間未發現重複的駕駛代碼或內容完全相同的轉換檔。此檢查無法排除不同代碼對應同一人或近似影像。換機時比對報告的 `tester_val_sha256`，本次為 `e40939b79b0b8b802cd568710c993b7be60b563c16babc51103d5431c51e7dae`。報告的 `metrics.confusion` 以列表示真值、欄表示預測，依 sam0 到 sam9 排列。

### Tester 分心計時前的單幀分析

要看分心分類如何影響預警，先用[全量 Tester 轉換檔](#sam-dd-側拍全量訓練)和已發布權重執行下列命令。程式核對權重與分割雜湊，只在 6 位 Tester 的選模驗證組做一次推論，不讀取 Val。使用 CPU 可改成 `--device cpu`。報告需用新檔名。

```powershell
python -m training.analyze_tester --tester datasets/SAM-DD/sam-tester-side-full.zip --min-score 0.7 --device cuda --report results/tester-signals.json
```

程式與[預警計時器](../src/warning/replay.py)共用單幀判斷。低於門檻為未知，達到門檻後，正常駕駛會清除分心計時，其他九類都算分心。辨識成另一種分心動作時，計時仍可延續。下表沿用試跑示例門檻 0.7，未調整系統門檻。

| 真實動作 | 總張數 | 判為分心 | 判為正常 | 未知 | 其中動作辨識正確 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 正常駕駛 | 4,888 | 47 | 4,742 | 99 | 4,742 |
| 右手傳訊息 | 478 | 183 | 250 | 45 | 179 |
| 調整眼鏡 | 181 | 103 | 18 | 60 | 30 |
| 低頭 | 288 | 163 | 96 | 29 | 162 |

在 RTX 4060 上，加入門檻後，正常駕駛被判為低頭的影格由 51 張降到 28 張。這 28 張中有 25 張來自兩位駕駛。同時，3,391 張真實分心影格中，能送入計時器的分心訊號由 2,781 張降到 2,517 張。右手傳訊息有 52.30% 被判為正常，調整眼鏡有 53 張被判成喝水。只提高信心門檻可能漏掉更多分心動作。

報告的 `baseline` 保留全部最高分預測，`filtered` 套用指定門檻。兩者均提供各類計數與匿名的正常駕駛分組統計。動作正確數已包含在分心或正常欄。影格缺少可靠的連續錄影時間，這些數字無法換算成實際響鈴次數。下一步用同步實拍確認低頭誤判持續多久，以及右手傳訊息時手部是否在畫面內。

### SAM-DD 側拍研究樣本

本次實驗使用 [NTU AutoMan 的 SAM-DD](https://yanghh.io/SAM-DD/) RGB 版本，遵循作者的非商業研究與禁止轉發條款。來源為 Yang 等人，*Quantitative Identification of Driver Distraction: A Weakly Supervised Contrastive Learning Approach*，IEEE T-ITS，2024。類別順序參考 [DriveCLIP 的 SAM-DD 實作](https://github.com/zahid-isu/DriveCLIP/blob/main/notebooks/zero_shot_samdd.ipynb)。

取得作者發布的 RGB ZIP 後，從專案根目錄執行以下指令。先依下節設定 `$python`。已備妥轉換檔可跳過 prepare 指令。

```powershell
$sample = "$env:LOCALAPPDATA\DriverMonitoring\datasets\sam-small.zip"
& $python -m training.prepare_sam_dd "D:\data\SAM-DD(RGB).zip" $sample
& $python -m training.train_distraction --data $sample --profile sam_dd --seed 58 --train-per-class 200 --val-per-class 50 --check-only
& $python -m training.train_distraction --data $sample --profile sam_dd --seed 58 --train-per-class 200 --val-per-class 50 --epochs 5 --fine-tune-epochs 2 --batch-size 8
```

新版先按影格檔名中的數字排序，再抽取連續檔案。即使 ZIP 內的排列順序改變，選樣也相同。請先看檢查結果，預期訓練 2,000 張、驗證 500 張，換機時再核對分割雜湊。若同一組有重複路徑、影格不足或解碼失敗，請檢查來源。程式不會覆蓋已存在的轉換檔。

**重測舊權重時**，優先使用原本的轉換檔。若要重建舊版樣本，請用當時的原始 ZIP，在準備命令最後加上 `--archive-order`，並另選新輸出檔名。這個模式沿用原 ZIP 順序，重新打包後可能選到不同影格。

只取 28 位 Tester 的 side_RGB，按身分切成 22 位訓練、6 位驗證。每類在有該動作的駕駛間平均分配名額，以固定種子抽取每人的一段檔案。Val 資料夾保留。相鄰影格相似，分數僅用於小規模選模。轉換檔含 `profile.txt`，依原始動作順序輸出 sam0 至 sam9，依序為正常駕駛、喝水、左手講電話、右手講電話、左手傳訊息、右手傳訊息、整理頭髮、調整眼鏡、伸手到後座、低頭。推論時依權重內的標籤表解析，部署時將 summary.json 的 codes 和 labels 隨對應 ONNX 保存。

### SAM-DD 側拍全量訓練

沿用上節的資料授權、十類標籤與駕駛人分割。`--full` 納入全部 28 位 Tester 的 `side_RGB`，排除正面影格，保留 Val 供日後獨立評估。請使用下方選好的 `$python`。已有完整轉換檔時跳過第一個 Python 命令。全量模式不要加每類上限或 `--archive-order`。

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'runs\torch-cache'
$full = 'datasets/SAM-DD/sam-tester-side-full.zip'
& $python -m training.prepare_sam_dd 'datasets/SAM-DD/SAM-DD(RGB).zip' $full --full
$split = 'e7904b3fbf0defa329100885c1181b079024a81b1b5a8f054badca454357db23'
& $python -m training.train_distraction --data $full --profile sam_dd --seed 58 --expect-split $split --check-only
```

本次訓練組有 22 位駕駛、28,560 張，驗證組有 6 位駕駛、8,279 張。檢查未發現同一位駕駛或內容完全相同的影像檔跨組。分割雜湊包含轉換後的 JPEG，本次使用 Pillow 10.3.0。若驗證失敗，先核對原始 ZIP、轉換模式、Pillow 與 JPEG 編碼版本。下列命令會啟動一輪新實驗，已有程序時請勿重跑。

```powershell
& $python -u -m training.train_distraction --data $full --profile sam_dd --seed 58 --expect-split $split --batch-size 64 --epochs 5 --fine-tune-epochs 30 --selection macro_f1 --patience 6 --class-weight sqrt
```

正常駕駛占訓練組 17,005 張，最少的調整眼鏡只有 617 張。`sqrt` 依訓練組各類張數計算權重，公式為「平均類別張數除以該類張數，再開平方根」。驗證保留原始分布且損失不加權。分類層先跑 5 輪，再載入最佳權重微調全網路，最多 30 輪。微調期間連續 6 輪未超過本階段最高驗證 macro F1 就早停。兩階段共用一份 `best.pt`，macro F1 相同時選驗證損失較低者。

`summary.json` 的 `phase`、`epoch` 和 `validation` 對應最佳模型，`last_phase` 與 `last_epoch` 對應最近完成的一輪。`run_status` 會記錄 `running`、`early_stopped` 或 `complete`。若程序中斷，摘要可能仍顯示 `running`，請對照程序與日誌。重測時把下方的 `$sample` 設為 `$full`。這組驗證分數用於選模，獨立測試仍須另做。

## 本機執行

以下 PowerShell 指令從專案根目錄執行。已建立專題環境時，每次開啟 PowerShell 只需要先設定這個變數。

```powershell
$python = "$env:USERPROFILE\.venvs\driver-monitoring\Scripts\python.exe"
```

其他電腦首次建立環境時，可使用 Python 3.12。以下安裝範例適用於 Windows 和支援 CUDA 11.8 的 NVIDIA 顯卡。CPU 版本將安裝網址末段的 `cu118` 改為 `cpu`。

```powershell
py -3.12 -m venv "$env:USERPROFILE\.venvs\driver-monitoring"
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
& $python -m pip install -r requirements-distraction.txt
```

### 1. 準備與檢查 State Farm 資料

使用前核對 [Kaggle 競賽條款](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/rules) 的用途和期間限制。具備對應使用權時，可從 [官方資料頁](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data) 取得資料。以下兩種方式擇一即可。

- 將單一官方 ZIP 放入 `datasets/State_Farm/`，支援內含 `imgs.zip` 的版本。
- 解壓後在同一層放置 `driver_imgs_list.csv` 和 `imgs/train/c0/` 至 `imgs/train/c9/`。也支援省略 `imgs/` 這一層。

```powershell
& $python -m training.train_distraction --check-only
```

若使用其他位置，檢查和訓練指令都可加上 `--data "D:\data\state-farm-distracted-driver-detection.zip"`。從雲端磁碟訓練時，先將 ZIP 設為離線可用，或以本機 SSD 的檔案作為輸入。

程式檢查 CSV 欄位、重複檔名和每列對應的檔案。按 `subject` 分組，以預設種子 58 留出約 20% 駕駛人做驗證。驗證分數用於選模型，Kaggle 無標籤的 test 影像不參與訓練或選模。

**換電腦時核對同一批樣本。** `--check-only` 會讀取所有入選影像的檔案內容，另從訓練與驗證各解碼一張。輸出的 JSON 列出抽樣後兩組的駕駛人數、各類張數和一組共用的 `sha256`。若已訓練，可從新版 `summary.json` 的 `split.sha256` 取得相同欄位。交接時提供這串值與原命令，資料和完整報告依授權留在本機。

```powershell
$expected = Read-Host "貼上原電腦的分割 SHA-256"
& $python -m training.train_distraction --check-only --expect-split $expected
```

以上使用 State Farm 預設設定。兩台電腦須沿用同一類別表、種子與抽樣上限。使用 SAM-DD 時，請在上方檢查命令加上 `--data $sample --profile sam_dd --seed 58 --train-per-class 200 --val-per-class 50`。也可直接在訓練命令加上 `--expect-split $expected`，不符時會在載入模型前停止。

雜湊涵蓋類別表、分組、順序、駕駛代碼、標籤、檔名與影像位元組。換目錄或改用 ZIP 不影響結果。訓練和檢查都會攔下跨組重複的駕駛代碼或完全相同的影像檔。重新壓縮或相鄰影格可能仍很相似，需另行檢視。資料一致也無法保證不同軟硬體訓練出的權重完全相同。

### 2. 訓練與評估

下方為 State Farm 全量模式。開發機在指令後加 `--train-per-class 200 --val-per-class 50`，先分駕駛人再按類別輪流抽取不同人的影像。SAM-DD 使用前述專用指令。每次最佳結果寫入 `summary.json`，包括 macro F1、逐類召回率與正常駕駛被分為其他類別的比例。這是單幀誤判率，實際警示次數須以時間窗測試。

```powershell
& $python -m training.train_distraction --epochs 5 --batch-size 8
```

首次會下載 ImageNet 預訓練權重。預設凍結特徵層，以 AdamW、學習率 0.001 訓練分類層。進度顯示 `encoding` 時會先將每張圖片的特徵計算一次並暫存在記憶體，後續各輪重用這些特徵。若要比較微調效果，在同一訓練指令加上 `--fine-tune-epochs 2`，第二階段會載入第一階段最佳權重，重新讀取影像並以 0.00001 微調全網路。顯示記憶體不足時可把批次降至 4。

每次訓練預設建立獨立的 `runs/distraction/日期-時間/`。其中 `metrics.jsonl` 逐輪記錄 loss、accuracy、macro F1 與混淆矩陣（列為真值、欄為預測）。`best.pt` 預設依驗證準確率選模，可用 `--selection macro_f1` 改為依各類 F1 的平均值選模，平手時選驗證損失較低者。核對各類召回率和正常駕駛誤報，尤其注意訓練與驗證的落差。

#### 換機後重測最佳權重

在另一台電腦準備同一版程式、原資料和可信的 `best.pt`。下例使用轉換後的 SAM-DD ZIP，請將 `$sample` 設為本機檔案位置。State Farm 可改用原 ZIP 或解壓目錄，使用預設資料夾時可省略 `--data $sample`。

```powershell
& $python -m training.evaluate_distraction weights/best.pt --data $sample --report results/validation.json
$LASTEXITCODE
```

程式從權重讀出類別表、種子、抽樣上限及批次大小，核對兩組資料後只在 CPU 重跑驗證集。無須重新訓練。報告包含權重 SHA-256、分割統計、原始與本次混淆矩陣、準確率、macro F1、各類召回率和正常駕駛單幀誤報率。重跑請換新報告檔名。

| 結束碼 | 判讀 |
| --- | --- |
| 0 | 分割雜湊及混淆矩陣均相同。矩陣相同仍可能有個別影像的預測不同。 |
| 1 | 已保存報告。若 `split_verified` 為假，舊權重缺少分割雜湊。若 `confusion_matches` 為假，對照 `original_confusion` 和 `validation.confusion` 找出變動的類別。 |
| 2 | 分組、參考紀錄或檔案有誤，請先查看錯誤訊息。 |

這批驗證資料曾用於選模，重測結果只用來核對原次實驗。新駕駛、實拍視角及板端表現仍需獨立測試。

### 3. 單張推論與匯出

將下列範例路徑換成實際的權重和本機照片。只想看分類結果時可省略 `--export-onnx`。

```powershell
& $python -m src.distraction "runs/distraction/日期-時間/best.pt" "results/frame.jpg" --export-onnx
```

同目錄的 `best.onnx` 使用 opset 17，輸入 `image` 為 float32、形狀 [1, 3, 224, 224]。輸出 `logits` 形狀為 [1, 10]，沿類別軸做 softmax 得到分數。匯出時檢查模型結構並用同張照片比對 PyTorch 和 ONNX Runtime 的輸出。Jetson 上需另建 TensorRT FP16 引擎及量測延遲。

匯出先在暫存目錄用實際推論程式檢查模型與清單。最高分類不同或任一 logit 超出下節門檻時，指令回傳 2，列出兩個類別和最大絕對差，保留原檔。若替換清單失敗，程式會還原舊模型或移除首次匯出的新檔。若還原也受阻，保留錯誤訊息所列的 `previous-*.onnx`，解除檔案鎖定後按原檔名放回，依第 5 節核對雜湊。兩個檔案分開替換，請勿同時匯出到相同位置，中途斷電後也要重驗。

### 4. 在電腦上用同一批影像比對 PyTorch 和 ONNX

將一組固定、獲授權的影像放到 `results/check-images/`，盡量涵蓋各類動作。工具會讀取子目錄內所有 JPG、JPEG、PNG。以下假設原權重、匯出檔與清單都在 `weights/`。

```powershell
& $python -m src.distraction.compare weights/best.pt weights/best.onnx results/check-images --report results/compare.json
```

程式先核對清單、模型雜湊和內嵌類別表，再將每張影像只做一次前處理，交給兩個 CPU 模型。終端機會列出比對張數、最高分類相同的張數，以及 logits 和機率的最大絕對差。省略 `--report` 可只看摘要。報告檔名已存在時請換新名稱。

- 每張最高分類都相同，且每個 logit 的絕對差都不超過 `0.0001 + 0.0001 × |PyTorch 值|`，才會回傳 0。結果不一致時回傳 1，仍可查看逐張報告。沒有影像、解碼失敗或模型不符時會報錯。
- 換機時先比對兩個模型的 SHA-256，再依 `image_sha256` 找相同照片。若 `input_sha256` 不同，先核對解碼與前處理。它是縮放、正規化後 NCHW 張量的小端序 float32 位元組雜湊。報告依 `codes` 順序保存兩組 logits，留在本機供後續板端比對。
- 這項檢查衡量匯出前後的一致性。辨識準確率需另外使用有標註的跨駕駛驗證集評估。

合成壓力測試發現，已發布的 SAM-DD 權重在全零輸入張量及純色 RGB（124、116、104）影像上，PyTorch CPU 與 ONNX Runtime 的最高分類相同，部分 logits 仍超出上述容許值。全零張量與黑色影像的正規化結果不同。請保留未通過的紀錄，勿將缺幀補成全零張量或放寬門檻。

要在另一台電腦重現純色測試，可在新目錄使用權重副本。兩套已測 CPU 環境都回傳 2，其他版本請記錄實際結果。

```powershell
$trial = New-Item -ItemType Directory -Path "results/export-$([guid]::NewGuid())"
Copy-Item weights/distraction-sam-dd-20261211.pt "$trial/test.pt"
& $python -c "from PIL import Image; import sys; Image.new('RGB',(240,135),(124,116,104)).save(sys.argv[1])" "$trial/solid.png"
& $python -m src.distraction "$trial/test.pt" "$trial/solid.png" --export-onnx
```

### 5. 把分心模型帶到另一台電腦或 Jetson

匯出會在同一目錄產生 `best.onnx` 和 `best.onnx.json`。ONNX 內記錄 `distraction.profile`。JSON 依輸出順序列出代碼和中文名稱，另記錄模型 SHA-256、輸入輸出規格及正規化數值。舊匯出若缺少清單，請用原始權重重新匯出。例子中 `sam1` 是喝水，`c1` 是右手傳訊息，不能只看數字。

1. 在來源電腦確認類別表與訓練紀錄一致。另行記下程式提交編號、模型 SHA-256 和資料集名稱。
2. 依授權透過私人管道將兩個檔案一起複製到目標電腦的 `weights/`。更名時保留 `.onnx` 與 `.onnx.json` 的對應。兩個檔案均由 Git 忽略。
3. 在專案根目錄核對。以下以 Linux 上的 SAM-DD 為例。Windows 可將 `python3` 換成 `python`，State Farm 則用 `--profile state_farm`。

```sh
python3 -m src.distraction.deployment weights/best.onnx --profile sam_dd
```

核對工具只使用 Python 標準函式庫。成功時印出清單，請與來源電腦的雜湊及類別表比對。缺檔、模型雜湊不符、指定類別表不符或清單規格不符時，程式以非零狀態結束。若傳輸或匯出中斷，請重新取得完整的一對檔案。工具信任來源清單，不解析 ONNX 圖或執行推論。

### 6. 在 Jetson Orin Nano 檢查環境

在板子的專案根目錄執行下列指令。只需 Python 3 標準函式庫，不必先帶入權重或安裝電腦端訓練套件。程式讀取本機系統資訊和 `trtexec --help`，不安裝套件、不開攝影機，也不建立引擎。

```sh
python3 -m src.distraction.jetson --report results/jetson.json
```

報告留在本機。重跑請換新檔名，或省略 `--report` 只看終端機。回傳 1 時先看 `review` 列出的項目。回傳 0 表示找到目標平台的裝置樹資訊、Jetson Linux 版本及預計使用的命令選項。仍需另外測試 GPU 與模型。

| 欄位 | 怎麼看 |
| --- | --- |
| `module_ids` | 用裝置樹中的模組編號對照 [NVIDIA 模組表](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/IN/QuickStart.html#jetson-modules-and-configurations)。Orin NX 也能使用 Nano 載板。若編號缺漏或矛盾，請核對實體模組。 |
| `l4t_release`、`packages` | 分開列出 Jetson Linux 和可查到的已安裝套件。缺少 [JetPack 套件](https://docs.nvidia.com/jetson/jetpack/install-setup/index.html)版本時保留未知。 |
| `trtexec` | 從 PATH 或 `/usr/src/tensorrt/bin/` 尋找工具。若說明列出版本，保留原始版本字串。若缺少 `--fp16`，先核對版本。依 [NVIDIA 遷移指南](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/api/migration/tensorrt-10x-to-11x-trtexec.html)，TensorRT 11 已移除此選項，需另行選擇精度轉換方式。 |

### 7. 在目標板建置 TensorRT 引擎

準備第 5 節的 ONNX 和同名清單。以下以 SAM-DD 為例，State Farm 請改用 `--profile state_farm`。先執行檢查，核對來源雜湊、類別表、板型及 `environment.review`。

```sh
python3 -m src.distraction.build_engine weights/best.onnx --profile sam_dd
```

預設只核對清單和本機工具。板型資訊不足時請自行確認執行位置，程式會保留環境提醒。確認後加上 `--build` 和一個尚未存在的輸出目錄。

```sh
python3 -m src.distraction.build_engine weights/best.onnx --profile sam_dd --build results/orin-run-01
```

工具要求 `trtexec` 支援 `--fp16`，並依本機說明選用 `--skipInference` 或舊版 `--buildOnly`。缺少選項就停止。版本差異見 [NVIDIA 命令遷移表](https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-8x-to-10x-trtexec.html)。

| 本機檔案 | 用途 |
| --- | --- |
| `model.engine` | 本次建置的引擎。換板或更換執行環境時重新建置。 |
| `model.engine.json` | 核對來源與引擎的 SHA-256、類別順序、前處理、環境和建置選項。 |
| `model.engine.log` | 查看建置過程。失敗時先查看紀錄，修正後換新目錄重跑。 |

請確認程式成功結束且引擎和清單齊全。這一步允許 TensorRT 選用 FP16，尚未核對各層實際精度或推論結果。接著用第 4 節相同樣本和前處理比對分類與分數，另測暖機後的推論延遲、端到端延遲、FPS 和掉幀。

### 8. 用相同輸入比對 ONNX 和 TensorRT

在電腦端執行下列命令。這會一併完成第 4 節的比對，請用新的輸出目錄。

```powershell
& $python -m src.distraction.compare weights/best.pt weights/best.onnx results/check-images --bundle results/board-inputs
```

確認成功結束且 `reference.json` 的 `passed` 為 `true`，再私下將整個 `results/board-inputs/` 複製到板端相同位置。每個 `.f32` 都是已做前處理的單張影像，可還原畫面。請先確認授權允許換機使用，並將輸入和報告留在 Git 之外。

板端預設只需 Python 標準函式庫和 `trtexec`。請只載入可信的本機引擎，保留第 7 節的同名清單。重跑時換新報告檔名。

```sh
python3 -m src.distraction.compare_engine results/orin-run-01/model.engine results/board-inputs --report results/engine-compare.json
```

工具核對模型來源、類別順序、引擎和每筆輸入的 SHA-256，逐張記錄分類及分數差異。讀取格式參考 [NVIDIA 的輸出範例程式](https://github.com/NVIDIA/TensorRT/blob/release/10.3/samples/common/sampleReporting.cpp#L452-L473)。

要一起驗證雙路推論使用的 TensorRT Python 程式，請在可匯入 `tensorrt` 且 PyTorch 支援 CUDA 的環境加上 `--with-python`。直接執行下方命令即可完成三方比對。

```sh
python3 -m src.distraction.compare_engine results/orin-run-01/model.engine results/board-inputs --with-python --report results/engine-three-way.json
```

程式先逐張執行 `trtexec`，完成後只建立一次 Python 推論環境，逐筆重新核對同一批 `.f32`。報告最上層保留 ONNX 對 `trtexec` 的結果。`python.vs_onnx` 和 `python.vs_trtexec` 分別統計 Python 與另外兩者的最高分類一致筆數、logits 和機率最大絕對差。各筆的 `python` 欄位可回查分類、原始分數與差異。

| 結束碼 | 如何判讀 |
| --- | --- |
| 0 | 每張最高分類相同。仍需檢視 logits 和機率的最大絕對差，FP16 容許差異待確認。 |
| 1 | 任一組最高分類不同。報告仍會保存，可按輸入雜湊對照各端分數。 |
| 2 | 輸入、清單、工具執行或報告寫入有誤，先查看錯誤訊息。 |

這一步直接重用張量。板端影像前處理、真實分類準確率、暖機後延遲和 FPS 需分別測試。

### 9. 量測引擎延遲與 FPS

先核對第 8 節的分類和分數。在目標板上使用同一個可信引擎與輸入目錄，指定新的結果目錄。

```sh
python3 -m src.distraction.benchmark_engine results/orin-run-01/model.engine results/board-inputs --output results/orin-bench-01
```

程式核對引擎與第一張輸入 `000000.f32`，只啟動一次 `trtexec`，每次推論一張，重複使用同一份輸入。預設暖機 1000 毫秒，要求量測 10 秒，可用 `--warmup-ms` 和 `--seconds` 調整。請以報告的實際筆數和時間為準。

成功後讀取 `summary.json`。原始計時在 `times.json`，工具輸出在 `trtexec.log`。換機比較時核對模型、輸入雜湊、板型、工具版本，另記錄供電模式、散熱與背景負載。檔案留在本機。

| 欄位 | 怎麼看 |
| --- | --- |
| `engine_fps` | 暖機後的推論筆數除以實際經過秒數。從第一筆開始傳入算到最後一筆傳回，包含多筆工作重疊的情況。 |
| `timings_ms.computeMs` | GPU 計算時間。各時間欄位都列出平均、最大值與線性插值的 P50、P95、P99。 |
| `timings_ms.latencyMs` | 每筆傳入、計算、傳回所花時間的總和。兩個傳輸分項為 `h2dMs` 和 `d2hMs`。 |

計時格式依 [NVIDIA TensorRT 10.3 的匯出程式](https://github.com/NVIDIA/TensorRT/blob/release/10.3/samples/common/sampleReporting.cpp#L291-L340)，已排除暖機。若版本或輸出不同，請先核對原始紀錄。展示時將這組數字標為「單一分心引擎」。攝影機取像、前處理、疲勞偵測、預警與顯示都在量測範圍外，整合後另測整機延遲、FPS 和掉幀。

### 10. 用板端引擎試跑側面分心分類

完成第 7、8 節後，保留同一塊板子建置的 `model.engine` 和 `model.engine.json`。只載入可信的本機檔案，雜湊只能核對內容是否相符。先用有使用權的側拍影像確認分類與分數，再試錄影。

```sh
python3 -m src.distraction results/orin-run-01/model.engine results/frame.jpg
python3 -m src.distraction.replay results/orin-run-01/model.engine results/side.mp4 --output results/side-engine.jsonl
```

這條路徑需要板端 Python 能匯入 `tensorrt`、支援 CUDA 的 PyTorch 和相容的 torchvision。推論採用 [TensorRT 10 的具名張量 API](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/tensorrt-8x-to-10x-python-api.html)。引擎內部可採 FP16，輸入 `image` 和輸出 `logits` 須維持清單指定的固定形狀及 GPU 線性 float32 格式。程式載入前檢查引擎雜湊及來源規格，載入後檢查實際介面。格式或執行環境不符時會停止。

每次執行共用一個引擎、執行環境及一組 GPU 緩衝區，依序處理各幀。前處理、類別表、softmax 和缺幀格式沿用原本流程。要測[雙路錄影](../README.md#雙視角錄影回放整合提案)或[雙鏡頭](../README.md#雙鏡頭推論試跑提案)，只替換 `--distraction` 的路徑。正面眼嘴模型和兩路取像照常分開。

目前只完成合成測試，尚未在 Jetson 執行 TensorRT。請在目標板用第 8 節的 `--with-python` 核對相同張量的結果，再確認影像前處理及雙路延遲、FPS 與缺幀。

## 用錄影測試分心分類

在已安裝 `requirements-distraction.txt` 的電腦上，將獲授權的影片放入 `results/`。舊環境若缺 OpenCV，請更新專題相依套件。以下指令在 CPU 上讀取本機影片，將每筆觀測寫進新的 UTF-8 JSONL 檔。影片和結果請留在本機。

```powershell
& $python -m src.distraction.replay weights/best.pt results/drive.mp4 --output results/drive.jsonl
```

在另一台電腦可使用第 5 節的 `best.onnx` 和 `best.onnx.json`，無須攜帶側面模型的原始 `.pt`。先用 `deployment` 核對預期類別表，State Farm 請改用 `--profile state_farm`。接著可選單張或整段側面錄影。

```powershell
& $python -m src.distraction.deployment weights/best.onnx --profile sam_dd
& $python -m src.distraction weights/best.onnx results/frame.jpg
& $python -m src.distraction.replay weights/best.onnx results/drive.mp4 --output results/drive-onnx.jsonl
```

推論前會自動核對 SHA-256、清單與模型內嵌類別表、輸入輸出名稱、形狀及型別。請使用可信來源的成對檔案。每次執行只建立一次 ONNX Runtime CPU 工作階段，與 `.pt` 共用影像前處理和 softmax，因此仍需安裝 PyTorch 與 torchvision。雙路錄影及雙鏡頭試跑也可指定 `--distraction weights/best.onnx`。這條路徑不使用 TensorRT。

每行都是下節的單幀輸出，可逐行用 `json.loads(line)` 交給預警或介面。程式結束時會列出類別表、時間來源、有效與無效幀數、額外中斷標記數。請保存摘要和執行參數，確認執行成功後再使用檔案。重跑請換輸出檔名。

| 情況 | 處理方式 |
| --- | --- |
| 一般影片 | 使用 OpenCV 回報的影片時間，四捨五入至毫秒。時間重複或倒退會停止。推論耗時不影響時間軸。 |
| 已知固定幀率但時間戳不可用 | 可加 `--fps 30` 等實際幀率，依影格序號從零推算。此模式無法還原原始間隔或遺失的時間。 |
| 已抓到影格但取圖失敗 | 該筆輸出 `valid=false`，分類與分數清空。下一張有效影像重新推論。 |
| 兩筆時間相隔過久 | 預設保留原間隔。可選 `--max-gap-ms 250`。例如從 100 跳到 500 毫秒，會在 350 毫秒多寫一筆無效觀測。這是供下游測試的中斷標記，250 僅為範例。 |

沒有有效影格，或讀到的幀數少於影片宣告值時，程式會報錯。部分解碼器無法提供可靠的總幀數，也可能略過損壞的影格，不能據此精確統計掉幀。此工具只測錄影分類，未開啟攝影機，也不決定警示門檻。

## 課程展示

沒有權重時，依 [README](../README.md#單獨展示分心分類)產生合成範例。已有上一節的錄影推論結果時，執行下列命令，再用瀏覽器開啟 `results/drive.html`。重跑請換新檔名。

```sh
python -m src.distraction.demo results/drive.jsonl --output results/drive.html
```

1. 先說明資料來源。內建範例標示為合成資料，自行提供的 JSONL 會標示為來源未驗證的本機紀錄。展示錄影結果時，一併記下程式提交、模型版本和回放參數。
2. 拖動滑桿逐筆查看毫秒時間、最高分類與前三名分數。按「下一次分類變化」可跳過重複分類，停在動作或有效性改變的位置。分數高低無法直接說明分類是否正確。
3. 遇到無效觀測時確認分數已清空。無效筆數包含回放插入的中斷標記。此頁只展示分心輸出，若要核對閉眼和分心觸發時機，請看[雙路預警展示](../README.md#先看雙路預警展示)。

產生器會核對時間順序、類別與分數。State Farm 和 SAM-DD 紀錄請分開展示。HTML 可離線開啟，內含各筆時間與分類分數，請依授權留在本機。程式入口是 `src/distraction/demo.py`，版面在同目錄的 `demo.html` 範本。

## 給預警和介面模組

下列欄位是目前 `predict_frame` 的輸出。跨模組的警示門檻與解除規則仍待確認。沒有模型時可在專案根目錄用 Python 讀取[合成範例](distraction-examples.json)，將每筆 `observation` 傳給自己的函式。範例使用 State Farm 類別表，分數僅供測試。

```python
import json
from pathlib import Path

for observation in json.loads(Path("docs/distraction-examples.json").read_text(encoding="utf-8")):
    action = observation["label"] if observation["valid"] else "影像中斷"
    print(observation["timestamp_ms"], action)
```

接上實際模型時，改由以下函式取得同樣格式的資料。

```python
from pathlib import Path
from src.distraction.model import load_model, predict_frame

model = load_model(Path("weights/distraction.pt"))  # 將選定的 best.pt 複製到此處
observation = predict_frame(model, frame_bgr, timestamp_ms)
```

模型只載入一次。傳入 OpenCV 的 uint8 BGR 畫面與單調遞增的毫秒時間戳。程式轉成 RGB、全圖縮放至 224 × 224、除以 255，再按 ImageNet 的平均值與標準差正規化。左右手動作分屬不同類別，影像保持原方向。

| 欄位 | 意義 |
| --- | --- |
| `timestamp_ms` | 畫面取得時間，回放影片使用影片時間軸 |
| `valid` | 是否有可推論的畫面。未偵測到臉由眼嘴模組另行回報 |
| `class_id`、`label` | 最高分類分數的代碼與中文名稱 |
| `confidence`、`probabilities` | 最大 softmax 分數及所用模型的十類分數 |

畫面為 `None` 或空陣列時回傳 `valid=False`，分類欄位均為 `None`。不可將缺幀計為正常駕駛。低信心門檻及警示時間須由預警模組配合實拍結果決定。

下表只適用於 State Farm。

| 代碼 | 行為 | 代碼 | 行為 |
| --- | --- | --- | --- |
| c0 | 正常駕駛 | c5 | 操作音響 |
| c1 | 右手傳訊息 | c6 | 喝飲料 |
| c2 | 右手講電話 | c7 | 伸手到後座 |
| c3 | 左手傳訊息 | c8 | 整理頭髮或化妝 |
| c4 | 左手講電話 | c9 | 與乘客交談 |

## 下一步驗收

1. 依[單幀分析](#tester-分心計時前的單幀分析)優先檢查低頭誤判和右手傳訊息漏判，特別留意鏡頭位置、遮擋與動作切換。
2. 用同一時段的正面和側面實拍影片做[雙視角回放](../README.md#雙視角錄影回放整合提案)。確認正面能看清眼嘴、側面能看到手部動作，分別測試遮擋、缺幀和兩路時間漂移。
3. 與預警和 UI 模組確認時間戳、缺失值、顯示名稱及警示解除條件。最後在板端核對相同畫面的類別、分數差異與 FPS。
