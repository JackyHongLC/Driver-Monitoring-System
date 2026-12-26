# 行車守護｜駕駛疲勞與分心監測系統

行車守護是一個在 Jetson Orin Nano Super 上執行的深度學習課堂專題。正面鏡頭觀察駕駛的眼睛與嘴巴，側面鏡頭觀察上半身、手部與手機。系統把連續影格轉成可回看的警示事件。例如，短暫眨眼會被濾掉；持續閉眼達 1 秒時，網頁會顯示橙色警示、發出提示音，並保存該次事件的影像。

## 三個模型如何產生一筆警示

| 階段 | 輸入與輸出 |
| --- | --- |
| 正面辨識 | 專題訓練的 YOLOv8n 從正面影格找出睜眼、閉眼與哈欠，輸出眼嘴框、類別與信心分數。 |
| 側面辨識 | 預訓練的 YOLO11n 偵測人與物件，YOLO11n-pose 定位人體關節。程式依手機位置與手腕等關節的相對位置判斷動作，例如講電話。 |
| 雙路整合 | 正側影格各自推論，同一組結果到齊後才更新計時。預警程式綜合異常持續時間、近 30 秒的閉眼率與分心占比。鏡頭遮擋或影像缺失會獨立計時。 |
| 事件紀錄 | 面板顯示黃、橙、紅三級狀態。達橙色時記錄事件，有可用影像時保存一張照片。連續恢復正常 1 秒後解除。可在「警示紀錄」下載 CSV 或列印報告。 |

## 實際跑得多快？

團隊在 Orin Nano Super 上用三個 TensorRT FP16 引擎與兩支 Logitech C270 測試最新預警流程。每支攝影機要求 640 × 480、最高 20 FPS。下表的「一組」代表面板收到一次包含正、側兩路新影像的結果，涵蓋取像、推論、網頁更新和 SQLite 紀錄。

| 雙鏡頭短測 | 量測時間 | 完成組數 | 平均組／秒 | 伺服器處理 P95 |
| --- | ---: | ---: | ---: | ---: |
| 第一輪 | 35.06 秒 | 539 | 15.37 | 54.0 ms |
| 相同鏡頭順序再測 | 45.07 秒 | 620 | 13.76 | 66.7 ms |
| 對調正側鏡頭 | 35.04 秒 | 538 | 15.35 | 52.5 ms |

P95 表示約 95% 的請求在所列時間內完成伺服器處理。第一、三輪雖持續收到影像，正面仍曾因眼睛無法判讀而觸發遺失提示。這三輪採無頭 Chromium、靜音；實車誤報與漏報、長時間熱穩定性及現場音量仍待驗證。[完整量測條件與結果](docs/jetson.md#四項預警整合後的雙鏡頭實測)

專案另保留用於比較的 **MobileNetV3-Small 側面十類分類器**。其 SAM-DD 獨立測試共 14,336 張，準確率 80.33%、macro F1 為 0.7479。這組成績只適用於該分類器；目前網頁預設使用上表的 YOLO 物件與姿勢流程。[分類實驗與混淆分析](docs/distraction.md#val-獨立評估)

## 啟動行車守護

**1. 準備模型。** 下載專案後，將下列三個檔案放在專案根目錄的 `weights/`，保留表中的檔名。

| 檔名 | 用途 | 來源 |
| --- | --- | --- |
| `best.pt` | 正面眼嘴偵測 | [團隊眼嘴權重，版本 ddbda15](https://github.com/JackyHongLC/Driver-Monitoring-System/blob/ddbda15aa8a8324977d8a6abb5e9e6e18d29480e/results/best.pt) |
| `yolo11n.pt` | 側面物件偵測 | [Ultralytics 權重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) |
| `yolo11n-pose.pt` | 側面人體姿勢 | [Ultralytics 權重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt) |

**2. 啟動服務。** Windows 桌機以 Python 3.11 為例，在專案根目錄開啟 PowerShell。下例沿用專案測試的 CUDA 11.8 版 PyTorch，若要指定 CPU，可在最後一行加上 `--device cpu`。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -m pip install -r requirements-distraction.txt ultralytics==8.4.56
.\.venv\Scripts\python.exe -m src.dashboard
```

在 **Jetson** 上請使用與板上 JetPack 相容的環境。用原始權重可執行 `python3 -m src.dashboard --device cuda:0`；若要重現上表效能，須先在目標板建置三個引擎，再用 `--trt-dir` 指向該目錄。[Orin 環境、建置與啟動指令](docs/jetson.md#雙-yolo-網頁與-tensorrt-fp16)

**3. 觀察一次完整事件。** 在服務所在的電腦開啟 <http://127.0.0.1:8765/>，進入「雙路檢查」，選好正面與側面鏡頭。先用「測試兩路」確認模型能回傳框，再開始即時辨識。課堂上可用已對齊的正側面影片，依序展示正常、持續閉眼、恢復正常，最後到「警示紀錄」查看觸發與解除時間。

## 操作與實驗手冊

若要重現 SAM-DD 分類實驗，可用 `python -m src.dashboard --distraction-backend classifier` 選擇 MobileNetV3 側面後端。若只想在課堂上介紹介面，可在本機瀏覽器開啟 [靜態展示頁](src/ui/drive/index.html) 手動示範警示。

<details>
<summary>攝影機、警示門檻、提示音與報告</summary>

- **[雙路檢查](http://127.0.0.1:8765/#check)**　按「影像來源」選正面和側面，兩路會並排顯示。按「測試兩路」可用內建圖片各跑一次辨識，不計時、不響鈴。若臉部太小，點正面影像的鼻子附近，讓綠框包含眼睛和嘴巴。手動選框位置固定，點「恢復全畫面」可取消。切換範圍會重新計時。
- **即時辨識**　先按「允許使用並更新鏡頭清單」。正面對準眼嘴，側面拍上半身和手。單鏡頭只選對應角度，另一路選「不使用」。兩路皆開時可切換觀看，兩邊仍持續辨識。頁面切到背景會停止取像。
- **影片回放**　選一段或兩段已授權影片。雙路需事先對齊起點，每 100 毫秒取樣，依處理速度播放至較短片尾。需校時或匯出觀測檔時用 [src.monitor](#雙視角錄影回放整合提案)。
- **鏡頭預覽／警示示範**　前者只看畫面，後者可手動切換狀態。示範紀錄只保留於本頁。暫停會中斷判斷，繼續時重新計時。

網頁共用 [src.live](src/live.py) 與回放的預警邏輯。網頁骨架模式試用門檻為分數 0.38、最大間隔 600 毫秒、閉眼 1 秒、分心 2 秒。不同分心動作可接續計時，依當下動作提示手機或其他分心。左右手通話皆顯示「講電話」，傳訊息仍區分左右手。哈欠獨立採用 0.23 門檻（可用 `--yawn-score` 調整），持續 350 毫秒即提示一次，兩次之間需 300 毫秒分隔。手機物件分數須達 0.38 才採用手機框，手腕靠耳的姿勢規則仍可獨立觸發。低信心、缺幀與純色畫面不算正常。這些門檻尚未用實車資料校準，請在停車時測試。

正面偵測到一對位置合適的眼睛、臉部偏小且沒有哈欠框時，會以同一份正面權重再檢查放大的臉部。網頁計次可容許中間一次眼睛仍清楚的漏檢，前後張嘴取樣須相隔不超過 320 毫秒。影像中斷時不接續。此設定可能增加說話時的誤報和辨識耗時，仍需實測校準。

「駕駛狀態」的辨識耗時包含後端等候、JPEG 解碼、辨識與判斷，不含拍攝、瀏覽器壓縮、傳輸、繪製與播放聲音。要核對誤報，請使用相同門檻錄製觀測檔，再[比對獨立人工標註](#用人工標註核對分心警示)。

### 切換加速與提示音

- Orin 上直接執行 `python3 -m src.dashboard --device cuda:0` 使用原始權重。已依[部署步驟](docs/jetson.md#雙-yolo-網頁與-tensorrt-fp16)建好引擎時，加上 `--trt-dir 引擎目錄` 切換三個模型。服務須先停止再換版本。辨識期間，FPS 旁的 PT 代表 PyTorch，TRT 代表 TensorRT。三引擎預設重用緩衝區並同時執行正側兩路。若要比對原有 Ultralytics 推論路徑，可在 `--trt-dir` 後另加 `--standard-trt`。
- 「設定」→「提示音輸出」可選系統預設、指定喇叭或瀏覽器。USB 或藍牙音箱須先由作業系統辨識，再按「重新偵測」。裝置選擇存在這台瀏覽器。按「橙色試聽」會響兩短聲，按「紅色試聽」會響一聲 1.2 秒的長音，從 880 Hz 升至 1240 Hz。靜音會抑制自動提示，仍可手動試聽。
- 板端使用 `pactl` 與 `paplay`。若本機音訊服務不可用，改由瀏覽器發聲。兩種路徑都不調整系統音量。若無實際輸出或音量為零，請檢查系統音訊設定。

### 閉眼率、分心占比與恢復確認

「雙路檢查」和「駕駛狀態」可看到兩路的比例、門檻與有效時長。未判讀時顯示連續幀數和秒數。警示進入恢復確認時，原始眼睛、嘴巴和動作仍顯示當下辨識結果。這套規則用於網頁即時辨識與影片回放，沿用既有權重與警示音。以下是可調的展示設定，尚未經標註實拍校準。

| 判斷 | 預設設計與演示方式 |
| --- | --- |
| 閉眼率 PERCLOS | 最近 30 秒，將判為閉眼的時長除以眼睛可判讀時長。比例達 20% 且當下仍閉眼時提示。此值是眼睛類別的時間比例，沒有量測眼瞼開合幅度。 |
| 分心占比 | 同一視窗內，分心時長除以側面動作可判讀時長。比例達 30% 且當下仍分心時提示。不同動作可合計。 |
| 恢復確認 | 已觸發的警示按通道獨立處理。連續正常 1 秒才解除。若中途再出現異常或無法判讀，重新確認。確認期間保留警示，不升級、不重拍，事件終點保留最後異常時刻。 |
| 遺失計數 | 正面眼睛和側面駕駛動作分別計算無法判讀的連續幀數和時長。連續 0.5 秒進入黃色，2 秒改為獨立橙色警示並取代該路失去證據的警示，持續再 3 秒升紅。無畫面只記事件，不存假照片。未啟用的鏡頭不計入。 |

只在相鄰兩筆都可判讀時，將兩筆時間差歸入前一筆狀態。每路至少累積 10 秒有效資料，且有效時間占已觀測視窗至少 60%，才啟用比例警示。「—」表示沒有有效分母。原本的連續閉眼 1 秒和分心 2 秒警示不需等視窗累積，同一通道同時達標時優先記錄連續異常。超過取樣中斷上限（預設 600 ms）重建該路視窗，暫停後繼續也會重新計時。遺失代表影像或辨識線索不足，不能直接判斷駕駛人離座。

在 `python3 -m src.dashboard` 後加上參數即可調整。以下為預設值。

```sh
python3 -m src.dashboard --trt-dir results/active-trt \
  --ratio-window-ms 30000 --ratio-min-ms 10000 \
  --perclos-threshold 0.20 --distraction-ratio 0.30 \
  --recovery-ms 1000 --missing-ms 2000
```

`/camera`、`/video` 回傳的 `metrics` 包含視窗設定與各路統計，`active_warnings` 保留原因、恢復進度及等候狀態。`alerts` 新增 `perclos`、`frequent`、`lost`、`sideLost`。沿用原有事件表、CSV、照片與分級記錄。`/frame`、命令列離線回放及既有 JSONL 格式不變。

## 板端事件與報告

即時辨識及回放會在本機的 `results/drives.sqlite3` 保存監測統計、事件與警示照片。使用 SQLite WAL，運作時可能另有 `-wal`、`-shm` 檔。備份前請停止服務並使用 SQLite 備份工具，請勿公開上傳。資料沒有自動到期日，定期確認剩餘空間。單張測試、預覽及示範不寫入此資料庫。桌面圖示使用 CUDA 雙 YOLO，兩台同名攝影機請先確認方向。

- 在「雙路檢查」核對眼嘴、駕駛與物件框。設定可關閉框線。FPS 依最近約 2 秒內所選鏡頭皆有效的推論回應計算，雙路一次算一組。兩支 C270 同用時，瀏覽器會要求各 640 × 480、上限 20 FPS，並在推論期間準備至多一組新畫面。
- 即時辨識沒有固定的停止時間。手動暫停後可按繼續，預警重新計時。切換瀏覽器分頁或最小化使網頁隱藏時會釋放鏡頭，回來要重新開始辨識。單次影像請求超過 30 秒會中斷。
- 黃色 L1 為開始計時（閉眼先過濾 300 ms 以內的短眨眼），橙色 L2 沿用預設閉眼 1 秒、哈欠 350 ms、分心 2 秒。達 L2 時響鈴並拍照，同一事件只保存一張。再持續 3 秒轉紅色 L3，持續未解除時每隔至少 1.8 秒再播放一次長音，靜音時不響。這些為展示提案，尚未用標註實拍資料驗證。
- 進入「警示紀錄」選監測段，按「更新」重讀，事件 CSV 可下載，列印可選 PDF。每段分開計算，暫停後續跑或重新框選會建立新段。事件終點是最後一次觀測異常的時間。統計以事件最高等級分組，有效比例指所有選用鏡頭皆能提供有效畫面的組數占比。
- 同源 POST `/camera`、`/video` 會記錄事件。原 `/frame` 不記錄。GET `/drives`、`/events/{id}`、`/photo/{id}` 僅供本機面板讀取。

</details>

<details>
<summary>程式入口、權重核對與模型訓練</summary>

## 要改哪裡？

三位組員按當次任務分工，可共同開發或換人接手。先看下表找入口，再看[最新交接](AGENTS.md)和[分支操作](CONTRIBUTING.md)。功能分支可能比 `main` 多出尚未合併的程式。

| 想修改的功能 | 從哪裡開始 | 交給下一個模組的內容 |
| --- | --- | --- |
| 檢查雙鏡頭與對齊錄影 | [雙鏡頭取像](src/cameras.py) · [讀取影格](src/video.py) · [雙路回放](src/monitor.py) | 正面給疲勞、側面給分心。錄影可配對推論，實機可先檢查取像 |
| 雙鏡頭推論試跑 | [取像與計時](src/live.py) | 逐筆輸出預警，可另存雙路觀測供動作回放與哈欠計次。實機效能待測 |
| 正面眼嘴偵測 | [訓練](training/train_fatigue.py) · [正面鏡頭試跑](src/fatigue/webcam.py) · [雙路轉接](src/fatigue/adapter.py) | YOLOv8 眼嘴框、類別與分數，實拍驗證待完成 |
| 分心分類 | [單幀推論](src/distraction/model.py) · [錄影回放](src/distraction/replay.py) · [SAM-DD 全量訓練](docs/distraction.md#sam-dd-側拍全量訓練) · [換機重測](training/evaluate_distraction.py) | MobileNetV3 動作代碼、名稱、分數與影像有效性 |
| 閉眼與分心預警 | [離線計時提案](src/warning/replay.py) | 各路的時間、狀態與持續毫秒數，交給回放介面 |
| 哈欠次數 | [候選事件計次](src/warning/yawns.py) | 從正面偵測結果試算近期次數，可獨立輸出或在雙路回放對照 |
| 預警介面 | [即時面板](src/ui/panel.py) · [視窗控制](src/ui/display.py) · [回放資料](src/ui/warnings.py) · [網頁](src/ui/warnings.html) | 試跑與網頁回放可分別開啟提示音，共用[警示起點判斷](src/warning/onsets.py) |
| 分心模型部署 | [匯出](src/distraction/__main__.py) · [多張比對](src/distraction/compare.py) · [換機核對](src/distraction/deployment.py) · [ONNX](src/distraction/onnx_runtime.py) · [TensorRT](src/distraction/trt_runtime.py) | 側面可選 PyTorch、ONNX Runtime CPU 或板端引擎。TensorRT 路徑僅經模擬測試，Jetson 待實測 |
| [Jetson 部署步驟](docs/distraction.md#6-在-jetson-orin-nano-檢查環境) | [環境檢查](src/distraction/jetson.py) · [建置引擎](src/distraction/build_engine.py) · [比對分數](src/distraction/compare_engine.py) · [量測效能](src/distraction/benchmark_engine.py) | 核對分類與分數，再量測引擎延遲和 FPS。實機待測 |

兩個模型看不同角度。正面要看清眼睛與嘴巴，側面要能辨識手部與上半身動作。兩路各自推論，再把時間相近的結果交給預警模組。單一視角只驗證對應功能，避免用另一側的影像補缺幀。

## 換機後核對雙路權重

| 角度與參數 | 模型 | 範例路徑與來源 |
| --- | --- | --- |
| 正面 `--fatigue` | YOLOv8n 眼嘴偵測 | `weights/best.pt`，請自行準備可信且獲授權的本機副本。參考版本為 `feature/fatigue` 的 `ddbda15` 中的 `results/best.pt` |
| 側面 `--distraction` | MobileNetV3-Small 分心分類 | [weights/distraction-sam-dd-20261211.pt](weights/distraction-sam-dd-20261211.pt)，本分支 `7a213d8` 的 [SAM-DD 推論權重](docs/distraction.md#已訓練的側拍權重) |

兩個訓練程式都可能產生 `best.pt`。在專案根目錄用 [check_weights](src/check_weights.py) 按 SHA-256 核對內容，可只指定其中一路。這個命令不載入模型、不開鏡頭，只需要 Python 標準函式庫。

```sh
python -S -m src.check_weights --fatigue weights/best.pt --distraction weights/distraction-sam-dd-20261211.pt
```

符合參考版本時回傳 0 並列出模型與雜湊。檔案缺失、重複、放錯或版本不符時回傳 2。雙路錄影與即時推論也會在載入前攔下兩份內容相同的 `.pt` 或放錯位置的參考權重，其他自訓權重仍可使用，請自行確認來源和版本。

### 單獨測正面鏡頭或訓練眼嘴模型

正面程式整理自[組員的疲勞偵測提交 ddbda15](https://github.com/JackyHongLC/Driver-Monitoring-System/commit/ddbda15)。桌機需安裝 Ultralytics、OpenCV，訓練入口另使用 PyYAML。雙路試跑還需安裝分心模型的相依套件。已測桌機推論組合包含 PyTorch 2.12.0 CPU 和 Ultralytics 8.4.56。Jetson 需使用與板端環境相容的套件。

```sh
python -m src.fatigue.webcam --weights weights/best.pt --camera 0 --device cpu
```

獨立試跑會占用一支實體鏡頭。按 Q 或 Esc 結束後，才啟動雙鏡頭推論。只想了解參數可用 `--help`，無須開啟鏡頭。

需要重現組員訓練時，自行準備獲授權的眼嘴資料、對應的 YOLO 資料 YAML，以及可信的 YOLOv8n 初始權重。以下命令會實際訓練，輸出請指定新目錄。

```sh
python -m training.train_fatigue --data datasets/Eyes_Yawning/data.yaml --weights weights/yolov8n.pt --device 0 --output runs/fatigue/baseline
```

[Val 獨立評估](docs/distraction.md#val-獨立評估)的側拍單幀準確率為 80.33%，正常駕駛單幀誤報率為 10.50%。最常見的誤報是低頭。可在 [Tester 選模驗證組](docs/distraction.md#tester-分心計時前的單幀分析)檢查哪些分類會進入分心計時，再用實拍核對持續時間和警示次數。

**換機後使用側面 ONNX**，先依[分心辨識指南](docs/distraction.md#用錄影測試分心分類)核對模型和同名清單。下方 `src.monitor` 與 `src.live` 範例可改用 `--distraction weights/best.onnx`，並把 `best.onnx.json` 放在同一目錄。預警和回放檔格式不變。

**在 Jetson 試用側面 TensorRT**，先在目標板建置引擎，用 [`--with-python` 比對 ONNX、trtexec 與 Python](docs/distraction.md#8-用相同輸入比對-onnx-和-tensorrt)，再按[板端推論步驟](docs/distraction.md#10-用板端引擎試跑側面分心分類)測試。兩個入口都可改用 `--distraction results/orin-run-01/model.engine`。正面仍使用獨立的眼嘴模型。

</details>

<details>
<summary>命令列展示、雙鏡頭取像與錄影回放</summary>

## 先看雙路預警展示

在專案根目錄執行下列命令，用瀏覽器開啟 `results/dual-warning.html`。只需 Python 標準函式庫。合成展示會跑過預警計時邏輯，無須模型與攝影機。

```sh
python -m src.ui.warnings --output results/dual-warning.html
```

連按兩次「下一次警示」。第 2.5 秒正面閉眼觸發，第 3 秒側面分心也觸發，畫面顯示「右手傳訊息（c1）82.0%」。這是合成分數。拖到第 5 秒可看見正面無法判讀，第 6.5 秒側面沒有樣本，動作和分數會清空。色帶按筆數排列，播放依時間戳推進。輸出檔已存在時請換檔名。

下方「全段警示」分別統計閉眼與分心的觸發次數，可從選單跳到任一次警示。兩路同一筆觸發時，各計一次，共用一個跳轉位置。

正面卡片另列哈欠候選。範例在第 1 秒和第 3 秒各計一次。第 5 秒雖然無法判讀當下的嘴部狀態，最近 4 秒內仍有第 3 秒的紀錄。哈欠計次只供對照，不會啟動提示音或改變「下一次警示」的位置。

網頁預設靜音。按「提示音關閉」切換為開啟，再按「重播」。範例在第 2.5 秒和第 3 秒各提示一次。暫停、拖曳及手動跳轉不發聲。瀏覽器不支援音訊時仍可看畫面。舊版 HTML 請用原本的預警 JSONL 重新產生。

有圖形桌面及支援視窗的 OpenCV 時，也可以執行 `python -m src.ui.display` 預覽同一段合成資料。畫面標記為 `SYNTHETIC DEMO`，不開啟鏡頭或載入權重。第 3 秒右側會顯示 `c1  Texting (right)  82.0%`。面板使用英文，`NO SAMPLE` 表示這筆缺少該路樣本，`UNKNOWN` 表示無法判讀，`CLEAR` 只表示該路計時歸零。

## 接上雙鏡頭後先檢查取像

在已安裝 OpenCV 和 NumPy 的電腦執行。以下假設正面為裝置 0、側面為裝置 1，請先對照實際位置並關閉占用鏡頭的程式。

```sh
python -m src.cameras --front 0 --side 1 --samples 60 --tolerance-ms 20
```

這會開啟兩支攝影機，取樣後釋放，不儲存畫面或載入模型。`both_readable` 是雙路可讀次數，`within_tolerance` 和 `over_tolerance` 分別統計時間差在上限內與超出上限的次數。回傳 0 只代表至少一組符合，1 表示沒有符合的組合，2 表示參數或裝置錯誤。請同時檢查比例與最大差值。

這裡量的是主機完成兩次 `grab()` 的時間差，無法證明鏡頭同步曝光。實際動作仍要看同時段錄影。

## 雙鏡頭推論試跑（提案）

確認裝置編號後，準備分心推論環境、`ultralytics` 與兩份可信的本機權重。在靜止環境測試。以下取樣 60 次，時間及分數只供示範。

```sh
python -m src.live --front 0 --side 1 --samples 60 --tolerance-ms 20 --fatigue weights/best.pt --distraction weights/distraction-sam-dd-20261211.pt --eye-ms 1000 --distraction-ms 2000 --max-gap-ms 250 --min-score 0.7 --output results/live.jsonl
python -m src.ui.warnings results/live.jsonl --output results/live.html
```

第一行開啟兩支鏡頭，每次取像後依序推論並輸出預警。時間從第一次正面取像起算。同次取像超出容許差時拆成兩筆，無樣本的通道保留 `null`。取像間隔也包含推論耗時，若超過 `--max-gap-ms` 就會重新計時。請檢查間隔後再解讀預警。

**想在試跑後核對動作或重新調整門檻**，請在第一行末尾加上 `--monitor-output results/live-monitor.jsonl`。預設只寫預警。另存的觀測檔與預警逐列對應，含兩路取樣時間、眼嘴框座標與分數、側面動作與各類分數，不含影像。兩個檔案都要用不同的新檔名，請留在本機。額外寫檔耗時也會計入試跑。

試跑結束後，用下列命令回放。要重現同一批預警，請沿用摘要中 `monitor_thresholds` 的四個門檻。也可以把同一份觀測檔交給[哈欠計次](#從正面觀測試算哈欠次數提案)，無須再開鏡頭。

```sh
python -m src.ui.warnings --monitor results/live-monitor.jsonl --eye-ms 1000 --distraction-ms 2000 --max-gap-ms 250 --min-score 0.7 --output results/live-actions.html
```

預設不開視窗。在 `src.live` 命令加上 `--display` 可開啟 `LIVE TRIAL` 面板，逐筆顯示正面閉眼與側面分心狀態，不顯示或儲存影像。側面卡片會列出當次動作代碼、英文名稱與分數，無須另存觀測。低於 `--min-score` 時仍可看到分類候選，面板標記 `UNKNOWN` 和 `LOW CONFIDENCE`，分心計時中斷。側面讀取失敗或只有正面樣本時，動作與分數會清空。

要在正面卡片看哈欠候選次數，在 `--display` 後加上 `--min-yawn-ms 500 --separation-ms 500 --window-ms 4000 --min-count 2`。這組展示值會標出最近 4 秒達 2 次的情況。用 `--monitor` 回放時加上相同四個參數即可對照，實際設定記在試跑摘要的 `yawn_thresholds`。

按 Q、Esc 或關閉視窗會完成當次取樣並保留已選的輸出檔，超差拆成兩列時也會寫完第二列。無桌面環境請省略 `--display`。

試跑也可單獨加 `--bell`。當標準錯誤連接互動終端機時，程式向終端機送出響鈴請求。實際聲音取決於終端機和系統設定。預設關閉，重新導向標準錯誤至檔案時也會保持靜音。摘要中的 `warning_starts` 分別統計閉眼與分心警示起點，`bell_requested` 記錄是否指定選項，`bell_requests` 是送出的請求次數，無法據此確認喇叭有出聲。

試跑與網頁採用同一規則。每路進入 `warning` 時計一次，連續警示或缺少該路樣本不重複計數。兩路同一列開始只提示一次。`unknown`、`pending` 或 `clear` 之後再次觸發會重新計數。這項統計只代表狀態轉換，不能當作實際違規次數。

結束摘要的 `samples` 是實際取樣次數，`both_valid` 是符合時間差且兩路可讀的組數，`rows` 是預警列數。無有效配對時回傳 1，保留紀錄供排查。程式出錯或 Ctrl+C 中斷會釋放鏡頭並移除未完成的輸出。尚未在實機量測速度或校準門檻。

試跑結束後，查看標準錯誤輸出的最後一行 JSON，換機比對時一起保留命令與摘要。

摘要中的 `display` 記錄是否開啟面板，`stopped_by_user` 表示透過視窗結束。顯示耗時也計入試跑時間，跨電腦比對請使用相同顯示設定。

| 想確認的事 | 如何判讀 |
| --- | --- |
| 畫面取回後多久算出預警狀態？ | 分別看 `front.grab_to_decision_ms` 和 `side.grab_to_decision_ms`。每路從主機完成該次 `grab()` 算到該列預警狀態產生。共列時兩路共用結束時間，拆列時各自計時。 |
| 為何預警無法持續累積？ | 分別看 `front`、`side`。每路依相鄰兩次取圖嘗試計算第 95 百分位 `p95_interval_ms` 與最大間隔 `max_interval_ms`，只有一次取樣時兩者為 `null`。`over_gap` 計算嚴格超過 `max_gap_ms` 的次數。讀取失敗仍計入間隔，另以 `readable` 核對可讀張數。 |
| 兩路為何拆成兩列？ | `over_tolerance` 計算同次取像時間差超出上限的次數，含讀取失敗。這與單一路前後兩次的間隔分開計算。 |
| 每秒處理多少組？ | `attempts_per_second` 與 `valid_pairs_per_second` 分別用取樣次數和有效配對數除以試跑秒數。計時涵蓋取像、首次及後續推論、預警與輸出，不含載入模型和開啟裝置。拆列不會使數值增加。 |

延遲統計中的 `samples` 是該路可讀影格數。影格可讀但分數太低或未偵測到眼睛時仍計入，讀取失敗和另一側的占位列則略過。`p50`、`p95`、`max` 分別是中位數、第 95 百分位與最大值，單位為毫秒。沒有樣本時三者為 `null`。時間戳取整數毫秒，分位數可因插值而有小數。

主機延遲包含解碼、首次及後續推論、預警運算和選用的觀測檔寫入。拆列時側面還會等正面那一列輸出和顯示。計時止於本列結果算出，無法據此推算從感測器曝光到螢幕顯示或喇叭出聲的時間。

## 雙視角錄影回放（整合提案）

準備同一位駕駛、同一時段的兩段授權錄影。先用 Python 和 OpenCV 檢查時間，無須權重，也不會寫出影像或推論檔。以下假設兩路起點相同，時間差上限 20 毫秒僅供示範。

```sh
python -m src.monitor --front results/front.mp4 --side results/side.mp4 --tolerance-ms 20 --check-sync
```

`front_max_gap_ms` 和 `side_max_gap_ms` 分別顯示各路相鄰可讀影格的最大間隔，少於兩幀時為 `null`。`max_abs_skew_ms` 只統計成功配對且兩邊皆可讀的最大絕對時間差。請一起看單路筆數，配對很少時差值仍可能很小。程式只核對錄影時間戳，實際動作是否同步仍需人工確認。

若開頭對準、片尾卻逐漸錯開，選兩路都拍到、相隔較遠的兩個事件。依序輸入「事件一正面、事件一側面、事件二正面、事件二側面」的原片毫秒數。以下示範兩路時間差由 200 增至 300 毫秒。

```sh
python -m src.monitor --front results/front.mp4 --side results/side.mp4 --tolerance-ms 20 --sync-points-ms 1200 1000 61300 61000 --check-sync
```

兩點校時以正面為準，按兩個事件的時間跨度等比例換算整段側面時間，取到整數毫秒，再以較早的錄影起點為零。請保存摘要的 `sync_points_ms`，推論時沿用這四個數字。兩路事件都須依序落在各自錄影範圍內。若時間差固定，只用 `--side-offset-ms` 即可，兩個選項互斥。建議另找中間事件核對，遇到剪接、跳時或不規則漂移時請分段確認。

確認校時後，用相同的時間參數加上兩份可信的本機權重執行推論。環境需含分心模組套件與 `ultralytics`。單獨執行分心模組無須安裝 YOLO。

```sh
python -m src.monitor --front results/front.mp4 --side results/side.mp4 --fatigue weights/best.pt --distraction weights/distraction-sam-dd-20261211.pt --tolerance-ms 20 --output results/monitor.jsonl
```

1. **先校時**。找兩路都拍到的同一事件。若拍手出現在正面第 1,200 毫秒、側面第 1,000 毫秒，加入 `--side-offset-ms 200`。側面較早開始則填負數。固定幀率影片若時間戳不可用，可各自指定 `--front-fps` 和 `--side-fps`。長錄影請在尾端再次檢查是否漂移。
2. **核對配對**。程式按順序比較兩路最早尚未使用的影格，在上限內就配對，否則只輸出較早的一路。每幀最多使用一次。摘要的 `paired` 是時間配對筆數，`both_valid` 是配對且兩張都讀取成功的筆數。若後者為零，命令回傳 1，請檢查錄影和校時。
3. **判讀資料**。每行以較早的校正時間作為 `timestamp_ms`，`skew_ms` 是側面減正面的毫秒差，未配對時為 `null`。`fatigue` 和 `distraction` 各自保留校正時間。未配對列用 `unpaired_view` 標明本次取樣來自 `front` 或 `side`。另一側用該行時間標記 `valid=false` 並清空結果。正面有效但無眼嘴框時 `detections=[]`，無法據此判定清醒。分心單路展示請繼續使用原本的回放命令。

本工具只處理錄影。只有一個視角時，請單獨測試該視角的模組，避免把同一段錄影交給兩路。

</details>

<details>
<summary>預警實驗、人工標註與資料配置</summary>

## 從雙路錄影試算預警（提案）

用 Python 標準函式庫讀取上一步的 JSONL。以下數值只示範操作，尚未用實拍資料校準。

```sh
python -m src.warning.replay results/monitor.jsonl --eye-ms 1000 --distraction-ms 2000 --max-gap-ms 250 --min-score 0.7 --output results/warnings.jsonl
python -m src.ui.warnings results/warnings.jsonl --output results/review.html
```

開啟 `results/review.html` 核對兩路觸發與解除。`warnings.jsonl` 和雙鏡頭試跑的 `live.jsonl` 只保留預警結果，無法還原當時的動作。

若要對照側面動作、信心分數和預警門檻，直接讀取雙路觀測檔即可。頁面標示「本機回放」時，請另行確認資料來源和模型版本。

```sh
python -m src.ui.warnings --monitor results/monitor.jsonl --eye-ms 1000 --distraction-ms 2000 --max-gap-ms 250 --min-score 0.7 --output results/actions.html
```

「本幀動作」取自當筆側面分類。低於 `--min-score` 時仍顯示候選動作並標記「低信心」，該路顯示「無法判讀」並中斷計時。缺少樣本或分類無效時清空動作。每份觀測檔只可使用一種類別表，例如 State Farm 的 `c1` 是右手傳訊息，SAM-DD 的 `sam1` 是喝水。

每列的 `closed_eye` 和 `distraction` 分別使用正面和側面的時間戳。各路只累積連續觀測，間隔超過 `--max-gap-ms` 就重新計時。正面只看達標的眼睛框，側面將同一類別表中所有非正常駕駛動作合併計時。下方的哈欠計次可獨立執行。

| 輸出 | 介面如何解讀 |
| --- | --- |
| `pending` → `warning` | 正在累積 → 持續時間達到該路門檻。兩路可同時觸發 |
| `clear` | 觀測到睜眼或正常駕駛，立即清除該路計時 |
| `unknown` | 讀取失敗、低信心、沒有眼睛框或睜閉眼結果矛盾。中斷該路計時，不能顯示為正常 |
| 通道為 `null` | 這筆只有另一路的觀測。不要複製上一幀或據此解除警示，下一筆以該路實際間隔判斷 |

沒有錄影也可用 `python -m unittest discover -s tests -p "test_warning.py"` 重播合成案例。

### 回查分心持續時間與警示起點

要確認低頭誤判有沒有持續到觸發警示，可用同一組門檻分析 `monitor.jsonl` 或 `live-monitor.jsonl`，再按側面時間回看錄影。以下門檻僅供試跑。

```sh
python -m src.warning.episodes results/monitor.jsonl --eye-ms 1000 --distraction-ms 2000 --max-gap-ms 250 --min-score 0.7 --output results/episodes.json
```

報告保留門檻、觸發段數 `warning_count` 和所有分心候選段 `episodes`。若整份檔案都沒有達到信心門檻的有效側面取樣，程式會報錯。每段的 `start_ms` 到 `last_ms` 是首次至末次達標取樣，`duration_ms` 只計這段時間。動作切換記在 `actions`，沿用同一個計時器。`warning_ms` 是首次觸發的側面影格時間，未觸發時為 `null`。

`end_reason` 區分正常駕駛（`clear`）、低信心（`low_confidence`）、讀取無效（`unreadable`）和錄影結束（`end_of_stream`）。若下一個側面樣本 `next_sample_ms` 與上一筆相隔過久，優先標記 `gap`。只有正面取樣的列不影響側面計時。請對照原片確認是否誤報，單張圖片無法判斷持續時間。

### 用人工標註核對分心警示

先看側面原片，獨立標出確定正常或分心的時段，遮擋及看不清楚的時段留空。使用 `distraction.timestamp_ms` 的校正時間。只用固定偏移時，原片時間加上 `max(0, side_offset_ms)`。例如偏移量為 200 毫秒，側面原片第 800 毫秒對應標註第 1,000 毫秒。

使用兩點校時時，摘要的 `side_offset_ms` 只代表起點差。請用同一組 `sync_points_ms` 換算每段標註的起點與終點。沿用上例，側面原片的 31,000 毫秒會換算為 31,250 毫秒。

```sh
python -c "from src.monitor import RecordingClock; print(RecordingClock(sync_points_ms=(1200,1000,61300,61000)).side_ms(31000))"
```

用 `(Get-FileHash results/monitor.jsonl -Algorithm SHA256).Hash` 取得觀測檔雜湊。將下方合成範例的雜湊和時段換成實際值，存成 UTF-8 的 `results/side-labels.json`。每段含起點、不含終點，按時間排序且不可重疊。觀測檔與標註檔一起留在本機，檔案內容或換行變動都會影響雜湊。

```json
{
  "monitor_sha256": "填入對應觀測檔的 SHA-256",
  "intervals": [
    {"start_ms": 1000, "end_ms": 4000, "state": "normal"},
    {"start_ms": 5000, "end_ms": 9000, "state": "distracted"}
  ]
}
```

```sh
python -m src.warning.episodes results/monitor.jsonl --annotations results/side-labels.json --eye-ms 1000 --distraction-ms 2000 --max-gap-ms 250 --min-score 0.7 --output results/episodes-reviewed.json
```

`review.counts` 只統計已觸發的分心警示。從 `start_ms` 到首次 `warning_ms`（含當下）全程標為正常才算誤報（`false_alarm`），全程分心則有標註支持（`supported`）。標註缺漏或狀態轉換都列為待確認（`unverified`）。已觸發的區段才有 `verdict` 欄位。這項核對只判斷分心警示，無法衡量漏報或確認動作類別是否正確。

要逐筆回看，將同一份觀測檔、標註和門檻交給回放頁。程式會核對雜湊，可直接產生 HTML，無須先產生區段報告。

```sh
python -m src.ui.warnings --monitor results/monitor.jsonl --annotations results/side-labels.json --eye-ms 1000 --distraction-ms 2000 --max-gap-ms 250 --min-score 0.7 --output results/reviewed.html
```

開啟 `results/reviewed.html`，在「分心警示核對」篩選誤報、有標註支持或待確認。點「起點」或「首次警示」會暫停在對應的側面取樣。主時間顯示兩路中較早的時間，核對原片請看側面卡片。頁面只在首次警示那一筆顯示判讀結果。未提供 `--annotations` 時不顯示核對區。

## 從正面觀測試算哈欠次數（提案）

使用錄影回放的 `monitor.jsonl`，或把下方輸入換成雙鏡頭試跑另存的 `results/live-monitor.jsonl`。預警檔 `warnings.jsonl` 和 `live.jsonl` 沒有眼嘴框。以下數值只示範操作，尚未用實拍校準。

```sh
python -m src.warning.yawns results/monitor.jsonl --min-yawn-ms 500 --separation-ms 400 --max-gap-ms 150 --window-ms 2500 --min-count 2 --min-score 0.7 --output results/yawns.jsonl
```

若要在同一頁對照哈欠、閉眼與側面動作，可直接讀雙路觀測檔。下列命令與上方計次使用相同門檻。網頁中的三項判斷共用 `--max-gap-ms` 和 `--min-score`。省略四個哈欠參數就會隱藏計次。

```sh
python -m src.ui.warnings --monitor results/monitor.jsonl --eye-ms 1000 --distraction-ms 2000 --max-gap-ms 150 --min-score 0.7 --min-yawn-ms 500 --separation-ms 400 --window-ms 2500 --min-count 2 --output results/review-yawns.html
```

1. 只依正面取樣時間計算。只有側面樣本時，獨立計次檔略過該列，回放頁面顯示「無正面樣本」並清空本筆顯示。達標的 `yawning` 框連續出現 500 毫秒才記一筆 `new_event=true`。同幀多框或連續出現都只算一次。
2. 模型沒有「嘴巴閉合」類別。此提案以連續 400 毫秒有達標眼睛框、且完全沒有哈欠框作為兩次事件的分隔。空畫面、未檢出或哈欠框全低於門檻時標為 `unknown`。遇到這些狀況或取樣間隔超過 150 毫秒就重新計時，仍須符合分隔條件才會計入下一次哈欠。
3. 每筆 `count` 統計最近 2,500 毫秒達標的候選事件，剛好滿 2,500 毫秒的舊事件移出。`frequent=true` 代表視窗內至少兩次，即使當下無法判讀也可能成立。目前只供比對，未接警示音或判定整體疲勞。

## 單獨展示分心分類

在專案根目錄執行下列命令，用瀏覽器開啟產生的 `results/example.html`。只需要 Python 標準函式庫。

```sh
python -m src.distraction.demo --output results/example.html
```

按兩次「下一筆」，依序查看正常駕駛、右手傳訊息和影像不可用。這[三筆合成範例](docs/distraction-examples.json)供預警和介面測試交接，缺幀時會清空分類。已有權重與錄影時，可改用[自己的回放紀錄展示](docs/distraction.md#課程展示)。

要訓練、推論或換電腦，請看[分心辨識指南](docs/distraction.md)。要調整共用欄位，請一起更新範例和對應測試，並在交接註明受影響的模組。

## 本機資料配置

以下路徑以專案根目錄為基準。資料集、模型權重與訓練輸出保存在本機，由 `.gitignore` 排除於版本控制之外。

| 路徑 | 內容 |
| --- | --- |
| `datasets/Eyes_Yawning/` | 眼嘴影像與 YOLO 標註 |
| `datasets/State_Farm/` | 駕駛影像與動作分類標註 |
| `weights/` | 模型權重與部署檔 |
| `runs/`、`results/` | 訓練紀錄與實驗結果 |

</details>
