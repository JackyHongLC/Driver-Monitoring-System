# Driver Monitoring System｜駕駛疲勞與分心監測系統

本專題以車內攝影機影像辨識駕駛的疲勞徵兆與分心行為，目標是在駕駛持續閉眼、頻繁打哈欠或使用手機時，透過監測介面提供即時提醒。

## 要改哪裡？

三位組員按當次任務分工，可共同開發或換人接手。先看下表找入口，再看[最新交接](AGENTS.md)和[分支操作](CONTRIBUTING.md)。功能分支可能比 `main` 多出尚未合併的程式。

| 想修改的功能 | 從哪裡開始 | 交給下一個模組的內容 |
| --- | --- | --- |
| 對齊正面與側面錄影 | [讀取影格](src/video.py) · [雙路回放](src/monitor.py) | 正面給疲勞、側面給分心，按時間配對。即時攝影機待整合 |
| 正面眼嘴偵測 | [單幀轉接提案](src/fatigue/adapter.py) · [疲勞分支原範例](https://github.com/JackyHongLC/Driver-Monitoring-System/blob/ddbda15aa8a8324977d8a6abb5e9e6e18d29480e/src/webcam_test.py) | YOLOv8 眼嘴框、類別與分數，格式待確認 |
| 分心分類 | [單幀推論](src/distraction/model.py) · [錄影回放](src/distraction/replay.py) · [訓練](training/train_distraction.py) · [換機重測](training/evaluate_distraction.py) | MobileNetV3 動作代碼、名稱、分數與影像有效性 |
| 閉眼與分心預警 | [離線計時提案](src/warning/replay.py) | 各路的時間、狀態與持續毫秒數，待接介面 |
| 畫面、聲音、事件紀錄 | `src/ui/` 待實作 | 顯示辨識與警示結果，保存事件時間和原因 |
| 分心模型部署 | [匯出](src/distraction/__main__.py) · [多張比對](src/distraction/compare.py) · [換機核對](src/distraction/deployment.py) | ONNX、同名 JSON 清單與本機比對報告。Jetson Orin Nano 的 TensorRT FP16 推論待實測 |
| [Jetson 部署步驟](docs/distraction.md#6-在-jetson-orin-nano-檢查環境) | [環境檢查](src/distraction/jetson.py) · [建置引擎](src/distraction/build_engine.py) · [比對分數](src/distraction/compare_engine.py) · [量測效能](src/distraction/benchmark_engine.py) | 核對分類與分數，再量測引擎延遲和 FPS。實機待測 |

兩個模型看不同角度。正面要看清眼睛與嘴巴，側面要能辨識手部與上半身動作。兩路各自推論，再把時間相近的結果交給預警模組。單一視角只驗證對應功能，避免用另一側的影像補缺幀。

## 雙視角錄影回放（整合提案）

準備同一位駕駛、同一時段的兩段授權錄影。先用 Python 和 OpenCV 檢查時間，無須權重，也不會寫出影像或推論檔。以下假設兩路起點相同，時間差上限 20 毫秒僅供示範。

```sh
python -m src.monitor --front results/front.mp4 --side results/side.mp4 --tolerance-ms 20 --check-sync
```

`front_max_gap_ms` 和 `side_max_gap_ms` 分別顯示各路相鄰可讀影格的最大間隔，少於兩幀時為 `null`。`max_abs_skew_ms` 只統計成功配對且兩邊皆可讀的最大絕對時間差。請一起看單路筆數，配對很少時差值仍可能很小。程式只核對錄影時間戳，實際動作是否同步仍需人工確認。

確認校時後，用相同的時間參數加上兩份可信的本機權重執行推論。環境需含分心模組套件與 `ultralytics`。單獨執行分心模組無須安裝 YOLO。

```sh
python -m src.monitor --front results/front.mp4 --side results/side.mp4 --fatigue weights/fatigue.pt --distraction weights/distraction.pt --tolerance-ms 20 --output results/monitor.jsonl
```

1. **先校時**。找兩路都拍到的同一事件。若拍手出現在正面第 1,200 毫秒、側面第 1,000 毫秒，加入 `--side-offset-ms 200`。側面較早開始則填負數。固定幀率影片若時間戳不可用，可各自指定 `--front-fps` 和 `--side-fps`。長錄影請在尾端再次檢查是否漂移。
2. **核對配對**。程式按順序比較兩路最早尚未使用的影格，在上限內就配對，否則只輸出較早的一路。每幀最多使用一次。摘要的 `paired` 是時間配對筆數，`both_valid` 是配對且兩張都讀取成功的筆數。若後者為零，命令回傳 1，請檢查錄影和校時。
3. **判讀資料**。每行以較早的校正時間作為 `timestamp_ms`，`skew_ms` 是側面減正面的毫秒差，未配對時為 `null`。`fatigue` 和 `distraction` 各自保留校正時間。缺少的一路用該行時間標記 `valid=false` 並清空結果。正面有效但無眼嘴框時 `detections=[]`，無法據此判定清醒。分心單路展示請繼續使用原本的回放命令。

本工具只處理錄影。若只有一台攝影機，需另用該角度的標註資料驗證兩個模型，再決定是否可共用。

## 從雙路錄影試算預警（提案）

用 Python 標準函式庫讀取上一步的 JSONL。以下數值只示範操作，尚未用實拍資料校準。

```sh
python -m src.warning.replay results/monitor.jsonl --eye-ms 1000 --distraction-ms 2000 --max-gap-ms 250 --min-score 0.7 --output results/warnings.jsonl
```

每列的 `closed_eye` 和 `distraction` 分別使用正面和側面的時間戳。各路只累積連續觀測，間隔超過 `--max-gap-ms` 就重新計時。正面只看達標的眼睛框，側面將同一類別表中所有非正常駕駛動作合併計時。此版不判斷哈欠頻率或整體疲勞。

| 輸出 | 介面如何解讀 |
| --- | --- |
| `pending` → `warning` | 正在累積 → 持續時間達到該路門檻。兩路可同時觸發 |
| `clear` | 觀測到睜眼或正常駕駛，立即清除該路計時 |
| `unknown` | 讀取失敗、低信心、沒有眼睛框或睜閉眼結果矛盾。中斷該路計時，不能顯示為正常 |
| 通道為 `null` | 這筆只有另一路的觀測。不要複製上一幀或據此解除警示，下一筆以該路實際間隔判斷 |

沒有錄影也可用 `python -m unittest discover -s tests -p "test_warning.py"` 重播合成案例。

## 沒有攝影機或權重也能開始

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
