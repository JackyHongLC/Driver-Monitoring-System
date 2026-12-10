# Driver Monitoring System｜駕駛疲勞與分心監測系統

本專題以車內攝影機影像辨識駕駛的疲勞徵兆與分心行為，目標是在駕駛持續閉眼、頻繁打哈欠或使用手機時，透過監測介面提供即時提醒。

## 要改哪裡？

三位組員按當次任務分工，可共同開發或換人接手。先看下表找入口，再看[最新交接](AGENTS.md)和[分支操作](CONTRIBUTING.md)。功能分支可能比 `main` 多出尚未合併的程式。

| 想修改的功能 | 從哪裡開始 | 交給下一個模組的內容 |
| --- | --- | --- |
| 讀取攝影機或影片 | 共用主迴圈待整合 | 同一張原圖與拍攝時間，讓兩個模型各自做前處理 |
| 眼嘴偵測 | [疲勞分支的攝影機範例](https://github.com/JackyHongLC/Driver-Monitoring-System/blob/ddbda15aa8a8324977d8a6abb5e9e6e18d29480e/src/webcam_test.py)，規劃放在 `src/fatigue/` | YOLOv8 眼嘴框、類別與分數，單幀回傳格式待確認 |
| 分心分類 | [單幀推論](src/distraction/model.py) · [錄影回放](src/distraction/replay.py) · [訓練](training/train_distraction.py) · [換機重測](training/evaluate_distraction.py) | MobileNetV3 動作代碼、名稱、分數與影像有效性 |
| 觸發或解除警示 | `src/warning/` 待實作 | 根據持續時間判斷狀態、原因及事件起訖 |
| 畫面、聲音、事件紀錄 | `src/ui/` 待實作 | 顯示辨識與警示結果，保存事件時間和原因 |
| 分心模型部署 | [匯出](src/distraction/__main__.py) · [多張比對](src/distraction/compare.py) · [換機核對](src/distraction/deployment.py) | ONNX、同名 JSON 清單與本機比對報告。Jetson Orin Nano 的 TensorRT FP16 推論待實測 |
| [Jetson 部署步驟](docs/distraction.md#6-在-jetson-orin-nano-檢查環境) | [環境檢查](src/distraction/jetson.py) · [建置引擎](src/distraction/build_engine.py) · [比對分數](src/distraction/compare_engine.py) · [量測效能](src/distraction/benchmark_engine.py) | 核對分類與分數，再量測引擎延遲和 FPS。實機待測 |

設計上由主迴圈讀取一次影像。模型描述單幀看到的行為，預警模組決定何時警示，介面依判斷結果顯示。調整眨眼容許時間時，只需改預警規則。調整警示文字時，只需改介面。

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
