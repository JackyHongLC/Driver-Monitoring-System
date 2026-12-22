# Jetson Orin Nano 雙視角部署

從專案根目錄執行。請只使用可信來源的檔案，雜湊只用來檢查傳輸是否一致。引擎留在建置的板子上，換板、升級 TensorRT 或換權重後使用新目錄重建。

## 雙 YOLO 網頁與 TensorRT FP16

此流程供 `src.dashboard` 的 `yolo-pose` 模式使用。下方 MobileNetV3 側面分類器的指令不適用此模式。

### 在目標板建置

板端實測環境為 L4T 36.4.3、TensorRT 10.7、CUDA 12.6、PyTorch 2.5.0a0 NVIDIA 版、Ultralytics 8.3.59。依 README 準備正面 `best.pt`、側面 `yolo11n.pt` 和 `yolo11n-pose.pt`。先關閉面板以釋放 GPU 記憶體，再在根目錄執行下列命令。每次建置使用新的資料夾。

```sh
export YOLO_AUTOINSTALL=false OMP_NUM_THREADS=2
python3 -m src.drive_trt results/drive-fp16
python3 -m src.dashboard --device cuda:0 --trt-dir results/drive-fp16
```

匯出器以 CPU 產生動態形狀的 ONNX，opset 17。各模型用獨立程序建置，批次 1，工作區上限 512 MiB。正面眼嘴最長邊 640，側面物件通常為 416、手機複檢為 640，骨架為 320。保留原 YOLO 前處理、姿勢規則與警示計時。建置允許 FP16，部分運算仍可使用其他精度。啟動時核對三份引擎的角色與雜湊。請保留每個 .engine 旁的 .engine.json。

`launch.sh` 會優先使用 `results/active-trt` 指向的引擎目錄。沒有該目錄時使用原始權重。手動改回 PyTorch 可停止目前的面板後執行 `python3 -m src.dashboard --device cuda:0`。請勿同時佔用 8765 埠。

### 用相同影格重測

先啟動 PyTorch 面板，不在瀏覽器開鏡頭。另開終端機執行以下命令，裝置編號依現場確認。

```sh
python3 -m src.drive_compare --front 2 --side 0 --output results/comparison.json
```

讀取兩支攝影機後，30 組 JPEG 保存在程序記憶體。依畫面提示先停止 PyTorch、啟動 TensorRT，待出現網址再按 Enter。每版暖機 10 組，同批資料測 3 輪。報告列出 HTTP 往返與伺服器計時的中位數、P95，及眼、嘴、行為、警示四個欄位的一致筆數。不同影像只有 30 組，無人工標註。一致率不能當作辨識準確率。此測試經過 /frame，不寫警示照片，也不含取像、瀏覽器編碼和畫面更新。

### Orin Nano Super 雙鏡頭實測

使用 MAXN_SUPER、兩支 C270 各 640 × 480，正側各一張算一組。正面 YOLOv8n，側面 YOLO11n 和 YOLO11n-Pose。保持手機複檢、眼嘴複檢及警示門檻。兩種測試的分母不同，請分別引用。

| 量測 | PyTorch CUDA | TensorRT FP16 | 相對變化 |
| --- | ---: | ---: | ---: |
| 雙鏡頭 Chromium 每秒有效完成組數 | 3.59 | 4.89 | +36.4% |
| 固定影格每秒 HTTP 回應組數 | 7.27 | 9.63 | +32.6% |
| 固定影格 HTTP 往返 P95 | 158.5 ms | 121.1 ms | −23.6% |
| 固定影格服務端耗時中位數 | 143.8 ms | 104.9 ms | −27.1% |

實拍以獨立無頭 Chromium 開啟雙路檢查頁，兩種後端都靜音、使用隔離的測試資料庫，開始後約 5 秒才取樣，各量 15 秒，分別取得 54 與 73 組有效回應。FPS 以首末有效回應間的間隔數除以經過秒數。兩次實拍的內容不同，這是短時觀測，沒有計入實體螢幕刷新及聲音播放。

固定影格先測 PyTorch，建置後使用記憶體中同一批 JPEG 測 TensorRT，再重測 PyTorch 為 6.98 組／秒。每版以 30 組影格各跑 3 輪，10 組暖機不列入。眼睛、嘴巴、分心動作與警示欄位各 90/90 一致，未比較所有框座標及分數。以 TensorRT inspector 確認三個引擎皆含 FP16 標記。未以標註資料評估準確率。

### 雙路並行與紅色長音實測

桌面啟動器沿用 `--trt-dir`。新版 [FastYOLO](../src/fast_yolo.py) 直接執行 TensorRT 10 的動態引擎，重用每個模型的緩衝區與 CUDA 串流。兩路影像可同時解碼及推論，同組結果到齊才更新預警與紀錄。正面與放大複查仍用 640，物件用 416、手機複查 640，骨架用 320。需要回到原本的 Ultralytics 模型執行方式時，加上 `--standard-trt`。此參數只切換推論路徑，網頁和資料庫仍沿用新版。

[鏡頭取像](../src/ui/drive/sources.js) 在兩台 C270 共用 USB 時要求各 640 × 480、最高 20 FPS。每次只送出一個請求，等候回覆時可預先編碼下一組。準備超過 100 ms 尚未送出的畫面會重新取樣。重複影格不當作新證據，缺幀保留無效狀態。行車紀錄重用寫入連線，採 SQLite WAL、同步等級 FULL。未改動電源模式、時脈、模型權重或警示門檻。

| 雙路檢查頁 | 取樣秒數 | 有效組數／完成組數 | 有效組／秒 | 伺服器 P95 |
| --- | ---: | ---: | ---: | ---: |
| 原 TensorRT 版 | 25.06 | 123／123 | 4.91 | 178.3 ms |
| 並行版 | 25.07 | 375／375 | 14.96 | 61.5 ms |
| 並行版再測 | 30.05 | 464／464 | 15.44 | 59.2 ms |

同一台 Orin、兩支 C270、1366 × 768 獨立無頭 Chromium、靜音、開啟框線與 SQLite，按開始約 5 秒後計數。舊版透過測試瀏覽器指定與新版相同的取像條件。以網頁收到兩路都有效的結果數除以完整觀測時間，包含瀏覽器取像、JPEG、請求、推論、預警、寫入與介面更新迴圈。前兩次觀測的比值為 3.05 倍。另測首頁 15.02 秒有 264 組有效回應，約 17.57 FPS。各段實拍內容不同，結果未包含實體螢幕刷新或長時間熱穩定度。伺服器 P95 只計後端處理。

固定影格另測 `/frame`，同批 30 組 JPEG 重播三輪，暖機 10 組不計。桌面正式服務前後為 14.20 與 24.12 組／秒。眼、嘴、行為、警示和偵測框類別順序五項各 90／90 一致。沒有人工標註，仍需另外驗證漏報、誤報、框位置及信心分數。

L2 為兩短聲，L3 為 1.2 秒連續上升長音，持續警示時至少相隔 1.8 秒再次觸發。測試瀏覽器觸發 L2、L3、持續 L3 與手動紅色試聽，四次均回覆 `played`，PulseAudio 路由至 Jabra Speak2 40。靜音時新增事件沒有送出播放請求。音量及現場可聽度尚待實聽。

### 四項預警整合後的雙鏡頭實測

在已部署的並行版（`2feae83`）上加入[時間比例與遺失判斷](../README.md#閉眼率分心占比與恢復確認)。同機使用原三個引擎和兩支 C270，瀏覽器要求每支 640 × 480、20 FPS。測試使用隔離資料庫，包含實際攝影機、雙路推論、觸發與解除、分級、框線、網頁更新及 SQLite 紀錄。無頭 Chromium 視窗為 1366 × 768，靜音，開鏡約 5 秒後開始記錄。

| 雙路檢查頁實測 | 秒數 | 兩路都有新影像的回應 | 平均 FPS | 伺服器 P95 |
| --- | ---: | ---: | ---: | ---: |
| 正面選第二支，側面第一支 | 35.06 | 539／539 | 15.37 | 54.0 ms |
| 同一順序再測 | 45.07 | 620／620 | 13.76 | 66.7 ms |
| 對調兩支鏡頭 | 35.04 | 538／538 | 15.35 | 52.5 ms |

平均以有效回應數除以完整取樣時間。三輪皆超過每秒 10 組，不能據此保證每一秒或長時間運作都超過 10 組。影像有效與辨識有效分開計算。第一、三輪正面多次無法辨識眼睛，觸發遺失提示，兩個比例沒有同時滿足有效時間條件。第二輪兩路都達到有效時間要求，結束時近 30 秒眼睛可判讀 29.6 秒，側面可判讀 30 秒。此測試不含實體螢幕刷新、喇叭播放或人工標註。兩支鏡頭名稱相同，重新插拔後請核對位置。

另以合成觀測驗證比例達標、升級和恢復。第 10 秒閉眼率 20%、分心占比 30% 時同時觸發 L2，第 13 秒升 L3，恢復 0.4 秒時保持警示，滿 1 秒時解除。另經 `/video` 連續送入 52 組雙路缺幀，各路各有一筆事件，2 秒警告，5 秒升紅，無相片且未誤計為閉眼。這些時序驗證只檢查規則。

## 舊版側面分類器的電腦端準備

使用專案桌機套件及 Ultralytics 8.4.56。準備一張已授權、符合實際側拍視角的 `results/frame.jpg`，並把固定比對樣本放入 `results/check-images/`。

```sh
python -m src.check_weights --fatigue weights/best.pt --distraction weights/distraction-sam-dd-20261211.pt
python -m src.fatigue.deploy weights/best.pt results/front-export
python -m src.distraction weights/distraction-sam-dd-20261211.pt results/frame.jpg --export-onnx
python -m src.distraction.compare weights/distraction-sam-dd-20261211.pt weights/distraction-sam-dd-20261211.onnx results/check-images --bundle results/board-inputs
```

正面以固定 640 × 640、批次 1、opset 17 匯出，檢查 ONNX 並用空白畫面走一次眼嘴辨識。側面若數值超差，先依[比對指南](distraction.md)檢查。將兩份 ONNX 和各自的同名 `.onnx.json`、`results/board-inputs/` 依原相對路徑移至板端。樣本張量可還原影像，請勿提交。

## 板端建置與啟動

使用板上 JetPack 相容的 PyTorch、torchvision、TensorRT Python、trtexec、OpenCV 和 Ultralytics 8.4.56。保留板端 CUDA 套件，避免用桌機需求檔覆蓋。先檢查模組版本和 CUDA 可用性，環境檢查若有待確認事項，逐項排除後再建置。

```sh
python3 -m src.distraction.jetson --report results/jetson.json
python3 -c "import cv2, torch, torchvision, tensorrt, ultralytics; print(torch.__version__, torch.version.cuda, tensorrt.__version__, ultralytics.__version__); print(torch.cuda.get_device_name(0))"
python3 -m src.fatigue.deploy results/front-export/front.onnx results/front-orin
python3 -m src.distraction.build_engine weights/distraction-sam-dd-20261211.onnx --profile sam_dd --build results/side-orin
python3 -m src.distraction.compare_engine results/side-orin/model.engine results/board-inputs --with-python --report results/side-compare.json
python3 -m src.distraction.benchmark_engine results/side-orin/model.engine results/board-inputs --output results/side-bench
python3 -m src.dashboard --fatigue results/front-orin/front.engine --distraction results/side-orin/model.engine
```

在板端瀏覽器開啟 <http://127.0.0.1:8765/>。下次直接執行最後一行即可。兩路載入都會核對同名清單。正面使用 [Ultralytics 的 onnx2engine](https://github.com/ultralytics/ultralytics/blob/v8.4.56/ultralytics/utils/export/engine.py) 保留眼嘴類別順序，要求 FP16 和 1 GiB 工作空間，完成後重載試跑。側面另以 trtexec 建置，兩路引擎格式不同。

FP16 選項不保證每一層都採用半精度。仍需在實機用相同正面影片比較原始權重、ONNX 和引擎的眼嘴框、分數與警示起點。可用 [雙視角回放](../README.md#雙視角錄影回放整合提案) 的 `--fatigue` 分別指定三種格式，每次另存觀測檔。側面單引擎數據無法代表雙鏡頭取像到畫面更新的延遲。
