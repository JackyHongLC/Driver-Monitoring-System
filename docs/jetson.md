# Jetson Orin Nano 雙視角部署

從專案根目錄執行。請只使用可信來源的檔案，雜湊只用來檢查傳輸是否一致。引擎留在建置的板子上，換板、升級 TensorRT 或換權重後使用新目錄重建。

## 電腦端準備

若使用 12/22 展示用的 `orin-dashboard.zip`，解壓縮後進入 `orin-dashboard`。包內已有兩份原始權重、ONNX、清單與側面比對樣本，可跳過電腦端匯出。先在 Orin 上確認 Python 3.10 以上、可用 CUDA 的 PyTorch 與相容的 torchvision、Pillow、NumPy、OpenCV、Ultralytics 8.4.56。TensorRT 路線另需板端 TensorRT Python 和 trtexec。請依板子實際的 JetPack 版本選擇 PyTorch。[NVIDIA 安裝說明](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)

**最快看到畫面**。在板上執行以下指令，等終端機顯示網址，再用同一台板子的瀏覽器開啟 `http://127.0.0.1:8765/`。允許攝影機權限後選正面或側面來源，也可先用影片回放。若要改跑 TensorRT，先按 Ctrl+C 關閉此服務。

```sh
python3 -m src.dashboard --device cuda:0
```

**在 Orin 建置並使用 FP16 引擎**。第一次執行第一行，在板上檢查環境與 CUDA NMS、依序建置兩路引擎，並以固定樣本比對側面輸出。建置成功後，每次展示只需第二行。若建置中斷，可查看終端機列出的暫存目錄，再重跑第一行。更換模型或軟體版本時，可用 `python3 -m src.orin_build results/orin-v2` 建立新版本，啟動時使用該次印出的指令。

```sh
python3 -m src.orin_build
python3 -m src.dashboard --fatigue results/orin/front/front.engine --distraction results/orin/side/model.engine
```

**量板上的速度**。服務啟動後，先暫停網頁辨識，另開終端機從專案目錄執行 `python3 -m src.dashboard_probe`。它用專案內的示意圖送出 1 次暖機和 30 次雙路請求，顯示每秒處理組數與 HTTP 往返 P95。這個數字涵蓋 JPEG 解碼、兩個模型和預警處理。鏡頭取像、瀏覽器編碼及螢幕更新須另以實拍觀察。展示前在停放的車內確認遮住鏡頭會顯示無法判讀，並確認警示能觸發及解除。

### 從原始權重重做匯出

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
