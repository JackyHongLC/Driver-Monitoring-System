# Jetson Orin Nano 雙視角部署

從專案根目錄執行。請只使用可信來源的檔案，雜湊只用來檢查傳輸是否一致。引擎留在建置的板子上，換板、升級 TensorRT 或換權重後使用新目錄重建。

## 電腦端準備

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
