# 駕駛監測系統｜AI 協作與交接紀錄

這份文件供所有組員及其 AI 助手共同維護。開始工作前先讀本檔、[作品說明](README.md) 和 [協作指南](CONTRIBUTING.md)。若工具不會自動讀取本檔，可在對話開頭貼上這段話。

> 請先讀專案根目錄的 AGENTS.md，核對最新進度、相關程式與待確認事項，再處理這次任務。完成後更新負責的模組和交接紀錄，告訴我測試結果及需要其他組員配合的地方。

## 共同目標

整合車內影像、疲勞偵測、分心分類、預警判斷與即時介面。展示時應能看出駕駛行為、系統判斷、警示觸發及解除的關係。部署目標為 Jetson Orin Nano，規劃使用 ONNX 與 TensorRT FP16。

## 每次工作怎麼交接

三人分工可隨任務調整。以當次確認的工作和分支為準，期中提案與過去提交只供參考。從 [README](README.md) 找模組入口，依[協作指南](CONTRIBUTING.md)交接。只在工作重疊、共用介面變更或準備整合時協調。遇到需團隊決定的事項，記下影響、選項和待確認對象。

1. **開始前**，查看目前分支、未提交的修改及最新 `origin/main`。核對下表與實際程式、相關 PR。若無法取得遠端更新，說明目前依據的版本。保留其他人的未提交修改。
2. **動手前**，確認這次負責哪個模組、輸入來自哪裡、誰會用到輸出。跨模組變更先列出受影響的程式與相容方式，在 PR 內請相關組員確認。尚未確認的設計標為「提案」。
3. **完成後**，只更新自己負責的狀態列，並在文末追加一則交接。附上實際測試、限制與下一步。尚未執行的測試寫「未測」並交代理由。將紀錄與程式放在同一個分支及 PR，合併後其他人才能從主線取得。
4. **合併時**，若兩人同時追加紀錄，保留雙方內容。若同一介面出現兩套定義，先對照程式與已核准的決議，再更新共同約定和使用端。

這是公開儲存庫。紀錄使用模組名、分支名或 PR 編號。資料集、權重、影片、金鑰、私人連結、個人電腦路徑與完整 AI 對話留在本機。唯一已核准的權重例外是 [2026-12-11 側拍推論檔](docs/distraction.md#已訓練的側拍權重)，原始訓練檔與後續模型仍留本機。

## 本分支的模組現況

占位目錄只反映本分支。其他分支可能已有實作，接手前先核對遠端，避免重做。

| 模組與路徑 | 目前進度 | 下一步或依賴 |
| --- | --- | --- |
| 雙視角回放 `src/monitor.py` | [整合提案](README.md#雙視角錄影回放整合提案)支援固定偏移或兩點校時，與即時推論共用[雙路權重核對](README.md#換機後核對雙路權重) | 用同步實拍的第三個事件確認校時誤差，再核對遮擋與預警 |
| 雙鏡頭 [取像](src/cameras.py) 與 [推論](src/live.py) | [試跑提案](README.md#雙鏡頭推論試跑提案)可另存雙路觀測，分路統計取樣間隔與預警運算完成時的延遲 | 實機確認鏡頭位置、時間差、斷線處理與顯示及寫檔的影響 |
| 疲勞偵測 `src/fatigue/` | 整合分支收錄[眼嘴訓練與獨立試跑](README.md#單獨測正面鏡頭或訓練眼嘴模型)，雙路使用單幀轉接 | 用有標註的同步實拍核對眼嘴框、缺幀與預警 |
| 分心分類 `src/distraction/` | 已提供 [SAM-DD 側拍推論權重](docs/distraction.md#已訓練的側拍權重)，可用 [Tester 分析](docs/distraction.md#tester-分心計時前的單幀分析)核對進入分心計時的單幀訊號 | 用實拍比對低頭誤判、右手傳訊息漏判及預警時間 |
| 預警 [即時](src/warning/drive.py) 與 [回放](src/warning/replay.py) | [離線提案](README.md#從雙路錄影試算預警提案)可分路計時、[回查側面動作](README.md#回查分心持續時間與警示起點)及[比對人工標註](README.md#用人工標註核對分心警示) | [即時比例、遺失及恢復](README.md#閉眼率分心占比與恢復確認)已整合至 `main` 並部署至 Orin，待以標註片段核對門檻與誤報 |
| 哈欠 [src/warning/yawns.py](src/warning/yawns.py) | 即時面板與回放共用[哈欠候選計次](README.md#從正面觀測試算哈欠次數提案)，只供對照 | 用實拍核對遮擋及分隔條件 |
| 監測介面 [即時視窗](src/ui/display.py) 與 [回放](src/ui/warnings.py) | [雙路展示](README.md#先看雙路預警展示)可看動作、分數和哈欠候選。回放支援警示統計、跳轉和[人工標註篩選](README.md#用人工標註核對分心警示)。[行車守護](src/ui/drive/index.html)支援[單雙鏡頭辨識與影片回放](README.md#啟動行車守護)、[辨識框、FPS、分級警示與本機事件報告](README.md#板端事件與報告) | [板端紅色長音](README.md#切換加速與提示音)已驗證 Jabra 路由。新增比例和恢復進度，待實聽及實拍核對 |
| 訓練與部署 `training/`、`src/distraction/` | 已完成 [SAM-DD 全量訓練](docs/distraction.md#sam-dd-側拍全量訓練)、[Val 獨立評估](docs/distraction.md#val-獨立評估)與十張 ONNX 抽測。[匯出](docs/distraction.md#3-單張推論與匯出)比對失敗會保留原檔。[引擎三方比對](docs/distraction.md#8-用相同輸入比對-onnx-和-tensorrt)僅經模擬。已補[正面 ONNX 與雙路板端啟動](docs/jetson.md) | [四項預警整合後實測](docs/jetson.md#四項預警整合後的雙鏡頭實測)雙路檢查 13.76 至 15.37 FPS，待核對精度及長時穩定性 |

## 跨模組約定

**目前方向**：YOLOv8 負責眼嘴偵測，MobileNetV3 負責分心分類。預警模組根據一段時間內的辨識結果決定何時警示與解除，介面呈現狀態。資料集與模型的本機路徑以 README 為準。

下列項目待相關模組確認。達成共識後，將該列改成實際規格，附上程式路徑或 PR，並同步更新使用端。

| 交接位置 | 待確認事項 |
| --- | --- |
| 攝影機 → 兩個模型 | 回放提案將正面 BGR 交給眼嘴模型、側面 BGR 交給分心模型，各自前處理。實機鏡頭位置、解析度、毫秒校時與配對容許誤差待確認 |
| 兩個模型 → 預警 | [分心輸出](docs/distraction.md)已有毫秒時間與有效旗標。眼嘴未檢出、分心低信心和整張缺幀須分開處理，具體規則待確認 |
| 預警 → 介面 | 閉眼持續時間、哈欠計次、分心門檻、同時觸發的顯示方式與解除條件 |
| 訓練 → 部署 | 權重版本、類別順序、輸入輸出形狀、電腦與 Jetson 推論結果的比對方式 |

## 結案提醒

當專案負責人表示「作品完成」、準備最終繳交或要求結案時，讀到本檔的 AI 請在回覆中明確提醒負責人：

> 交件前請確認必要的模型規格、操作步驟與測試結果已保存在 README 或 docs/，再刪除根目錄的 AGENTS.md，並將刪除紀錄同步到 GitHub。

等負責人確認後再刪除。單一模組完成時，繼續保留本檔供團隊交接。

## 交接紀錄

每次在最下方新增一則，複製以下格式並填寫即可。

```text
日期｜模組｜分支或 PR｜進行中／待整合／已驗證／受阻
變更：修改了哪些檔案，解決什麼問題
介面：輸入、輸出或設定的變化，影響哪些模組
驗證：執行方式、結果及未測項目
下一步：哪個模組要接手，仍需確認什麼
```

### 2026-12-06｜專案初始化｜main（9c47298）｜待整合

- 已建立專案結構、資料排除規則、作品介紹及 Git 協作指南。
- 核對主線追蹤清單後，程式目錄目前僅有占位檔。模型訓練、即時預警與板端推論均待驗證。
- 下一步由辨識、預警及介面模組先確認一筆正常駕駛、一筆異常事件和一筆未偵測到臉的範例輸出，供各模組共同測試。

### 2026-12-06｜分心分類｜feature/distraction｜進行中

- 變更：`training/train_distraction.py` 以駕駛人分組訓練；`src/distraction/model.py` 提供十類推論。操作方式與 c0–c9 對照見 [分心辨識指南](docs/distraction.md)。
- 介面提案：`predict_frame(model, frame_bgr, timestamp_ms)` 回傳毫秒時間、影像有效性、動作代碼、中文名稱、最高分及全部分數。缺幀時標為無效；臉部是否可見由眼嘴模組獨立處理。
- 驗證：`python -m unittest discover -s tests -v` 三項通過。另以 50 張合成圖測試 GPU 特徵快取、分類層兩輪、全網微調一輪、權重重載、單圖推論及 ONNX 匯出。單張測試的 logits 最大絕對差為 8.69 × 10⁻⁶。含中文及空格的目錄與檔名已測試。
- 正式 ZIP 路徑及標註檢查通過。訓練 21 人共 18,047 張，驗證 5 人共 4,377 張，兩組各有十類。此項檢查只抽讀兩張圖片，尚未量測正式準確率。
- 下一步：正式訓練後檢查各類召回率與正常駕駛誤報。請預警與 UI 模組確認低信心、缺幀、時間戳處理，再以同一攝影機的實拍影片測試。

### 2026-12-06｜分心分類｜feature/distraction｜待整合

- 新增按駕駛人分組後的分層抽樣、兩套類別表、混淆矩陣衍生指標及 [SAM-DD 重製方法](docs/distraction.md)。State Farm 已做檔案結構和分組檢查。課程研究的小規模訓練採 NTU SAM-DD 的側拍樣本。
- 驗證：五項測試通過。GTX 1060 上分類層五輪、微調兩輪，最優模型重載後的驗證混淆矩陣與原始紀錄相同。十類各抽一張的 PyTorch 與 ONNX 預測一致。完整權重和逐輪數據只保存在本機。
- 提案：依 checkpoint 解析 sam0–sam9 或 c0–c9。兩組的 0 均為正常駕駛，其餘編號意義不同。預警與介面應保留代碼前綴，缺幀時不沿用上一筆預測。待驗證實拍視角及 Jetson 延遲。

### 2026-12-08｜分心分類與部署｜feature/distraction｜待整合

- 匯出時將類別表名稱寫入 ONNX，另產生含 SHA-256、類別順序與前處理規格的 JSON。換機時照[分心辨識指南](docs/distraction.md)核對兩檔。原有單幀輸出欄位維持相容。
- Windows CPU 執行 `python -m unittest discover -s tests -v`，10 項通過。涵蓋兩套類別表、檔案不符、無第三方套件的核對指令，以及中文路徑匯出。未訓練模型與一筆合成輸入的 PyTorch、ONNX Runtime logits 最大絕對差約 9.31 × 10⁻¹⁰。
- 本次使用 Python 3.11、PyTorch 2.12、ONNX 1.21、ONNX Runtime 1.28，未重測需求檔指定版本。沿用 opset 17 的 TorchScript 匯出器，在本次環境有棄用警告。
- 下一步以正式權重及固定樣本批次比對，記錄各類差異。此工作目錄未備正式資料與權重，另一台電腦及 Jetson 實機尚未驗證。

### 2026-12-09｜分心輸出與協作｜feature/distraction｜待整合

- README 依功能列出修改入口。預警與介面可直接讀取正常、右手傳訊息、缺幀三筆合成資料。既有推論欄位不變。
- Windows CPU 執行 `python -m unittest discover -s tests -v`，11 項通過。新測試比對範例和 `predict_frame`，未測雙模型串接或板端。
- 核對疲勞分支 `ddbda15` 時，攝影機範例仍自行取像和繪圖。整合前需確認共用影格、眼嘴觀測格式和沒偵測到眼睛時的表示方式。

### 2026-12-09｜分心模型匯出比對｜feature/distraction｜待整合

- [多張比對工具](src/distraction/compare.py)逐張比較 PyTorch 與 ONNX Runtime，記錄模型、影像、輸入張量的雜湊和兩組分數。執行方式見[分心辨識指南](docs/distraction.md)。單幀輸出與部署清單格式維持相容。
- Windows CPU、Python 3.11、PyTorch 2.12、ONNX Runtime 1.28 執行 `python -m unittest discover -s tests -v`，14 項通過。未訓練模型對兩張合成影像的最高分類均一致。刻意改動權重後兩張均不一致，工具回傳失敗。另測空目錄、損壞影像和錯誤類別表。匯出器仍有棄用警告。
- 此處缺正式權重與授權樣本，尚未量測實拍準確率或 Jetson 效能。下一步在有權重的電腦保存固定樣本比對報告，供板端核對。

### 2026-12-09｜分心錄影回放｜feature/distraction｜待整合

- 依[錄影回放步驟](docs/distraction.md#用錄影測試分心分類)更新電腦端 OpenCV 相依套件。輸出 JSONL 每行沿用單幀格式，取圖失敗時清空分類。可選擇在長時間間隔加一筆無效觀測。這項設定尚待預警模組確認。
- Windows CPU、Python 3.11、OpenCV 4.13 執行 `python -m unittest discover -s tests -v`，18 項通過。以未訓練模型和三幀合成 MJPEG 錄影驗證 0、100、200 毫秒輸出。另以模擬擷取測試缺幀、恢復、時間倒退、提前結束與既有檔案保護。
- 本次未使用正式權重、實拍影像、攝影機或 Jetson。疲勞分支 `ddbda15` 仍自行開啟攝影機。整合前應沿用同一來源的影格與時間，先用獲授權錄影核對兩個模型，再測預警。

### 2026-12-09｜Jetson 環境檢查｜feature/distraction｜待實機

- 新增只用 Python 標準函式庫的檢查工具。記錄裝置樹模組編號、Jetson Linux、可查到的套件與 `trtexec` 選項。分心輸出與 ONNX 清單格式維持相容。
- Windows CPU、Python 3.11 執行 `python -m unittest discover -s tests -v`，24 項通過。板型與工具選項使用模擬資料。另以 `python -S -m src.distraction.jetson` 檢查本機，正確列出非目標平台與缺少工具，回傳 1。
- 接上目標板後執行 `python3 -m src.distraction.jetson --report results/jetson.json`，依[分心辨識指南](docs/distraction.md)核對環境，再選擇引擎建置方式。本次未取得實機報告，尚未建立引擎或量測板端推論。

### 2026-12-09｜TensorRT 引擎建置工具｜feature/distraction｜待實機

- 依[分心辨識指南第 7 節](docs/distraction.md#7-在目標板建置-tensorrt-引擎)核對 ONNX 清單與本機工具。指定 `--build` 才會執行建置。每次使用新目錄保存引擎、來源與環境紀錄、命令輸出。單幀介面維持相容。
- Windows CPU、Python 3.11 執行 `python -m unittest discover -s tests -v`，29 項通過。以模擬工具測試兩種建置選項、錯誤來源、失敗或空輸出及舊檔保護。
- 尚無實機引擎、各層精度或效能證據。接手時在目標板核對版本和正式模型，建置後先以同批樣本比對分類及分數，再量測延遲與 FPS。

### 2026-12-09｜跨電腦比對 TensorRT 分數｜feature/distraction｜待實機

- 依[分心辨識指南第 8 節](docs/distraction.md#8-用相同輸入比對-onnx-和-tensorrt)，電腦端用 `compare --bundle` 保存輸入，板端用 `compare_engine` 對照 ONNX。單幀介面及既有部署清單格式不變。
- Windows CPU、Python 3.11 執行 `python -m unittest discover -s tests -v`，32 項通過。用合成影像實跑 PyTorch 和 ONNX，模擬 TensorRT 核對換機讀取、分類差異、檔案損壞及工具失敗。
- 待取得正式模型、可跨裝置使用的樣本與 Orin Nano，實測分數差異，再量測暖機後延遲和 FPS。輸入可還原影像，請勿上傳。

### 2026-12-09｜單一分心引擎效能量測｜feature/distraction｜待實機

- [第 9 節](docs/distraction.md#9-量測引擎延遲與-fps)新增 `benchmark_engine` 命令。與分數比對共用引擎及輸入核對，保留原始時間、延遲分布和吞吐量。既有單幀與換機格式不變。
- Windows CPU、Python 3.11 執行 `python -m unittest discover -s tests -v`，38 項通過。以合成時間測試重疊傳輸、百分位和異常資料，模擬工具執行、檔案變更與失敗處理。
- 尚無 Orin Nano、正式模型及授權樣本的實測數字。接手時先完成第 6 至 8 節，再量測引擎。整合後另測取像到顯示的延遲與掉幀。

### 2026-12-09｜分心分類離線展示｜feature/distraction｜可供交接

- 執行 `python -m src.distraction.demo --output results/example.html`，開啟產生的檔案看合成範例。也能讀取既有回放 JSONL。沿用原單幀欄位與類別表，未變更其他模組。
- Windows CPU、Python 3.11 執行 `python -m unittest discover -s tests -v`，43 項通過，包含合成錄影輸出、兩種分類表和異常資料。另以 Chrome 檢查桌面與 390 像素寬度，確認切換、滑桿和缺幀清除。
- 尚待授權實拍錄影與正式權重。下次以同一段錄影確認各模組的時間與無效觀測。此展示未驗證警示、整機效能或 Jetson 部署。

### 2026-12-09｜訓練與驗證資料換機核對｜feature/distraction｜可供交接

- `python -m training.train_distraction --check-only` 現在輸出 JSON。以相同資料選項加上 `--expect-split` 和原機雜湊即可核對。新版 `best.pt` 和 `summary.json` 保存抽樣後的分組統計、雜湊與設定輪數。既有單幀輸出不變。
- Windows CPU、Python 3.11 執行 `python -m unittest discover -s tests -v`，45 項通過。合成資料在目錄、ZIP、巢狀 ZIP 的分割雜湊一致，跨組相同影像與雜湊不符會被攔下。另以隨機初始化模型訓練分類層一輪並重載權重。
- 尚未用兩台實體電腦重跑正式資料。接手時先核對分組，再記錄各類召回率、macro F1 和正常駕駛單幀誤報率。

### 2026-12-10｜最佳權重換機重測｜feature/distraction｜可供交接

- 執行 `python -m training.evaluate_distraction weights/best.pt --data 原資料路徑 --report results/validation.json`。沿用訓練指標與分類表，分別回報資料分割和混淆矩陣是否一致。單幀輸出維持相容。
- Windows CPU、Python 3.11 執行 `python -m unittest discover -s tests -v`，48 項通過。另以合成影像訓練一輪，重新封裝 ZIP 後從另一個程序重測，分割雜湊和混淆矩陣相同。已測舊權重缺少雜湊、矩陣差異和不符資料會停止或提示。
- 尚缺正式權重、對應授權資料和第二台電腦的實測結果。接手時依[重測說明](docs/distraction.md#換機後重測最佳權重)核對後再做 ONNX 比對。

### 2026-12-10｜SAM-DD 選樣與訓練驗證｜feature/distraction｜可供交接

- `python -m training.prepare_sam_dd` 預設依檔名數字排序。重測舊模型優先沿用原轉換檔，必要時用原始 ZIP 加 `--archive-order`。既有訓練輸入及單幀輸出格式不變。
- Windows CPU、Python 3.11 執行 `python -m unittest discover -s tests -v`，52 項通過。兩份正反順序的合成 ZIP 轉換後分割雜湊相同，訓練 22 組共 2,000 張，驗證 6 組共 500 張。
- 另外用 50 張合成色塊、隨機初始化模型，分類層與微調各跑一輪，重測分割雜湊和混淆矩陣一致。正式資料和 Jetson 未測。下一步用已授權的原始資料核對選樣與驗證指標。
- 疲勞分支 `ddbda15` 的訓練程式會寫入 `local_data.yaml`，本分支已忽略新產生的同名檔案。該分支歷史中的本機設定、權重和影像仍需在整合前處理。

### 2026-12-10｜雙視角錄影回放｜feature/distraction｜整合提案

- `src.monitor` 分別讀取正面和側面錄影，校時後按毫秒配對。眼嘴轉接沿用疲勞分支 `ddbda15` 的類別名稱與 0.35 門檻，輸出原圖 xyxy 座標。分心單幀介面維持原樣。缺幀與未檢出分開記錄，預警端不可直接解讀為清醒。
- Windows CPU 跑過 63 項免訓練測試，暫緩訓練而略過 1 項。新增測試可用 `python -m unittest discover -s tests -p "test_monitor.py"` 和 `python -m unittest discover -s tests -p "test_fatigue_adapter.py"` 重跑。
- 以隨機權重 YOLOv8n、MobileNetV3 及兩段各 3 幀的合成影片試跑。側面起點延後 100 毫秒、容許差 10 毫秒，得到 2 筆雙路有效、正面與側面各 1 筆單路結果。尚無同步實拍驗證，未測辨識準確度、即時雙鏡頭和 Jetson 效能。下一步請用同段實拍片與兩份正式權重核對同步和各自辨識結果，再決定預警規則。

### 2026-12-10｜免權重校時檢查｜feature/distraction｜可供交接

- `python -m src.monitor --front results/front.mp4 --side results/side.mp4 --tolerance-ms 20 --check-sync` 只需 OpenCV 和兩段錄影。推論沿用同一配對流程，新增摘要欄位，逐幀輸出不變。
- Windows CPU 免訓練測試 66 項通過。可用 `python -m unittest discover -s tests -p "test_monitor.py"` 重測雙路。模擬正面缺一幀時量到最大間隔 200 毫秒，側面 110 毫秒，雙路可讀配對最大差 5 毫秒。合成 MJPG 兩種模式摘要一致。
- 尚無兩路同步實拍片。請在片頭和片尾比對同一動作，確認時間偏移及漂移，時間戳相近無法證明動作同步。

### 2026-12-10｜雙路預警回放｜feature/distraction｜整合提案

- 接續雙路回放 `ff71d3e`，讀取原有逐幀格式。疲勞分支 `ddbda15` 仍為獨立取像，不需改動。執行方式見 [README](README.md#從雙路錄影試算預警提案)。本輪未合併分支。
- Windows CPU 跑過 73 項免訓練測試。用 `python -m unittest discover -s tests -p "test_warning.py"` 可重跑新增 7 項。合成資料分別在 200 與 300 毫秒觸發閉眼與分心，並測過解除、異步取樣、低信心、缺幀、長間隔、混用類別表及錯誤檔案。這些數值只供測試。
- 交給介面的兩欄為 `closed_eye`、`distraction`。通道為 `null` 表示該筆沒有該路樣本，`unknown` 表示無法判讀。未配對且兩邊都無效時，原格式無法回推哪一路讀取失敗，兩路都標為未知。單一閉眼框也可能被計時，尚未驗證遮擋與誤報。
- 下一步用兩段同步實拍片校準分數、持續時間及恢復規則，並接上介面。尚未實作哈欠計次，未測即時攝影機及 Jetson。

### 2026-12-10｜預警介面與雙鏡頭取像檢查｜feature/distraction｜整合提案

- 在專案根目錄執行 `python -m src.ui.warnings --output results/dual-warning.html`。內建展示透過 `3509e84` 的預警邏輯產生 17 筆合成資料。傳入預警 JSONL 可換成自己的回放，原本的分心和預警格式均不變。
- Windows CPU 免訓練測試 84 項通過，含 7 項模擬鏡頭與 4 項介面測試。可用 `python -m unittest discover -s tests -p "test_cameras.py"` 和 `python -S -m unittest discover -s tests -p "test_warning_ui.py"` 分別重跑。
- 用兩段各 3 幀的合成影片與隨機權重 YOLOv8n、MobileNetV3 跑完推論、計時與 HTML 產生，保留 2 筆雙路和 2 筆單路紀錄。離線 Chrome 在 1366×800 和 390×844 視窗檢查播放、暫停、跳至警示、缺樣本和無法判讀。未驗證實拍準確度。
- 實機待依 [雙鏡頭檢查](README.md#接上雙鏡頭後先檢查取像)核對裝置與取圖時間。疲勞分支 `ddbda15` 的獨立範例會開啟裝置 0，請避免同時占用。尚未開啟實體鏡頭、串接即時推論或測試 Jetson。

### 2026-12-10｜雙鏡頭推論試跑｜feature/distraction｜整合提案

- `python -m src.live --help` 查看參數。與錄影回放共用模型載入和分流，與 `src.cameras` 共用鏡頭開啟及釋放。請勿同時執行疲勞分支 `ddbda15` 的裝置 0 範例。輸出預警檔可直接交給 `src.ui.warnings`。
- 未配對的觀測列新增 `unpaired_view`。單路讀取失敗時只中斷該路計時。舊檔仍可讀，僅在舊格式兩邊皆無效而無法辨別來源時，兩路同時標記未知。模型單幀輸出和介面使用的預警格式不變。
- Windows CPU 免訓練測試 97 項通過。用 `python -m unittest discover -s tests -p "test_live*.py"` 重跑 10 項取像推論測試。另以兩段 MJPG 模擬鏡頭、隨機權重 YOLOv8n 和 MobileNetV3 驗證。3 次取樣的模擬時間差為 3、20、2 毫秒，容許 10 毫秒，得到 2 組有效配對、4 筆預警並產生 HTML。
- 未開實體攝影機，未測準確率與 Jetson。下一步用同步實拍和正式權重核對誤報，量測串行推論是否使取樣間隔超過允許中斷時間。

### 2026-12-10｜雙鏡頭試跑計時｜feature/distraction｜可供交接

- `src.live` 在原有結束摘要增加各路取圖間隔、超出計時上限次數和每秒有效配對數。沿用 `6553e9c` 的命令和預警 JSONL 格式，無須修改介面。請分開看雙鏡頭試跑與單一 TensorRT 引擎的量測。
- Windows CPU 免訓練測試 101 項通過。可用 `python -m unittest discover -s tests -p "test_live_cli.py"` 重跑。合成時鐘在上限 150 毫秒時，正面三個間隔皆為 150，側面為 170、130、140，兩路超限次數分別為 0、1。另用兩段合成影片和隨機權重驗證超差拆列後仍能產生預警頁面。
- 模擬時鐘僅驗證統計邏輯，未測實體攝影機與 Jetson。接上實機後保留同一組參數和摘要，檢查各路 `over_gap` 與 `readable`，再調整推論速度或鏡頭設定。

### 2026-12-10｜雙路即時狀態面板｜feature/distraction｜整合提案

- `python -m src.ui.display` 用合成案例預覽。沿用 `4764888` 的雙鏡頭命令並加 `--display` 可看實際試跑狀態。預設無視窗，預警 JSONL 格式不變。面板只讀狀態，不另開鏡頭，請勿同時執行疲勞分支 `ddbda15` 的獨立攝影機範例。
- Windows CPU 免訓練測試 108 項通過。用 `python -m unittest discover -s tests -p "test_live*.py"` 重測。兩段合成影片、隨機權重與模擬視窗完成 3 次取樣、4 次面板繪製與 HTML 回放。另檢視雙警示及缺樣本畫板，測過關窗、按鍵退出、超差拆列寫完及例外釋放。
- 視窗操作採模擬，未開實體攝影機或原生桌面視窗。待實機確認 OpenCV 視窗後端及按鍵，對照顯示開關兩組取樣間隔與每秒有效配對數。尚未測試 Jetson 或驗證實拍準確度。

### 2026-12-10｜警示起點與選用提示音｜feature/distraction｜整合提案

- 沿用 `32078a0` 的預警 JSONL。試跑可選 `--bell`，網頁可自行開啟提示音，兩者預設關閉。同列兩路觸發只提示一次，兩路分開計數。缺少樣本不會重複提示，無法判讀後再觸發視為新起點。疲勞分支 `ddbda15` 的獨立視窗未變更。
- Windows CPU 免訓練測試 112 項通過。可執行 `python -m unittest discover -s tests -p "test_warning*.py"` 與 `python -m unittest discover -s tests -p "test_live_cli.py"`。用 `python -m src.ui.warnings --output results/warning-sound.html` 產生展示。離線靜音 Chrome 在桌機及手機尺寸驗證回放，開啟後播放範例觀測到兩次音訊觸發，拖曳與跳轉未觸發，無音訊 API 仍可播放。
- 終端響鈴以記憶體模擬，未測實際喇叭、Jetson 或實拍誤報。下一步請在目標環境確認能否聽見，並用同步實拍核對中斷後重新提示是否合適。

### 2026-12-10｜正面哈欠候選事件計次｜feature/distraction｜整合提案

- `python -m src.warning.yawns --help` 查看參數。與閉眼、分心預警共用雙路時間和偵測框檢查。從 `monitor.jsonl` 讀取正面樣本，輸出獨立檔案。保留 `f84f46c` 的預警、跳轉和提示音格式。
- Windows CPU 免訓練測試 121 項通過。用 `python -S -m unittest discover -s tests -p "test_yawns*.py"` 可重跑新增 9 項。另以 36 筆合成觀測測得第 500、2100 毫秒各一次，第 3000 毫秒第一筆移出視窗。閉眼與分心計時仍獨立運作。
- 疲勞分支 `ddbda15` 只有兩種眼睛類別及 `yawning`。遮嘴可能使哈欠框消失，眼睛可見也無法證明哈欠已結束。待同步實拍對照說話、遮擋與連續哈欠後再議分隔及頻率門檻。未測 Jetson 或接上即時提示。

### 2026-12-10｜側面動作與雙路預警回放｜feature/distraction｜整合提案

- 執行 `python -S -m src.ui.warnings --output results/warning-actions.html` 可看合成展示。已有雙路錄影觀測時，依 [README](README.md#從雙路錄影試算預警提案) 使用 `--monitor` 和四個門檻。沿用 `e212f84` 的計時及預警檔格式，未更動疲勞分支 `ddbda15`。僅有預警檔時隱藏動作與門檻。
- Windows、Python 3.11，127 項免訓練測試通過。執行 `python -S -m unittest discover -s tests -p "test_monitor_ui.py"` 可重跑新增 6 項。以合成資料在離線靜音 Chrome 驗證桌機與手機尺寸、低信心、缺樣本、無效分類、舊檔回放及提示音觸發。
- 尚未用實拍驗證分數、校準門檻或測試 Jetson。下一步用同步錄影比對動作切換與預警時機，尤其注意不同分心動作會連續計時。

### 2026-12-10｜雙鏡頭試跑另存觀測｜feature/distraction｜整合提案

- 依 [README](README.md#雙鏡頭推論試跑提案) 加上 `--monitor-output results/live-monitor.jsonl`，可沿用 `3b9216d` 的動作回放與哈欠計次。標準輸出及原預警檔格式不變。觀測檔含眼嘴框及行為分數，只留本機。疲勞分支 `ddbda15` 仍自行開啟鏡頭，請勿同時執行。
- Windows、Python 3.11，132 項免訓練測試通過。執行 `python -m unittest discover -s tests -p "test_live_cli.py"` 可重跑 15 項試跑測試，含缺幀拆列、提早關窗、既有檔案保護及中斷清理。
- 另以兩路合成影格、模擬眼嘴偵測和隨機權重的 MobileNetV3 測試 8 次取樣，含 1 次超差和 1 次側面讀取失敗。用相同門檻重算的 9 行預警與試跑檔逐位元組一致，回放保留 7 筆側面分類，正面第 500 毫秒計入一次哈欠候選。未測實體鏡頭、實拍準確度或 Jetson。下一步用相同取樣設定比較另存觀測前後的 `p95_interval_ms` 和 `valid_pairs_per_second`。

### 2026-12-10｜雙路回放對照哈欠候選｜feature/distraction｜整合提案

- 執行 `python -S -m src.ui.warnings --output results/warning-yawns.html` 看合成展示。錄影觀測檔或 `a934592` 的試跑觀測檔可依 [README](README.md#從正面觀測試算哈欠次數提案) 選用哈欠計次。只看預警檔時隱藏計次。未更動疲勞分支 `ddbda15`、試跑程式或獨立計次檔格式。
- Windows、Python 3.11，137 項免訓練測試通過。可用 `python -S -m unittest discover -s tests -p "test_monitor_ui.py"` 重跑 11 項。另以 18 筆合成觀測核對，17 筆正面結果與獨立計次逐筆相同，1 筆只有側面。離線靜音 Chrome 在桌機及手機尺寸驗證計次、缺幀、舊檔及提示音觸發。
- 合成案例在第 1、3 秒計入候選，預警起點仍為第 2.5、3 秒。未判定整體疲勞，未測實體鏡頭或 Jetson。下一步以同步實拍核對連續哈欠、說話及遮嘴，確認分隔規則與計次門檻。

### 2026-12-10｜側面 ONNX 接入錄影與雙鏡頭｜feature/distraction｜整合提案

- [換機操作](docs/distraction.md#用錄影測試分心分類)使用同名 `.onnx` 和 `.onnx.json`。沿用 `e59c566` 的分心輸出和預警格式，雙路命令可改用 `--distraction weights/best.onnx`。模型與清單驗證失敗會在開鏡前停止。疲勞分支 `ddbda15` 的正面範例未更動。
- Windows、Python 3.11、PyTorch 2.12.0 CPU、ONNX Runtime 1.28.0，144 項免訓練測試通過。以 `python -m unittest discover -s tests -p "test_onnx_runtime.py"` 和 `python -m unittest discover -s tests -p "test_replay.py"` 重測。含兩種類別表、模型介面不符、非有限輸出、缺幀與同段合成影片逐幀比對。既有 TorchScript 匯出器在此環境提示未來將停用，本次匯出成功。
- 另用隨機初始化並調整分類偏置的 MobileNetV3、模擬正面偵測與雙路合成影格驗證。8 次取樣共用一次 ONNX 載入，7 筆有效側面分類，9 行預警離線重算一致。未測正式準確率、實體鏡頭、專案指定套件版本或 Jetson。下一步以相同實拍錄影與配對權重比對分類、分數及預警時間，再做板端驗證。

### 2026-12-11｜雙鏡頭取像至預警狀態的延遲｜feature/distraction｜整合提案

- 沿用 `b5d82f2` 的[試跑命令](README.md#雙鏡頭推論試跑提案)，在摘要的 `front`、`side` 查看 `grab_to_decision_ms`。預警與觀測 JSONL 不變，未改動疲勞分支 `ddbda15`。計時起點是各路主機完成抓取的時間，終點是對應列的狀態算出時。
- Windows、Python 3.11，149 項免訓練測試通過。執行 `python -m unittest discover -s tests -p "test_live_cli.py"` 可重跑 20 項。另以模擬時鐘、合成影格、模擬眼嘴偵測和隨機權重的 ONNX 分類驗證，8 次取樣含 1 次拆列、1 次側面讀取失敗，正面計 8 筆、側面計 7 筆，9 行預警離線重算一致。
- 合成時鐘僅驗證統計。尚未量測實體攝影機、螢幕、喇叭或 Jetson。下一步在目標板固定鏡頭與模型，分別切換 `--display` 和 `--monitor-output`，對照各路第 95 百分位延遲、取樣間隔與每秒有效配對數。

### 2026-12-11｜即時面板顯示側面動作與分數｜feature/distraction｜整合提案

- 執行 `python -m src.ui.display` 看合成示範，或在[雙鏡頭試跑](README.md#雙鏡頭推論試跑提案)加上 `--display`。面板與網頁回放共用當列分類，低信心標為未知，側面缺幀或只有正面時清空動作。沿用 `d4d6854` 的預警與觀測格式，不另取像或推論，未更動疲勞分支 `ddbda15`。
- Windows、Python 3.11，152 項免訓練測試通過。執行 `python -m unittest discover -s tests -p "test_live*.py"` 可重跑 35 項。以模擬視窗、合成影格、模擬眼嘴偵測及隨機權重的 ONNX 分類試跑 8 次，含 1 次拆列與 1 次側面讀取失敗。9 列面板資料與網頁回放一致，其中 7 列有分類。另檢視雙路警示、低信心與缺樣本的合成畫面。
- 未測實體鏡頭、桌面視窗操作或 Jetson。下一步在靜止環境以兩路實拍比對即時面板與回放，確認低信心、斷線恢復和顯示對取樣間隔的影響。

### 2026-12-11｜SAM-DD 側拍全量訓練啟動｜feature/distraction

- [全量轉換、分割雜湊與訓練命令](docs/distraction.md#sam-dd-側拍全量訓練)沿用十類定義與種子 58。22 位訓練、6 位驗證，合計 36,839 張側拍影格。Val 另留，正面未混入。分類層 5 輪，微調上限 30 輪，依驗證 macro F1 選模，微調連續 6 輪未提升即早停。既有小樣本模式及推論介面保留。
- Windows、Python 3.10.19、PyTorch 2.5.1、torchvision 0.20.1、CUDA 12.1、RTX 4060 8 GB。正式開始前已通過分割核對、8 項轉換與訓練策略測試和一批 64 張合成影像的 GPU 微調測試。另在 Python 3.11 CPU 環境跑完 157 項專案測試。
- 分類層 5 輪已完成，依驗證 macro F1 選中第 3 輪。該輪準確率 85.81%、macro F1 0.7456、正常單幀誤報 7.34%，其中調整眼鏡召回僅 23.20%。已在 CPU 重載這份權重並用一張驗證影像確認十類輸出。這是微調前的基準。
- 模型和紀錄留在本機。接手前先查目前程序、逐輪紀錄及 `summary.json`，避免重複開訓。訓練完成後再記錄最佳輪次、逐類召回和正常誤報，重測 `best.pt`、比對 ONNX。尚無獨立測試或 Jetson 實測結果。

### 2026-12-11｜側拍分心推論權重｜feature/distraction

- `d4e2801` 的全量訓練在微調第 18 輪早停，第 12 輪的驗證 macro F1 最高。換機先在本分支執行 `git pull --ff-only`，再依[權重說明](docs/distraction.md#已訓練的側拍權重)核對 SHA-256 和單張推論。已確認推論檔與本機最佳模型的 244 個張量及十張抽測影像的輸出完全相同。每類各抽一張比對 ONNX Runtime CPU，十張預測皆與 PyTorch 一致。
- 8,279 張驗證影像在原 RTX 4060 環境重測，混淆矩陣與訓練紀錄一致。PyTorch 2.5.1 和 2.12.0 的 CPU 重測彼此一致，與 GPU 的正確總數相差一張。調整眼鏡、右手傳訊息的召回偏低，後續先用獨立資料與實拍檢查。未測 Jetson。

### 2026-12-11｜已發布側拍模型的 Val 獨立評估｜feature/distraction

- 依[重現命令](docs/distraction.md#val-獨立評估)使用 `7a213d8` 的推論權重、原始 RGB ZIP 和全量 Tester 轉換檔。以 14 組 Val 側拍檢查全部 14,336 張，與訓練和選模兩組核對代碼及轉換後檔案內容，未見跨組重複。訓練、推論介面、預警規則及疲勞分支 `ddbda15` 均未改動。
- Windows、Python 3.10.19、PyTorch 2.5.1、RTX 4060，準確率 80.33%、macro F1 0.7479。正常單幀誤報 669 / 6,371 張，其中 501 張被判成低頭。另從混淆矩陣重算核對指標。用 `python -m unittest discover -s tests -p "test_sam_holdout.py"` 重跑 5 項，Python 3.11 CPU 環境共 161 項免訓練測試通過。
- 這批 Val 已用於評估，避免拿來選門檻。下一步以 Tester 驗證組檢查低頭、右手傳訊息與調整眼鏡的混淆，再用同步實拍確認誤報是否持續到觸發預警。未測實車或 Jetson。

### 2026-12-11｜Tester 側拍分類與分心計時｜feature/distraction

- 依[單幀分析命令](docs/distraction.md#tester-分心計時前的單幀分析)使用 `7a213d8` 的權重與 `9ae35de` 的分割檢查。沿用預警模組的信心判斷，保留既有輸出、時間單位及低信心處理。未重跑 Val、變更門檻、重訓或修改疲勞分支 `ddbda15`。
- Windows、Python 3.10.19、PyTorch 2.5.1、RTX 4060。8,279 張選模影像的原始混淆矩陣與最佳輪次相同。試跑門檻 0.7 下，正常判成低頭有 28 張，右手傳訊息判成正常有 250 張，調整眼鏡判成喝水有 53 張。這些都是影格數。以 `python -m unittest discover -s tests -p "test_tester_signals.py"` 重跑 5 項，Python 3.11 CPU 環境共 166 項免訓練測試通過。
- 下一步用同步實拍錄影和觀測檔，核對畫面中的手部覆蓋、誤判持續時間以及實際警示起點。尚未測實車與 Jetson。

### 2026-12-11｜側面分心區段與警示起點｜feature/distraction｜整合提案

- 接續 `051f4af`，以[區段報告](README.md#回查分心持續時間與警示起點)回查雙路觀測。沿用既有預警計時與側面時間戳，保留未觸發的短段。未改動模型、門檻、雙路格式或疲勞分支 `ddbda15`。
- Windows、Python 3.11。以 `python -S -m unittest discover -s tests -p "test_episodes*.py"` 通過 6 項合成測試，全專案 172 項免訓練測試通過。內建雙路示例的 17 筆觀測中，側面從 1,000 到 4,000 毫秒持續分心，首次警示在 3,000 毫秒，與回放介面一致。合成 SAM-DD 低頭案例在 400 毫秒因低信心中斷，500 毫秒重新起算。
- 下一步用已校時的正面與側面實拍對照候選段，標記正常駕駛與實際動作後再統計誤報。尚無同步實拍或 Jetson 實測。

### 2026-12-11｜分心警示與人工時間標註｜feature/distraction｜整合提案

- 接續 `0d24d61`，區段報告可加 [`--annotations`](README.md#用人工標註核對分心警示) 核對從分心候選段起點到首次警示的標註。讀取時同步計算觀測檔 SHA-256，避免跨錄影套用標註。未提供標註時沿用原輸出。未變更雙路格式、門檻、模型或疲勞分支 `ddbda15`。
- Windows、Python 3.11。執行 `python -S -m unittest discover -s tests -p "test_episode*.py"` 通過 11 項，專案共 177 項免訓練測試通過。另以 51 筆合成雙路觀測跑完整命令，3,000、12,000、21,000 毫秒的警示依序判為誤報、有標註支持、待確認。第三段的標註剛好不含警示當下。
- 以上只驗證判讀規則。下一步取得同時段正面及側面錄影、校時偏移和獨立標註，再回看片段。未測實車或 Jetson，也未計算實際誤報率及漏報率。

### 2026-12-11｜回放篩選與定位分心警示｜feature/distraction｜整合提案

- [回放頁](README.md#用人工標註核對分心警示)沿用 `948ed66` 的雜湊及標註核對規則，可在 `--monitor` 搭配 `--annotations`，按側面時間跳到候選段起點或首次警示。保留原本雙路警示跳轉、提示音及哈欠計次，未變更模型、預警門檻或疲勞分支 `ddbda15`。
- Windows、Python 3.11。以 `python -S -m unittest discover -s tests -p "test_monitor_ui.py"` 通過 15 項，專案共 181 項免訓練測試通過。用 51 筆合成雙路觀測，側面晚 7 毫秒，回放的三次判讀與區段報告一致。無頭 Chrome 在 390 和 1,120 像素寬驗證篩選、暫停、定位及換幀後清除判讀。
- 尚缺同步實拍與獨立標註，未測實車或 Jetson。接手時先核對雙路校時及原片時間，再檢查誤報和待確認片段。

### 2026-12-11｜側面 TensorRT 引擎推論｜feature/distraction｜整合提案

- 接續 `8279f9e`，單張、側面錄影、雙路回放與雙鏡頭試跑共用[引擎載入與推論](src/distraction/trt_runtime.py)。沿用建置清單與既有分心輸出，保留正面獨立取像及疲勞分支 `ddbda15` 的介面。引擎比對、效能量測與推論共用雜湊及類別檢查。
- Windows、Python 3.11。以 `python -m unittest discover -s tests -p "test_trt_runtime.py"` 通過 7 項模擬測試。另以 `python -S -m unittest discover -s tests -p "test_*engine.py"` 通過 13 項。全專案共 188 項免訓練測試通過。另在 RTX 4060、PyTorch 2.5.1 上，以四張合成影像及一次缺幀確認實際 CUDA 串流、緩衝區重用與資料傳回。TensorRT 執行仍為模擬。
- 下一步在 Jetson 依[部署步驟](docs/distraction.md#6-在-jetson-orin-nano-檢查環境)檢查環境、建置引擎，再用同一組輸入核對 ONNX、`trtexec` 及 Python 端。未測實際引擎、板端效能或同步實拍。

### 2026-12-11｜同一批張量比對三條推論路徑｜feature/distraction

- [引擎比對](docs/distraction.md#8-用相同輸入比對-onnx-和-tensorrt)加上 `--with-python` 可重用 `ca03471` 的側面推論程式。預設保留標準函式庫與 `trtexec` 路徑，未變更影像輸出、時間規格或疲勞分支 `ddbda15`。
- Windows、Python 3.11。以 `python -m unittest discover -s tests -p "test_compare_python.py"` 通過 6 項，`python -S -m unittest discover -s tests -p "test_*engine.py"` 通過 14 項，專案共 195 項免訓練測試通過。另用兩張合成 RGB 圖和已發布權重，在 RTX 4060 上以 PyTorch CUDA 和 ONNX Runtime CPU 模擬兩個 TensorRT 執行端，最高分類一致。尚未驗證實際 TensorRT 或板端效能。
- 另測純色 RGB（124、116、104）及全零張量，兩套 CPU 環境均出現最高分類一致但部分 logits 超出匯出容許值。全零張量最大絕對差約 0.0062。保留原門檻，下一步核對低對比輸入及實際板端結果。未使用 Val 調參或重訓。

### 2026-12-11｜ONNX 匯出失敗時保留原模型與清單｜feature/distraction

- 單張匯出沿用多張比對的最高分類與 logits 門檻。Windows、Python 3.11 執行 `python -m unittest discover -s tests -p "test_export_publish.py"` 通過 6 項，涵蓋數值偏差、近同分換類及檔案替換失敗。專案共 201 項免訓練測試通過。模型格式、雙路輸出及疲勞分支 `ddbda15` 未變。
- 使用已發布的權重副本，在 CPU 上以 PyTorch 2.12.0／ONNX Runtime 1.28.0 和 2.5.1／1.23.2 匯出合成雜訊圖，再做[純色與全零壓力測試](docs/distraction.md#4-在電腦上用同一批影像比對-pytorch-和-onnx)。兩套環境均拒絕兩種超差輸入，原 ONNX 與清單的 SHA-256 保持相同。數值差異仍存在，下一步用真實低對比畫面與板端引擎核對。未重訓，未測 Jetson。

### 2026-12-11｜正面與側面錄影兩點校時｜feature/distraction

- [雙視角回放](README.md#雙視角錄影回放整合提案)新增 `--sync-points-ms F1 S1 F2 S2`。預檢與推論使用相同的校正時間，人工標註可用 `RecordingClock.side_ms` 換算。保留原本的固定偏移、毫秒觀測格式及缺幀處理。核對 `main e8b6a05` 和疲勞分支 `ddbda15`，未改即時取像或眼嘴模型。
- Windows、Python 3.11、OpenCV 4.13.0。執行 `python -m unittest discover -s tests -p "test_monitor_sync.py"` 通過 7 項，專案共 208 項免訓練測試通過。兩段不同的 MJPG 合成錄影各 101 幀，設定時間跨度 4,000 與 4,020 毫秒，容許差 1 毫秒。有效配對從 8 組增至 101 組，模擬閉眼和分心訊號均在第 2,000 毫秒觸發。
- 只驗證線性漂移。尚缺同時段雙路實拍、獨立標註和 Jetson 實測。下一步以未參與校時的中間事件檢查誤差。

### 2026-12-11｜換機時辨認正面與側面的權重｜feature/distraction

- [權重檢查](README.md#換機後核對雙路權重)可在安裝模型套件前核對兩份參考檔。雙路推論會先檢查重複與誤用，保留自訓模型、側面 ONNX 及引擎的原有載入方式。未變更任何權重、觀測欄位或組員分支。
- Windows、Python 3.11 執行 `python -m unittest discover -s tests -p "test_weight_roles.py"` 通過 6 項，專案共 214 項免訓練測試通過。另以 `ddbda15` 的 YOLOv8n 和 `7a213d8` 的 MobileNetV3-Small 實測，互換時在載入前拒絕。正確配對後以 PyTorch 2.12.0 CPU、Ultralytics 8.4.56 跑兩路不同合成畫面，確認各路缺幀、恢復與預警串接。正面未檢出眼嘴，未驗證真人辨識效果或 Jetson 效能。
- 待同步實拍驗證。疲勞分支原有本機設定、權重與驗證影像的整合方式仍待確認，未合併。

### 2026-12-11｜雙路功能整合送審｜integration/dual-camera

- 基於 `main e8b6a05`，沿用分心分支 `10ca711`，將疲勞分支 `ddbda15` 的兩個程式整理為本機資料訓練與獨立正面攝影機入口。未引入疲勞分支的歷史、本機 YAML、驗證圖或權重。分心推論檔沿用原本的 Git 物件。
- 在專案根目錄執行 `python -m unittest discover -s tests -p "test_*fatigue*.py"` 可重跑正面相關測試。另以兩份正式權重在 Windows CPU 跑兩路不同合成畫面，分別測試正面缺幀、側面缺幀及恢復；正面沒有偵測框。未開鏡頭、未重訓，待同步實拍、Jetson 和 PR 審查。

### 2026-12-19｜即時面板與回放｜PR #1

即時面板可選擇顯示哈欠候選，回放可查看兩路警示次數並跳到觸發時刻。Windows 執行 `python -m unittest discover -s tests` 通過 225 項，Chrome 以合成資料測過桌機和手機版面。待雙鏡頭實拍與 Jetson 實測。

### 2026-12-21｜行車守護｜PR #1

新增行車圓盤、警示示範與本機鏡頭預覽。Chrome 測過 11 種畫面尺寸、警示計次、暫停、鏡頭授權失敗與關閉。影像使用測試來源，待實體鏡頭測試及串接雙路預警。

### 2026-12-21｜行車守護與部署｜feature/live-dashboard｜待實拍

- 從 main 0c889aa 開分支，保留三個原分支。用 [src.dashboard](src/dashboard.py) 啟動本機服務。網頁送正面、側面或兩路 JPEG 給 src.live，沿用原有判斷，未改 CLI 或觀測檔格式。示範、預覽、即時辨識與回放分開標示。沒有重訓。
- Python 3.11、torch 2.7.1+cu118、Ultralytics 8.4.56，兩份參考雜湊符合。執行 `python -m unittest discover -s tests` 通過 234 項。Chrome 模擬單鏡頭與雙路測試影片，驗證切換、暫停恢復、片尾與歷史。模擬同時觸發三項時各記一次，音訊環境已啟動，實際喇叭未測。
- T400 4GB 暖機 16 組後，循環使用疲勞分支已畫框驗證拼圖的 16 個裁切區塊及正面示意圖（介面 driver.png，非側拍實車），依序送 100 組本機 HTTP 請求。含 JPEG 編碼及往返平均每秒 15.8 組，後端延遲 P50 54.8、P95 65.3 毫秒，不含攝影機與螢幕。全黑側面曾判為正常，已在網頁入口將純色影像視為缺幀，複測兩路均無法判讀。尚無獨立標註，不能估計實車誤報率。
- 正面 ONNX 在既有驗證拼圖和 PyTorch 各檢出兩框，類別一致，分數最大差約 1.07e-6。側面 ONNX 以示意圖檢查，最大輸出差約 3.43e-5。板端建置僅模擬。下一步用同步實拍檢查遮擋、手機與低頭誤判、門檻與聲音，再依[板端步驟](docs/jetson.md)建置兩路引擎，實測精度及端到端延遲。

### 2026-12-21｜行車首頁｜feature/live-dashboard

- 側面辨識出分心動作時，首頁立即顯示「偵測到分心行為」和具體動作。若同時有閉眼或哈欠警示，主標保留疲勞警示，副標提示分心。響鈴和紀錄仍沿用原計時。
- Chrome 以模擬資料驗證 390、1280 像素寬度、手機與其他分心動作、同時警示、恢復正常及無法判讀。待實拍確認提示切換頻率。

### 2026-12-21｜YOLO11＋骨架分心提案、哈欠門檻微調與 Jetson 實機驗證｜feature/distraction-yolo-pose｜待整合

- 變更：基於 `feature/live-dashboard`（`c2fec7c`）開分支。新增 [src/distraction/yolo_pose.py](src/distraction/yolo_pose.py) 作為選用的側面分心後端（結合預訓練 `yolo11n.pt` 手機／水瓶／杯子偵測與 `yolo11n-pose.pt` 17 點骨架判斷講電話、傳訊息、喝水、低頭與正常駕駛），並新增單元測試 [tests/test_yolo_pose.py](tests/test_yolo_pose.py)。[src/monitor.py](src/monitor.py) 抽出 `load_front_predictor`；[src/dashboard.py](src/dashboard.py) 新增 `--distraction-backend {classifier,yolo-pose}`、`--pose-det`、`--pose-model` 與 `--min-score`、`--eye-ms`、`--distraction-ms`、`--max-gap-ms`、`--min-yawn-ms`、`--separation-ms`、`--yawn-count` 等可調門檻參數；[src/ui/drive/app.js](src/ui/drive/app.js) 於首頁補上單次「打哈欠／疑似打哈欠」即時提示。
- 介面：預設參數維持原有 `classifier` 與 `DriveSession` 門檻，既有 CLI 與單元測試完全相容。`yolo-pose` 後端沿用 `sam_dd` 單幀格式（`sam0`–`sam9`）與低信心缺人回傳，不需改動預警或網頁結構。
- 驗證：Windows、Python 3.12、PyTorch 2.7.1+cu128、Ultralytics 8.4.250 執行 `python -m unittest discover -s tests`，238 項通過（含新增 8 項 `test_yolo_pose.py`）；`test_train_fatigue.py` 未測，因本機環境未安裝 `PyYAML`。以雙 Logitech C270 實測 `src.dashboard --distraction-backend yolo-pose --min-score 0.38 --min-yawn-ms 350 --separation-ms 300 --yawn-count 1 --max-gap-ms 600` 驗證閉眼、哈欠與側面分心。
- Jetson 實機紀錄：於 Jetson Orin Nano Super 4GB（`p3767-0005`、L4T R36.4.3、CUDA 12.6、TensorRT 10.7.0、`MAXN_SUPER`）完成側面 TensorRT FP16 引擎建置與驗收——三方比對 4/4 最高分類一致（Python TRT vs `trtexec` 機率最大差 `8.83e-7`），單引擎測速 `892.55 FPS`（`latencyMs` P50 `1.18 ms`）；雙 C270 實跑 `src.live`（`best.pt`＋側面 TRT 引擎）40/40 有效配對、`grab_to_decision_ms` P50 `98.5 ms`；另實測同時載入 `best.pt`＋`yolo11n.pt`＋`yolo11n-pose.pt`（PyTorch FP16）共佔用系統 RAM 約 1,385 MiB（剩餘 ~879 MiB）、30 輪平均 `83.0 ms`（`12.0 FPS`）。
- 下一步：請組員審查 `yolo-pose` 提案是否併入主線並確認實車門檻；板端尚未將 `yolo11n` 與 `yolo11n-pose` 轉成 TensorRT 引擎，也待更新板端分支並錄製雙鏡頭實車 Demo。

### 2026-12-21｜行車守護雙路推論加速與短時間預警設定｜feature/distraction-yolo-pose｜待整合

- 變更：[src/dashboard.py](src/dashboard.py) 改以單一常駐工作執行緒（`ThreadPoolExecutor(max_workers=1)`）執行推論並於啟動時預熱 CUDA，避免每次 `/frame` 請求重新綁定執行緒造成額外延遲；[src/distraction/yolo_pose.py](src/distraction/yolo_pose.py) 預設採用 `imgsz=416`、`pose_imgsz=320` 與 `half=False`；[src/ui/drive/sources.js](src/ui/drive/sources.js) 將瀏覽器即時送圖上限由 960px／JPEG 0.85 調整為 640px／0.72，輪詢等待由 45 ms 縮短為 15 ms。
- 介面：API 與預設門檻維持相容；實測建議搭配 `--eye-ms 800 --distraction-ms 800 --min-score 0.38 --min-yawn-ms 350 --separation-ms 300 --yawn-count 1 --max-gap-ms 600` 縮短分心與疲勞觸發時間。
- 驗證：`test_dashboard.py`（6 項）、`test_yolo_pose.py`（8 項）、`test_fatigue_adapter.py`（4 項）全數通過。RTX 5060 本機連續 10 筆雙路 `/frame` 實測延遲由 `224 ms` 降至穩態 `58.7～72.5 ms`（10 筆平均 `81.2 ms`）。Jetson 端待同步本分支實測。
- 下一步：同步本分支至 Jetson Orin Nano 驗證板端網頁延遲與雙鏡頭 Demo 錄製，待組員審查合併。

### 2026-12-21｜行車辨識｜feature/pose-dashboard

- 後續網頁修正以 hanhan0402 的 d1d5dd0 為基準，固定採用 best.pt、yolo11n.pt 與 yolo11n-pose.pt 和該次實測設定。兩份 YOLO11 為官方預訓練檔，未另行訓練。保留原分支與 test/drive-ui，該分支專屬的雙路檢查頁未合入。
- 套用組員設定後用兩支 C270 取像 5 秒，640×480 共 39 組，約 7.6 組／秒，後端耗時中位數 116.8 毫秒，無警示。只記錄統計，無人工標註。
- 後續修正低分手機框造成的傳訊息誤報、單次哈欠提示與解除。原誤報截圖和內建圖片複測均未報手機，遮眼截圖正面仍無法判讀。245 項測試通過。實體鏡頭尚未複測修正後的手機與哈欠召回率，下一步檢查遠距離手機、遮擋和摸耳誤報。

### 2026-12-21｜雙路檢查與哈欠｜feature/pose-dashboard

- 將 test/drive-ui 的雙路頁與手動選框接回骨架版，繼續使用 best.pt、yolo11n.pt、yolo11n-pose.pt。通話顯示合併為「講電話」，原始代碼與傳訊息分類保留。未載入舊分類器或額外手機權重。
- 正面眼睛位置合適時放大複檢，網頁哈欠分數預設 0.23，保留 350 毫秒計時，允許眼睛清楚時單次短暫漏檢。其餘門檻不變。
- 249 項測試通過，Chrome 測過雙路回放、選框、還原、暫停、單鏡頭及雙 C270。實機畫面讀到「疑似」和「打哈欠」，未留影像。下一步用有標註的輕微張嘴、說話和哈欠片段比較召回率與誤報，量測放大複檢在板端的成本。

### 2026-12-21｜雙路推論整合｜feature/pose-dashboard

- 合併組員 07c7390。保留雙路檢查、手動選框、哈欠複檢及通話顯示。啟動預熱與推論共用常駐執行緒，耗時包含排隊。鏡頭與影片先裁切，再縮到長邊 640、JPEG 品質 0.72。沿用三份原權重，閉眼 1 秒、分心 2 秒。
- 側面物件 416、骨架 320。縮圖後方向盤曾被當成手機，手機候選達門檻時另用 640 複檢。內建測試圖沿用 960、品質 0.85，複測恢復正常駕駛。同一張圖用 Chrome 縮至 640、品質 0.72 仍曾誤判，需實拍確認誤報、漏報及複檢成本。
- 本機 251 項測試通過，Chrome 獨立服務驗證正式權重、雙路影片、選框還原、暫停恢復、模擬單鏡頭。這次未重測實體鏡頭和 Jetson。

### 2026-12-22｜雙 YOLO 即時面板與行車報告｜codex/drive-events（基於 3cd78ae）｜待整合

- 行車守護加入正側面偵測框、推論回應 FPS、三級警示、事件照片、時間軸、各級統計、CSV 與列印。分級門檻為展示提案。新增 src/journal.py 在本機保存 SQLite 資料與照片，不提交紀錄。
- src/dashboard.py 保留原 /frame 並附加 boxes，新增 /camera 與 /video 供面板持久化，獨立分段。側面 yolo_pose 僅新增 detections，不改動分類結果。閉眼、哈欠、分心原計時條件不變。
- Windows 完整測試 255 項通過，Orin 的 dashboard、journal、yolo_pose、fatigue_adapter、live、warning、yawns 等 88 項通過。板上獨立 Chromium 用模擬閉眼約 8 秒確認三級、三次響鈴呼叫、一筆事件和 JPEG 回讀。未實測喇叭。
- 板端 CUDA 雙 C270 取像加 /frame 實測 30 組約 6.68 組／秒，服務端 P95 約 156 ms。含顯示與儲存的 Chromium 實測讀到 3.9 FPS，單段 32 組影像有效。此為短測，未驗證辨識準確度。Orin 未校時，日期由主機提供，事件長度依取樣時間計算。
- 下一步請預警及介面組員核對誤報、分級門檻、事件保存期限與實際喇叭。部署組員需核對系統時鐘、長跑磁碟用量與效能。

### 2026-12-22｜雙 YOLO TensorRT 與聲音提示｜codex/drive-events｜已實測

- Orin Nano Super 的眼嘴、物件和姿勢三份權重已分開建置 TensorRT FP16 引擎。新增 src/drive_trt.py、src/drive_compare.py、src/alert_audio.py 和桌面啟動腳本。面板透過 --trt-dir 選擇，未指定時保留 PyTorch。語意與門檻不變，網頁在 FPS 旁顯示 PT 或 TRT。
- Windows 259 項、Orin 92 項測試通過。固定回應由 7.27 增至 9.63 組／秒，30 組重播三輪的四個狀態欄位一致。兩支實體 C270 搭配無頭 Chromium 短測由 3.59 增至 4.89 組／秒。詳見[實測限制](docs/jetson.md#orin-nano-super-雙鏡頭實測)。
- 驗證桌面啟動、瀏覽器 L2 與 L3 音訊請求、PulseAudio 串流與靜音。外接音箱未接，未測實際可聽程度。引擎只留在原板。下次請接音箱後在「設定」重新偵測及試聽，並用長片核對溫度、穩定性和警示時間。

### 2026-12-22｜雙路並行推論與長音｜codex/drive-events｜已實測

- 變更：`src/fast_yolo.py` 重用三個 TensorRT 引擎的緩衝區，`src/dashboard.py` 在同一組內並行正側推論，`src/journal.py` 重用 WAL 連線，網頁預先編碼至多一組畫面並排除重複幀。設定頁可分別試聽橙色短音和紅色 1.2 秒長音。
- 介面：桌面沿用 `--trt-dir`。另加 `--standard-trt` 可用舊推論路徑。雙鏡頭要求各 640 × 480、最高 20 FPS，面板只計所選鏡頭皆有效的完成組數。L3 持續時每隔至少 1.8 秒重響。保留兩次複查、原輸入尺寸、分級門檻和既有資料。
- 驗證：Windows 全套 264 項、Orin 相關 97 項通過。同設定雙路檢查從 4.91 到 14.96 FPS，重測 15.44 FPS。固定 30 組重播三輪的四個狀態和框類別順序皆一致。Jabra 音訊路由與靜音測試通過，詳見[量測條件](docs/jetson.md#雙路並行與紅色長音實測)。
- 下一步：請介面組員在實體喇叭確認紅色長音，辨識組員用標註資料核對遮擋、低光與手機誤報，部署組員長時間觀察熱穩定度、資料庫空間與板端時鐘。本次未測長時間運作、實體螢幕刷新及現場音量。

### 2026-12-22｜比例警示、遺失與解除緩衝｜codex/orin-warning-windows（基於 main 2feae83）｜待整合

- 變更：新增 `src/warning/drive.py`，網頁即時辨識和影片回放共用兩路時間窗、遺失計數與恢復狀態。駕駛狀態和雙路檢查顯示比例與恢復進度，行車紀錄與 CSV 保留警示原因。
- 介面提案：`/camera`、`/video` 增加 metrics、active_warnings 和四個提醒代碼。原單幀與離線 JSONL 維持相容。詳見[設定](README.md#閉眼率分心占比與恢復確認)。比例由有效時長計算，未啟用的鏡頭不計遺失，無有效影像時不存假照片。
- 驗證：Windows 全套 272 項、Orin 105 項相關測試通過。無頭 Chromium 合成資料驗證雙路比例警示、升級、恢復及缺幀。雙 C270 實測 15.37、13.76、15.35 FPS，包含儲存與畫面更新，詳見[量測條件與限制](docs/jetson.md#四項預警整合後的雙鏡頭實測)。
- 下一步：辨識與預警組員請用有標註的遮擋、眨眼和短暫分心片段核對比例門檻及解除時機。介面與部署組員請確認同名攝影機順序、板端時鐘和長時間運作。未測實車準確度、長時間穩定性或本輪喇叭實聽。

### 2026-12-22｜四項預警合併主線｜main（88bbe24）｜已整合

- 變更：從 `2feae83` 快轉合併 `codex/orin-warning-windows` 的 `88bbe24`。主線與 Orin 已測版本的程式一致，保留原功能分支。
- 介面：即時辨識及影片回放加入閉眼率、分心占比、雙路遺失計數及警示解除緩衝。沿用既有權重與引擎。[操作及展示門檻](README.md#閉眼率分心占比與恢復確認)可供組員重測。
- 驗證：合併後在 Windows 重跑 105 項相關測試，全部通過。合併前同版通過 Windows 全套 272 項與 Orin 105 項測試。雙鏡頭三輪平均為 15.37、13.76、15.35 FPS，詳見[板端量測與限制](docs/jetson.md#四項預警整合後的雙鏡頭實測)。本次合併未重跑板端測速。
- 下一步：請預警組員以標註片段核對誤報與漏報，部署組員確認鏡頭順序、系統時間及長時間運作的穩定性。
