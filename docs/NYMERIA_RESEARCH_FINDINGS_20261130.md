# NymeriaPlus 身體訊號與未來 ROI 預測的研究依據

目前最能支持的主張是：**在相同頭部觀測歷史與校正方法下，身體量測能補充未來頭部姿態的預測資訊，其中上半身貢獻較明顯。現有結果尚未建立特定日常動作中的身體提前時間，也尚未證明 CSI 能及時取得這些資訊並改善 ROI。** 研究動機可以由這個缺口出發，逐段驗證。

檢查日期為 2026 年 11 月 30 日。遠端來源為 `tonic_lab:/home/tonic/Projects/NSTC/Jupyter/Adin/NYMERIA/`，其實際資料位於 `EXTRA-DISC/Jupyter/Adin/NYMERIA/`。本次查閱既有程式、notebook 保存的文字輸出與結果表，沒有重訓、重新執行整套資料分析或操作串流引擎。下列數字均來自既有實驗；圖表及百分比由保存的表格重算。

**與本地研究的關係**

本地目前的主方法是 `baf_roi_heatmap_residual`：CSI encoder 提供 Focused／Explorer expert 的內部 latent residual，再經原 BAF pose heads、融合與自回歸 rollout 產生未來姿態，最後映射為 ROI。BAF 的行為訊號會影響 expert 融合，不能把兩個分支直接當成具體活動語意，例如「伸手」或「準備轉身」。本地 ROI 是由頭部姿態與 FoV 決定的 partition mask，並非眼球注視點。

因此要接起四段證據：頭部歷史仍有不確定性；身體線索能補足它；CSI 在決策時能觀察到相關線索；改善足以改變未來 ROI 選取。Nymeria 的量測能先研究前兩段，本地同步 CSI 錄製與共同 ROI evaluator 承接後兩段。[本地主方法說明](README_INTERNAL_RESIDUAL.md)、[本地資料與既有 CSI 結果](TRAIN_CSI_20261031.md)。

**遠端最值得重用的工作**

| 位置 | 已有內容 | 對本研究的用途 |
|---|---|---|
| `DataPreparation/Nymeria_Streaming_Synthetic` | 原始頭部與 XSens 資料、時鐘對齊、切片、預覽影片 | 回查動作片段與時間來源 |
| `StreamTest/Project01_Nymeria_Data_and_Scene_25Hz` | 25 Hz 頭部／身體歷史、future labels、TRAIN 身體速度、腳部啟動事件 | 建立事件時間軸與檢查量測品質 |
| `StreamTest/Project02_Nymeria_Regional_Context_25Hz` | BAF、HMD 校正、上下半身消融、past-only lag correlation、lead-cue 分組程式 | 檢驗身體是否具有超出 HMD 的預測價值 |
| `StreamTest/Project03_Nymeria_Event_Timelines` 與 `Project04_Nymeria_Event_Timelines` | 原生引擎量測、選取寬度及其他串流對照 | 檢查姿態改善是否真的改變動作與傳輸結果 |
| `StreamTest/Project05_Scene_Aware_Streaming` | 加入場景物件幾何的對照 | 區分身體資訊與場景資訊的效果 |

Project01 的主要輸入是頭部 `[25,7]` 與五個 body tracker `[25,5,7]`，位置為公尺、quaternion 為 XYZW；五個 tracker 是胸部 T8、左右手、左右腳代理點。25 個觀測跨 960 ms，預測 +40、80、120、160、200 ms。參與者在 train／validation／test 之間分離；train 14 人、validation 6 人、test 8 人。Test 有 9 段 recordings、182,685 個高度重疊視窗，統計不能當成 182,685 次獨立受試者實驗。Motion 用預留串流切片外的資料；streaming 用切片內資料，相同受試者維持同一 fold。

**既有消融支持身體具有額外預測資訊**

以下是固定 test、五個 horizon 平均的結果；先算 recording 平均，再對同一人的 recordings 等權重，最後對受試者等權重。綜合分數為 `position_mm / 100 + rotation_deg / 15`，越低越好。

| 輸入與方法 | 位置誤差 mm | 旋轉誤差 度 | 綜合分數 |
|---|---:|---:|---:|
| `head_only` 相同校正方法的 HMD 對照 | 8.857601 | 2.056504 | 0.225676 |
| `upper_only` 加胸部、手與 upper correlation | 8.641299 | 2.042548 | 0.222583 |
| `lower_only` 加雙腳與 lower correlation | 8.818976 | 2.053206 | 0.225070 |
| `body_no_corr` 加上下半身，不含 explicit lag correlation block | 8.599282 | 2.040856 | 0.222050 |
| `body_full` 加上下半身與 explicit lag correlation | 8.631880 | 2.040134 | 0.222328 |

`body_no_corr` 相對 `head_only` 的位置誤差降低約 **2.92%**，旋轉降低約 **0.76%**，綜合分數降低約 **1.61%**。8 位測試者的位置與綜合分數均改善，旋轉則為 7 位改善。`upper_only` 的綜合分數也在 8 人均改善；`lower_only` 的綜合分數在 6 人改善，位置只有 4 人改善。這使上半身成為優先分析方向，但 `upper_only` 同時包含胸、手與相關性特徵，目前無法單獨歸因於手臂。

身體的額外增益在較長的現有 horizon 更大：+40 ms 時 `body_no_corr` 相對 `head_only` 的位置改善約 0.015 mm、旋轉改善 0.00076 度；+200 ms 時約 0.607 mm、0.03415 度。這是 horizon 趨勢，不是身體提前 200 ms 的證據。

![相同方法下的頭部與身體消融](nymeria_review_20261130/matched_body_ablation.png)

遠端也有原始 `baf_pose` 與 MotionTransformer 比較。五個 horizon 平均，BAF 為 11.2128 mm／3.3841 度，MotionTransformer 為 9.6197 mm／3.7193 度，全身模型為 8.5993 mm／2.0409 度。這組結果包含 backbone／校正差異，不能將相對 BAF 的全部改善歸因於 body input。要回答「身體多提供多少資訊」，應使用上表的 `head_only` 對照。`hmd_adapter` 也是另一個不同基準，不能與原始 `baf_pose` 混稱。

另一項反例是神經 `body_correction` 的綜合分數 0.247204，比 `hmd_correction` 的 0.228599 差；並非所有加入身體的方式都有效。以上結果也尚未建立因果作用或跨資料集泛化。

來源：[test 整體結果](nymeria_review_20261130/evidence/overall.csv)、[配對比較](nymeria_review_20261130/evidence/paired_overall.csv)、[各 horizon](nymeria_review_20261130/evidence/cohort_horizon.csv)、[BAF 與區域比較](nymeria_review_20261130/evidence/baf_and_regions_by_horizon.csv)。

**提前訊號的程式已存在，事件證據仍需補齊**

`leadcue/cues.py` 提供四組可在決策時由歷史判定的情況：`body_first_head_quiet`、`head_already_moving`、`same_tick`、`other`。門檻由 TRAIN 的 p75 估計，採高低門檻遲滯，連續兩個觀測確認啟動，尋找最近 200 ms 內的身體啟動。`body_first_head_quiet` 只要求身體已動且頭仍相對低活動，**沒有要求未來頭部一定會動**。這是正確的線上條件，但仍需用未來 labels 檢查它預告頭部轉動的成功率與誤報率。

「quiet」是相對門檻，不是完全靜止。當前門檻下，quiet 可容許頭部平移約 0.253 m/s、角速率約 24.3 度/s，後續事件研究必須檢查這是否符合要說明的場景。兩個連續觀測也表示，標在第一個 high tick 的啟動，至少到下一個 tick、40 ms 後才獲確認；不能將回溯標記當成當下已知。

當前 active test 報告是整體與受試者／horizon 表，沒有這四組事件的樣本數與配對收益。`leadcue/report.py` 的分組評估程式存在，但目前保存的 active 結果不能回答 body-first 發生比例、提前多久，或增益是否集中於這組。

`pose_fusion/features.py` 有 0、40、80、120 ms lag correlation，將較早的 body motion 與已觀測到的較晚 head motion 配對，整個特徵限於歷史。`body_full` 的綜合分數沒有超越 `body_no_corr`，所以現有結果沒有支持「顯式提前相關性特徵特別有效」。它也不能排除其他非線性或事件層級的提前資訊。

Project01 notebook 02 保存了 **1,473 個腳部啟動事件，涵蓋 40 個 TRAIN segments**。規則要求腳速越過約 1.073 m/s，先前有安靜區間，同一隻腳持續五次量測高於門檻。事件依腳速強度排序，使用前後各一秒作回溯觀察，並未要求頭部較晚啟動。

目前保存的最強腳部事件是 `20230620_s1_alison_carter_act3_8fqa3z/seg001`、tick 14585。右腳越過門檻前 40 ms，頭部已約 0.812 m/s、62.8 度/s；越過時約 0.747 m/s、49.4 度/s。這個片段不能作「腳先動、頭尚未動」的範例，也未檢驗其他身體部位的起始先後。圖中的 51 個頭速樣本全部涉及插值，不能據此宣稱精確到單一 40 ms tick 的物理先後。

來源：[提前分組實作](nymeria_review_20261130/evidence/leadcue/cues.py)、[門檻](nymeria_review_20261130/evidence/thresholds.json)、[歷史相關性特徵](nymeria_review_20261130/evidence/pose_fusion/features.py)、[腳部事件原表](nymeria_review_20261130/evidence/foot_onset_example.csv)、[含保存輸出的原 notebook 文字](nymeria_review_20261130/evidence/project01_event_notebook.txt)。

**具體場景目前能從哪裡找**

官方 NymeriaPlus 資料提供 body、head trajectories、eye gaze、動作 narration、物件標註與影像等不同資料組。[官方資料布局](https://github.com/facebookresearch/nymeria_dataset/blob/main/nymeriaplus/layout.py)。本次檢查遠端 32 個 download sequence 目錄，32 個均有 head trajectory、XSens 與 `preview_rgb.mp4`；在標準位置均未找到 general／personalized gaze、motion narration、atomic action 或物件 3D bounding box。metadata 的 availability flag 不表示檔案已下載。[資產檢查紀錄](nymeria_review_20261130/asset_inventory.json)。

因此現在可以從預覽影片人工辨認情境，再以頭身軌跡驗證時序；要聲稱眼睛何時轉移視線，則需載入 gaze。若說「準備拿某個物件」，還要影片或語意標註支持。Nymeria 的這套流程沒有同步 CSI，body ground truth 只能提供身體資訊價值的參考，不能直接代替 CSI 輸入。

優先檢查下列候選場景；它們是依既有特徵與上半身消融提出的假設，尚未在影片中確認：

| 候選場景 | 要在資料中看到的順序 | 要避免的誤解 |
|---|---|---|
| 軀幹開始轉向，頭部稍後跟轉 | 胸部 signed turn 出現，head turn 仍小；稍後朝同方向轉頭並改變 FoV | 同時轉動只代表耦合；胸轉後頭不轉是必要負例 |
| 朝側邊伸手或開始操作，稍後轉頭查看 | 相對胸部的手部動作先出現，再有 head／FoV 轉移；影片確認操作對象 | 不能預設手一定早於眼睛，也不能由 upper-only 分離出手的效果 |
| 起身、彎身或跨步後移動視角 | 腳／軀幹狀態改變，接著 head translation／pitch 改變 | 步行可讓整個身體一起動；需扣除共同平移並確認頭部是否早已動 |

**姿態改善還需要接到 ROI 決策**

Project04 的 `outputs_five_frame/live_engine/b29066f8e6d3fb8cf198/report/paired.csv` 是一組完整固定 LoD 實驗：8 位測試者、3,990 個決策，三個預算下的 `changed_windows` 均為 0，coverage、SSIM 與 bytes 差異均為 0。這組方法只選擇以當下觀測 HMD 為中心的寬度，微小的 future pose 差異未跨越動作門檻。[配對原表](nymeria_review_20261130/evidence/streaming_fixed_lod_paired.csv)。

另有 `outputs_joint_grid` 的 BAF／上下半身比較，動作含 width 與 LoD，確實有不同動作及小幅、混合的結果；不能把前一組零差異推廣到所有串流實驗。Project05 場景實驗現存的 common-support 報告只有 2,768／3,990 個視窗，在場景條件相同下 body 引起的不同動作也很少，且不完整支持集可能影響估計。不同實驗應保留各自的 population、動作空間與分母。[joint grid 原表](nymeria_review_20261130/evidence/streaming_joint_grid_paired.csv)、[場景對照](nymeria_review_20261130/evidence/scene_common_support_paired.csv)。

這對本地研究的直接意義是：除了 pose error，應檢查新增訊號在哪些 origin 改變 partition mask、減少漏選，又增加多少多選。要找的案例最好位於視野轉換或 partition 邊界，使較早辨認的動作能產生實際選取收益。

**建議的下一輪驗證**

1. 先在 TRAIN／validation 找「頭部 history 很相似，身體狀態卻不同」的配對視窗，檢查後續 head／ROI 是否分歧。這比只有一張身體先動的圖更直接對應 HMD 資訊不足。若要配對，應同時控制當下姿態、頭速、近期轉向與場景相對位置。
2. 分別偵測胸、左右手與腳的啟動，保留身體先、頭先、同時及身體動但頭不跟進的負例。門檻與候選事件規則由 TRAIN 設定，validation 定案；去除同一事件產生的大量重疊視窗，先算事件數再算受試者支持。
3. 對候選事件回查影片／narration，量測 `head onset − body onset`，報告分布及不確定範圍。檢查原始 donor timestamps、插值、tracking gap 與兩種 tracker 的不同座標系；頭部平移與旋轉應分開分析。未來 labels 可用於回溯驗證，不能混入決策時的輸入。
4. 固定 BAF，建立 HMD、HMD＋body ground truth、HMD＋CSI 的相同 task 對照。Body 版本是機制參考；CSI 版本才回答部署問題。除了 body-first 分組，也報整體、誤報及受害事件；用遮蔽／打亂／延遲輔助訊號確認模型是否使用配對資訊。
5. 在本地共同 ROI evaluator 比較相同 origins、horizons、geometry 與 margins，報 Mean IoU、micro F1、FN／FP、選取數與 mask 改變比例。以受試者／recording／事件作群聚統計，不能以重疊視窗當獨立樣本。
6. 用線上可取得時間評估提前量。若身體只早 120 ms、確認需要 40 ms，剩餘 80 ms 還必須容納 CSI 累積、heatmap 等待、計算、通訊與選取；若不足，原本的動作先後便無法形成線上優勢。本地既有 centered heatmap 約 125–130 ms 的資料等待尤其需要納入。延長預測 horizon 可以另作實驗，不能從遠端 +200 ms 結果推論到本地 +1000 ms。

本地舊版 output adapter 與 alpha 的紀錄中，RF 打亂後結果很接近正確配對，CSI 額外增益仍弱；這不代表目前內部 latent residual 已失敗，也不能當成新方法成功的證據。新方法的 README 仍註明尚無真實 held-out 訓練結果。

**可以向老師陳述的研究脈絡**

> BAF 以頭部動作歷史估計未來姿態，但人在準備轉向或操作物體時，頭部以外的動作可能先透露接下來的視角變化。我們先利用 Nymeria 的同步頭身量測，找出這種情況發生在哪些場景、提前多久，以及它是否真的補足相似頭部歷史下的預測歧義；再驗證環境 CSI 能否在所需時間內提供這些線索，改善未來 ROI 選取。既有身體消融提供小幅正向依據，具體提前事件與 CSI 到 ROI 的收益是接下來要驗證的核心。

保存的 [來源對照與 SHA256](nymeria_review_20261130/evidence_manifest.json) 可定位每份原始結果；已核對 test report 中 6 份提取結果的 checksum。[重算程式](nymeria_review_20261130/build_evidence.py) 僅讀既有結果、整理證據與作圖，不訓練或選模。
