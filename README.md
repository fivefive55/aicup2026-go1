# AI CUP 2026 圍棋玩家辨識（競賽一）程式碼

最終上傳版 v27：Public 0.9095105、Private 0.9255754。方法說明見技術報告。

## 我們驗證過什麼

| 部分 | 驗證方式 | 結果 |
|---|---|---|
| 新增測試集 800 列與整份上傳檔 | 在現有的各成分分數檔上，用這個資料夾的程式執行第 5 步 | 跟上傳的 v27 逐位元相同（sha256 `5820A4AB7FE92C8BECBE057A4F9A1CE8C89504B7AD363BCE89309606109E3494`） |
| 原測試集 800 列 | 用 `orig_test_1107\` 重跑習慣統計、合併、重排；神經網路分數用當時存下的 | `habit_none.csv`、`fused_none.csv`、`fused_auto.csv` 都跟當時的檔案逐位元相同 |
| 上游（KataGo 特徵、F10、個人化落子模型訓練、PLDA、神經網路推論） | 沒有整段重跑（需要約 300 GPU 小時） | 包裡的程式跟三台 GPU 機器上實際執行的版本逐檔比對過：除了 `movelik.py` 之外，程式碼都相同（整理公開版時只改了部分註解和提示訊息）；`movelik.py` 的差異見下面「版本說明」 |

這個 repo 只放產生最終上傳檔需要的程式；開發中做過、最後沒有採用的實驗和分析工具沒有放進來。

## 資料夾

| 位置 | 內容 |
|---|---|
| `orig_test_1107\` | **原測試集**：產生最終 800 列（11/07）時的程式快照，含 `submit.ps1`、`experiments.ps1`（baseline E1–E6 訓練）、`seq.ps1`（序列模型 SEQ 訓練）與它們用的 `tools\`、`pipeline\`；`start.ps1` 負責建環境、下載資料，`*.bat` 是雙擊執行的入口 |
| `tools\` | 新增測試集用的較新版本：習慣統計（加入黑白兩色與角部開局 copen）、PLDA（`plda.py`、`score_v3.py`、`score_v5.py`、`score_v7.py`）、組上傳檔（`make_submission_v2.py`，會用到 `rerank.py`、`common.py`） |
| `scripts_v3\` | 本機驗證池（`make_v3_pool.py`：598 位候選人、1,200 題、4 折）、訓練玩家樣本（`make_train_sample.py`） |
| `nv15_player\` | KataGo 逐手特徵抽取（`kata_dump.py`、`kata_dump2.py`、`kata_dump3.py`）、新題的 SEQ 向量（`seq_dump.py`）、F10 與 D（`train_mvpool.py`）、認對手用的編碼器（`train_mvpool_h.py`）、落點補充（`mvpos.py`）、`dump_owners.py` |
| `nv15_player\data_prep\` | 抽訓練玩家棋譜（`mk_bg*.py`，bg1–bg8）、對調執色（`opp_csv.py`） |
| `pack_5080\movelik.py` | 個人化落子模型 A 系列：`prep`、`train`、`score` |
| `fusion\` | 新增測試集：習慣分支 cbk、HD、基底融合、另加成分融合、尺度校正、聯合指派（結構重排）、組上傳檔。`conf*.py`、`flib*.py`、`hab6.py`、`87_fair_lno.py`、`98_v17_why.py`、`99_struct_sim.py`、`112_eval_new.py` 是被其他程式 import 的共用模組 |
| `fusion\oppid\` | 認對手與段位分布成分 R（`rk0_inspect.py`、`oid1.py`） |
| `run_scripts\` | 當時在 GPU 機器上實際執行的 shell 腳本，原樣保留，只遮掉主機名與 GPU 編號。裡面的路徑是我們機器上的。`nv_k3.sh` 的中文註解在原檔就已經是亂碼 |

`nv15_player`、`pack_5080` 是開發時的工作資料夾名稱，沿用未改。`fusion` 的程式把中間結果寫到 `$D\fable\`，這是資料夾名稱，沿用未改。

## 程式來源

- `orig_test_1107\pipeline\utils.py`、`network.py`：官方 baseline（AILAB-NDHU/AICup-2026-Tutorial）的原檔。
- `orig_test_1107\pipeline\extract_features.py`、`train_player.py`、`predict_player.py`：由官方 notebook 改寫，加上多進程、續跑、排除驗證玩家等功能。
- 其他程式由我們撰寫，開發時使用了生成式 AI 輔助，詳見技術報告「捌、使用的外部資源與參考文獻」。

## 環境

- 新增測試集的融合與組檔：Python 3.13、NumPy、pandas、SciPy，只用 CPU（Windows）。
- KataGo 特徵抽取與 F10：Python 3.8、PyTorch 2.4.1+cu118（Linux、GTX 1080 Ti）。
- 個人化落子模型：Python 3.14、PyTorch 2.11.0+cu128（Linux、RTX 5080）。
- 原測試集神經網路：Python 3.12.10、PyTorch 2.11.0+cu128、NumPy 2.5.4（Windows、RTX 5080）。套件見 `requirements.txt`。

各機器的詳細版本見技術報告「壹、環境」。

需要另外下載的外部資源（不在這個資料夾）：

- KataGo Human SL 網路 `b18c384nbt-humanv0.ckpt`：來自 KataGo v1.15.0 release，放在 `nv15_player\models\`。設定檔 `kata_cfg.json` 的產生方式見 `run_scripts\nv_k.sh`。
- KataGo v1.15.3 原始碼的 `python\` 資料夾：放在 `nv15_player\third_party\katago\python\`。`kata_dump*.py` 會從這裡 import `board`、`features`、`model_pytorch`、`load_model`、`sgfmetadata`、`gamestate`，原檔未修改。

`seq_dump.py` 會從 `nv15_player\pipeline\` import `utils`、`seq_model`，並讀 `nv15_player\models\seq_final.pth`。執行前要把 `orig_test_1107\pipeline\utils.py`、`orig_test_1107\pipeline\seq_model.py` 和 SEQ 的權重複製到那裡（我們在伺服器上就是這樣放的）。

`movelik.py` 的 `import kit` 是我們在 Windows 訓練機上顯示進度用的小工具。沒有這個模組時，程式會改用內建的替代函式，不影響結果。

## 路徑設定（環境變數）

| 變數 | 用途 | 預設（我們機器上的路徑） |
|---|---|---|
| `AICUP_DATA` | 資料根目錄：官方資料、特徵、各成分分數 | `C:\aicup_work\aicup_go` |
| `AICUP_OUT` | 上傳檔輸出位置 | 我們的下載資料夾 |
| `AICUP_NV15DATA` | `data_prep\mk_bg*.py` 寫出訓練玩家 CSV 的資料夾 | 我們本機同步伺服器資料的資料夾 |
| `AICUP_PKGFT` | `mk_bg5.py`、`mk_bg6.py` 讀的 `k3_owners.txt`（由 `nv15_player\dump_owners.py` 產生）所在的資料夾 | 我們本機的資料夾 |

`AICUP_DATA` 底下的主要結構：

- `v11\training\`：官方訓練資料（v1.1）。
- `real_tests\tests\`：原測試集。
- `tests_v2\x\tests\`：新增測試集。
- `val_v11\`：原測試集的本機驗證（`orig_test_1107\tools\make_local_val.py` 產生，含 `holdout_players.txt`）。
- `bench\v3_8001\`：新題的本機驗證池（`scripts_v3\make_v3_pool.py` 產生）。
- `nv15\`：KataGo 特徵、F10 與 D 的向量、各成分分數。
- `v2run\`：習慣統計與 PLDA 的分數。
- `fable\`：新題融合的中間結果與基底分數。
- `submit_check\fused_auto.csv`：原測試集 800 列的最終結果。

以下指令都在這個資料夾執行；`$D` 代表 `$env:AICUP_DATA`。

## 執行順序

### 1. 原測試集（`orig_test_1107\`，Windows、RTX 5080）

1. `experiments.ps1`：訓練 baseline 系列。最終用 E5：先黑白棋局都用訓練到第 10 個 epoch（E2），再接著練到第 20 個，取第 15 個 epoch（`experiments\E5_mixed_20ep\epoch_15.pth`）。
2. `seq.ps1`：訓練序列模型 SEQ，得到 `seq\model\final.pth`。
3. 執行 `submit.ps1 -Weights experiments\E5_mixed_20ep\epoch_15.pth`：依序跑習慣統計、E5 與 SEQ 推論後平均、合併、自動結構重排。結果在 `submissions\<日期時間>\fused_auto.csv`，把它複製到 `$D\submit_check\`。
   - 不加 `-Weights` 時，程式會從 `experiments\results.csv` 挑本機分數最高的模型；
   - 如果什麼模型都找不到，只會產生習慣統計的檔案。

### 2. 新增測試集的資料與特徵（Linux GPU 伺服器）

1. `scripts_v3\make_v3_pool.py` 建本機驗證池；`scripts_v3\make_train_sample.py` 產生 `train_sample_emb.csv`（1,500 位訓練玩家樣本）。
2. `nv15_player\data_prep\mk_bg.py`、`mk_bg1b.py`、`mk_bg2.py` … `mk_bg8.py` 依序抽訓練玩家棋譜（bg1–bg8）。
   - `mk_bg5.py`、`mk_bg6.py` 另外需要：`k3_owners.txt`，以及 `fusion\64_train_twins.py` 產生的 `64_train_twins.csv`。
3. KataGo 逐手特徵：
   - `kata_dump.py`、`kata_dump2.py`：`run_scripts\nv_kb.sh`、`nv_q2.sh`、`nv_qt2.sh`、`nv_b*.sh`；
   - `kata_dump3.py`：`run_scripts\nv_k3.sh`、`nv_k4.sh`、`nv_bg56.sh`、`nv_bg7.sh`、`nv_bg8.sh`；
   - 落點補充：`mvpos.py`，見 `run_scripts\nv_mvpos.sh`。這支腳本也用 `--dump-val` 產生 F10 的驗證玩家清單 `val_players_D.txt`。
4. 新題的 SEQ 向量：`nv15_player\seq_dump.py`，見 `run_scripts\nv_run1.sh`。

### 3. 基底成分

1. 習慣統計（新題版）。原始指令沒有存檔，以下是依實驗紀錄推回的：

   ```
   python tools\habits.py --train $D\v11\training --tests $D\tests_v2\x\tests --splits 2_public 2_private --colors BW --features new --scores-dir $D\v2run\habitnew2_test2
   python tools\habits.py --train $D\v11\training --tests $D\bench\v3_8001 --splits val --colors BW --features new --scores-dir $D\v2run\habitnew2_v3_8001
   ```

2. PLDA：`fusion\run_v5d_scores.ps1`。這支腳本是依參數和檔案時間推回的指令，原始指令沒有存檔；它寫到 `v2run_repro\`，不會覆蓋原本的結果。
3. 模型 D 與 v7 分數：
   - 訓練與抽向量：`train_mvpool.py`，見 `run_scripts\nv_d.sh`、`nv_embd.sh`。
   - 分數：`python tools\score_v7.py --parts $D\v2run\v5dscore_test2 --mv $D\nv15\mvD_test2.npz --out $D\v2run\v7score_test2`。
   - D 在最終融合裡的權重是 0。但後面的程式會用它把舊融合裡的 D 減掉、對帳，所以仍然需要。
4. F10 訓練與抽向量：`train_mvpool.py train`、`embed`，見 `run_scripts\nv_f10.sh`，得到 `$D\nv15\mvF10_{v3,test2}.npz`。
5. 習慣分支 cbk 與 HD：`fusion\82_hab6_extract.py`（每盤的習慣 token，寫到 `$D\fable\hab6\`）、`86_hab6b_opening.py`、`61_twins.py`、`30_lno_make.py`、`66_hd_term.py`、`88_v9hd_cbk.py`。
6. 基底分數：

   ```
   python fusion\eval_mv_cbk.py mvF10 --skip-v3 --tau1 0.424 --submit 0,3
   ```

   - 輸出在 `$D\fable\eval_mv_cbk\mvF10_t0.424\t2_hd`。**這支程式一開始會先刪掉同名資料夾**。
   - 我們把結果另外複製成 `mvF10_t0.424_F3` 保存，第 5 步讀的是這份。重跑時請複製成同樣的名稱。

### 4. 另加成分

1. 個人化落子模型：`pack_5080\movelik.py prep` → `train` → `score`。
   - `prep` 需要的 `data\` 資料夾：訓練玩家 CSV `train_bg*.csv`（第 2 步產生），加上 `v3\` 與 `test2\` 的候選人和題目 CSV。
   - 各版本的參數見 `run_scripts\`：

     | 版本 | 腳本 |
     |---|---|
     | A | `x05_movelik.sh` |
     | A2 | `q_movelik2.sh` |
     | A5 | `q_movelik5.sh` |
     | A7 | `q_movelik7.sh` |
     | A9 | `q_movelik9.sh` |
     | A10 | `q_movelik10.sh` |
     | A12 | `q_movelik12.sh`（用 `--init` 從 A10 的 `final.pt` 接著訓練） |

   - A、A2 用修正後的計分重新計分，見 `q_rescore.sh`。腳本裡的 `movelikA_rs` 資料夾放的是 A 的 `final.pt` 複本（md5 相同）。
   - 計分結果 `results\movelik_{v3,pub2,priv2}.npz` 複製到 `$D\nv15\<名稱>\`：

     | `nv15\` 資料夾 | 來源 |
     |---|---|
     | `Af` | `movelikA_rs\results_fix` |
     | `A2f` | `movelik2\results_fix` |
     | `A5` | `movelik5\results` |
     | `A7` | `movelik7\results` |
     | `A9` | `movelik9\results` |
     | `A10` | `movelik10\results` |
     | `A12` | `movelik12\results` |

2. 認對手 R：
   - `data_prep\opp_csv.py` 對調執色 → `kata_dump3.py` 抽特徵 → `train_mvpool_h.py embed`（用 F10 的權重），見 `run_scripts\q_opp.sh`。
   - `fusion\oppid\rk0_inspect.py` 產生 `train_player_rank.csv`。它會先讀幾個舊的特徵檔做檢查，缺檔會停下。
   - `fusion\oppid\oid1.py` 產生 `$D\nv15\OPPID\rank_*.npz`，另外會把 `oid_rank_*.npz` 寫在程式所在的資料夾。

### 5. 組最終上傳檔（Windows、CPU）

`$env:AICUP_OUT` 裡要先有 `submission_v16.csv`，程式會拿它做差異比對。

```
python fusion\113_submit_add.py --ver v27 --base $D\fable\eval_mv_cbk\mvF10_t0.424_F3\t2_hd --add match:Af/movelik:2 --add match:A2f/movelik:2 --add match:A5/movelik:2 --add match:OPPID/rank:1 --add match:A7/movelik:3 --add match:A9/movelik:3 --add match:A10/movelik:3 --add match:A12/movelik:3
```

這一步會呼叫 `rerank_structure_v2.py`（結構重排）和 `tools\make_submission_v2.py`。後者會接上原測試集 800 列組成 1,600 列，並在寫檔前檢查格式：四份題目都齊全、題號與前綴正確、每列五位候選人都在該題所屬的候選名單裡；有問題就停下、不寫檔。

## 版本說明：`movelik.py`

七個個人化落子模型都可以用這裡的同一支 `movelik.py` 重現。實際訓練時用過三個版本，我們把舊版從 GPU 機器抓回來逐行比對：

- 這裡的版本比 A5、A7、A9、A10 和 A、A2 重新計分時用的版本，只多了 `--init` 選項。不加這個選項時，程式碼路徑和亂數種子都跟舊版相同。
- A 訓練時用的更早版本，另外只差兩處：
  - 內部驗證排除野狐玩家：這是為了一個沒採用的實驗（A3）加的；野狐棋譜只當參考，最終版的模型都沒有使用，A 的資料裡也沒有野狐玩家，所以結果相同；
  - 計分時的 BatchNorm 模式修正：這正是 A 要重新計分的原因。

## 訓練權重

權重檔太大，不放在 repo 裡，放在這個 repo 的 Releases 頁面（`go1_weights.zip`，約 293 MB）。下載後解壓到這個資料夾，會得到 `weights\`（約 316 MB），md5 見 `weights\MD5SUMS.txt`。訓練時的原始檔名是各自資料夾裡的 `final.pt`，這裡改成看得出是哪個模型的名字；用的時候照原本的路徑放回去，或把指令的 `--model`／`--weights` 指到這裡。

| 檔案 | 成分 | 大小 |
|---|---|---|
| `e5_epoch15.pth` | 原測試集 baseline 神經網路 E5（第 15 個 epoch；原路徑 `experiments\E5_mixed_20ep\epoch_15.pth`） | 18 MB |
| `seq_final.pth` | 序列模型 SEQ（原測試集與新題共用；原路徑 `seq\model\final.pth`、`nv15_player\models\seq_final.pth`） | 11 MB |
| `mvpool_d.pt` | 模型 D（最終權重 0，計算基底時用來減掉舊融合裡的 D） | 6 MB |
| `mvpool_f10.pt` | F10（認對手 R 也用它抽對手的盤向量） | 6 MB |
| `movelik_A.pt` | 個人化落子模型 A（10×128） | 12 MB |
| `movelik_A2.pt` | A2（12×192） | 32 MB |
| `movelik_A5.pt` | A5（14×256） | 65 MB |
| `movelik_A7.pt` | A7（12×192，每盤 64 手） | 32 MB |
| `movelik_A9.pt` | A9（14×256，每盤 64 手） | 65 MB |
| `movelik_A10.pt` | A10（12×192，每盤 128 手） | 32 MB |
| `movelik_A12.pt` | A12（A10 接著練） | 32 MB |
| `v27_base_t2_hd\` | v27 正式題的基底分數（第 5 步 `--base` 讀的資料夾，原路徑 `$D\fable\eval_mv_cbk\mvF10_t0.424_F3\t2_hd`） | 4 MB |

KataGo Human SL 網路 `b18c384nbt-humanv0.ckpt`（約 309 MB，md5 `79231dd089531e204c2986a37bd7e579`）是外部模型，請從 KataGo 的發布頁下載，不放在這裡。

PLDA 沒有權重檔。每次執行 `tools\score_v5.py` 時，都會用訓練玩家的 KataGo 特徵當場擬合（閉式解，沒有隨機性），所以要附的是那些特徵檔，不是模型。
