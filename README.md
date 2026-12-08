# BEAT Challenge — `v11` Colab Pro 突破實驗庫

> **安全提醒**：請務必確認 GitHub Repo `alancheng49/BEAT-Challenge` 為 **Private**！

## 資料夾結構
- `BEAT_v11_Colab.ipynb`：一鍵式 Colab Pro Notebook（建議選 **L4 / A100 GPU + High-RAM**）
- `bess-contest-starter/`：官方模擬器、計費引擎與 64 棟訓練資料（13 MB）
- `baseline_v10/`：`submission_v10`（Public `6.90%`）的程式碼、全量權重與 4-Fold + South 基準權重
- `v11/`：
  - `sdp_controller.py`：純 NumPy 向量化 **1D Multi-Stage Bellman SDP**（CVaR-$\alpha$ 需量分解 + 精準非線性 `clip_power` + 氣候/波動率雲遮防護）
  - `exp01_eval_sdp.py`：多核心平行評測（Fold 0 / South→North / 全 64 棟 4-Fold OOF）、2×2 消融實驗與直接針對電費的座標優化
  - `features_v11.py`：**美國夏令時間（DST）1 小時作息位移對齊**（負載改用 wall-clock 小時、PV/溫度維持標準時間）
  - `exp02_train_v11.py`：Colab Pro GPU PyTorch MLP 加速訓練 + 拆分 PV 雲遮尾端（`q0V05_`, `q0V15_`, `q0N15_`），匯出純 NumPy `weights.npz`（`< 3.5 MB`, `allow_pickle=False`）
  - `exp03_build_v11.py`：打包零外部依賴單檔 `submission_v11/my_strategy.py` + `weights.npz` 並跑完所有邊界/速度驗證

## 基準分數對照（`v10` Public = `6.90%`）
- **Fold 0（16 棟）**：`v10` LP = `7.463%` → `v11.0` SDP = **`8.102%` (`+0.639%`, 13/16W)** → `v11.1` 修正 `b56`/`b13` 與 6x 提速
- **South → North（12 棟極端跨氣候遷移）**：`v10` LP = `6.333%` → `v11` LP(DST) = **`6.488%` (`+0.155%`)**
- **全 64 棟 4-Fold Unseen OOF**：`v10` LP = `6.918%`
