# Stage 3: Feature Engineering, Sequence Construction & Baseline Modeling Report

**Project Title:** Stock Market Volatility Forecasting Using Deep Learning: A Comparative Analysis of LSTM, GRU and Transformer Networks  
**Scope:** Stage 3 — Pipeline Audit, Feature Engineering, Sliding-Window Sequence Construction, Purge/Embargo Chronological Partitioning, Baseline Modeling (Historical Volatility & GARCH(1,1)), and Benchmark Evaluation  
**Status:** Completed — Awaiting User Review Before Proceeding to Stage 4 (Colab Deep Learning Implementation)  

---

## 1. Executive Summary

Stage 3 implementation has completed all technical deliverables:
1. **Pipeline Audit:** Audited `download.py`, `process.py`, `eda.py`, and all 5 processed datasets. Verified that returns are strictly computed from dividend/split-adjusted close prices and that 5-day forward realized volatility calculations match analytical definitions with zero lookahead bias.
2. **Feature Engineering:** Implemented a 22-variable feature pipeline spanning four financial feature families (Return, Historical Volatility, Price & Range, Volume). All features strictly utilize backward-looking information ($t \le \text{origin}$).
3. **Sliding-Window Sequence Construction:** Generated 3D input sequences of shape `(30, 22)` paired with scalar 5-day forward realized volatility targets for all five stocks.
4. **Chronological Splitting & Purge/Embargo:** Established Train (~70%), Validation (~15%), and Test (~15%) partitions with an explicit **5-trading-day purge/embargo** at both partition boundaries. Proved zero target-window overlap across partitions. Preprocessing `StandardScaler` objects were fitted exclusively on training data.
5. **Statistical Baseline Modeling:** Implemented and evaluated **Historical Volatility (HV-30 & HV-5)** and **GARCH(1,1)** using expanding-window walk-forward estimation across the 430 out-of-sample test trading days.
6. **Benchmark Evaluation:** Evaluated all models on exactly the same test observations using **MAE**, **RMSE**, and **QLIKE** (Quasi-Likelihood loss on variance).

---

## 2. Pipeline Audit & Causality Verification (Part 1)

* **Raw Data Dimensions:** Each of the 5 stocks contains exactly 2,932 records spanning `2015-01-01` to `2026-11-17`.
* **OHLCV Fields:** `['Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'Ticker']`.
* **Adjustment Integrity:** Log returns are calculated exclusively as $r_t = \ln(P_t^{\text{adj}} / P_{t-1}^{\text{adj}})$, ensuring that corporate actions (splits, dividends, bonus issues) do not cause artificial return or volatility spikes.
* **Forward Target Verification:** Formula $RV_{t, t+5} = \sum_{k=1}^5 r_{t+k}^2$ was benchmarked against an explicit iterative loop. Maximum floating-point discrepancy: $6.94 \times 10^{-18}$ (exact machine equivalence).
* **Causality & Leakage Audit:** All input features generated at day $t$ depend solely on data at or before day $t$. The target variable $\sigma_{t, t+5}$ is kept strictly outside the input tensor $X$.
* **Calendar Alignment:** Exactly 100.00% synchronized across all five stocks.

---

## 3. Feature Engineering Architecture (Part 2)

A modular 22-dimensional feature vector was engineered at each trading day $t$:

| Family | Feature Name | Mathematical Definition | Financial Rationale |
| :--- | :--- | :--- | :--- |
| **A. Return** | `Log_Return` | $r_t = \ln(P_t^{\text{adj}} / P_{t-1}^{\text{adj}})$ | Core stationary return signal |
| | `Return_Lag_1 .. 5` | $r_{t-1}, r_{t-2}, r_{t-3}, r_{t-4}, r_{t-5}$ | Autoregressive short-term momentum / mean reversion |
| | `Abs_Return` | $\|r_t\|$ | Linear return magnitude (volatility proxy) |
| | `Abs_Return_Lag_1` | $\|r_{t-1}\|$ | Lagged magnitude proxy |
| | `Squared_Return` | $r_t^2$ | Instantaneous daily realized variance proxy |
| | `Squared_Return_Lag_1`| $r_{t-1}^2$ | Lagged variance shock |
| **B. Volatility** | `Hist_Vol_5d` | $\sqrt{\sum_{k=0}^4 r_{t-k}^2}$ | Short-term 1-week historical realized volatility |
| | `Hist_Vol_10d` | $\sqrt{\sum_{k=0}^9 r_{t-k}^2}$ | Bi-weekly historical realized volatility |
| | `Hist_Vol_20d` | $\sqrt{\sum_{k=0}^{19} r_{t-k}^2}$ | Monthly historical realized volatility |
| | `Hist_Vol_30d` | $\sqrt{\sum_{k=0}^{29} r_{t-k}^2}$ | 6-week baseline volatility matching sequence lookback |
| | `Parkinson_Vol_10d` | $\sqrt{\frac{1}{40 \ln 2} \sum_{k=0}^9 \ln(High_{t-k} / Low_{t-k})^2}$ | Efficient intra-day extreme-value volatility estimator |
| **C. Price/Range**| `HL_Range_Ratio` | $(High_t - Low_t) / Close_t$ | Intra-day trading intensity / spread proxy |
| | `OC_Return` | $(Close_t - Open_t) / Open_t$ | Pure intra-day cash market return |
| | `Close_to_SMA10` | $(Close_t / SMA_{10}(Close)_t) - 1.0$ | Short-term trend deviation |
| | `Close_to_SMA30` | $(Close_t / SMA_{30}(Close)_t) - 1.0$ | Medium-term trend deviation |
| **D. Volume** | `Volume_Pct_Change`| $(Volume_t - Volume_{t-1}) / Volume_{t-1}$ (clipped) | Volume growth / liquidity shock |
| | `Volume_to_SMA20` | $Volume_t / SMA_{20}(Volume)_t$ | Relative abnormal volume ratio |
| | `Log_Volume` | $\ln(Volume_t + 1)$ | Normalized log volume scale |

*Division-by-zero protection was added for volume percentage changes, ensuring zero `inf` and zero `NaN` values across all feature sets.*

---

## 4. Sequence Construction & Partitioning with Purge / Embargo (Parts 3 & 4)

### 4.1 Chronological Partition Boundaries
Total eligible forecast origins per stock: **2,898** (indices 29 through 2926).

| Partition | Number of Sequences | Percentage | Forecast Origin Dates | Target Return Evaluation Dates | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Training** | **2,028** | **69.98%** | 2015-02-12 to 2023-05-03 | 2015-02-13 to 2023-05-10 | Model optimization |
| **Purge 1** | **5** (removed) | 0.17% | 2023-05-04 to 2023-05-10 | Embargo window | Target isolation |
| **Validation** | **430** | **14.84%** | 2023-05-11 to 2025-02-03 | 2023-05-12 to 2025-02-10 | Hyperparameter tuning & early stopping |
| **Purge 2** | **5** (removed) | 0.17% | 2025-02-04 to 2025-02-10 | Embargo window | Target isolation |
| **Testing** | **430** | **14.84%** | 2025-02-11 to 2026-11-09 | 2025-02-12 to 2026-11-17 | Strictly out-of-sample benchmarking |
| **Total** | **2,898** | **100.0%** | **2015-02-12 to 2026-11-09** | **Full Range Covered** | Zero Overlap |

### 4.2 Mathematical Proof of Zero Target-Window Overlap
1. **Train $\rightarrow$ Validation:**
   * Last training forecast origin: $t = \text{2023-05-03}$. Its 5-day forward target aggregates returns from **2023-05-04 to 2023-05-10**.
   * First validation forecast origin: $t = \text{2023-05-11}$. Its 5-day forward target aggregates returns starting on **2023-05-12**.
   * **Overlap:** $0.0$ trading days. Zero target leakage.
2. **Validation $\rightarrow$ Testing:**
   * Last validation forecast origin: $t = \text{2025-02-03}$. Its 5-day forward target aggregates returns from **2025-02-04 to 2025-02-10**.
   * First test forecast origin: $t = \text{2025-02-11}$. Its 5-day forward target aggregates returns starting on **2025-02-12**.
   * **Overlap:** $0.0$ trading days. Zero target leakage.

### 4.3 Scaler Isolation
* For each stock, a `StandardScaler` was fitted **exclusively on the 2,028 training rows** ($\le \text{2023-05-03}$).
* Validation and test features were transformed strictly using training means $\mu_{\text{train}}$ and training standard deviations $\sigma_{\text{train}}$.
* Scaler objects were serialized to `models/scalers/{ticker}_scaler.joblib`.

### 4.4 3D Array Dimensions
For each stock, arrays are saved in compressed NumPy archives `data/sequences/{ticker}_sequences.npz`:
* `X_train`: `(2028, 30, 22)` | `y_train`: `(2028,)`
* `X_val`: `(430, 30, 22)` | `y_val`: `(430,)`
* `X_test`: `(430, 30, 22)` | `y_test`: `(430,)`
* `rv_test`: `(430,)` (target realized variance for exact QLIKE loss computation)

---

## 5. Statistical Baseline Modeling Methodology (Part 5)

### 5.1 Baseline 1: Historical Volatility (HV-30 and HV-5)
Under the random walk benchmark, future daily variance equals recent sample daily variance:
$$\widehat{RV}_{t, t+5}^{\text{HV-30}} = 5 \times \left( \frac{1}{30} \sum_{j=0}^{29} r_{t-j}^2 \right) = \frac{5}{30} \sum_{j=0}^{29} r_{t-j}^2$$
$$\hat{\sigma}_{t, t+5}^{\text{HV-30}} = \sqrt{\widehat{RV}_{t, t+5}^{\text{HV-30}}}$$
Similarly, for HV-5:
$$\widehat{RV}_{t, t+5}^{\text{HV-5}} = \sum_{j=0}^4 r_{t-j}^2, \quad \hat{\sigma}_{t, t+5}^{\text{HV-5}} = \sqrt{\widehat{RV}_{t, t+5}^{\text{HV-5}}}$$

### 5.2 Baseline 2: GARCH(1,1) Walk-Forward Model
* **Return Scaling:** Daily log returns were scaled by $100$ ($R_t = 100 \times r_t$) to ensure rapid, globally stable convergence of the quasi-maximum likelihood optimizer in the `arch` package.
* **Estimation Scheme:** At each of the 430 out-of-sample test forecast origins ($t = 2497, \dots, 2926$), an expanding window of historical returns ($r_0, \dots, r_t$) was used to re-estimate the GARCH(1,1) parameter vector $(\omega, \alpha, \beta)$ with zero future leakage.
* **Multi-Step Conditional Variance Forecast:**
  $$\hat{\sigma}_{t+1|t}^2 = \omega + \alpha \epsilon_t^2 + \beta \sigma_t^2$$
  $$\hat{\sigma}_{t+h|t}^2 = \omega + (\alpha + \beta) \hat{\sigma}_{t+h-1|t}^2, \quad \text{for } h = 2, 3, 4, 5$$
* **Aggregation to 5-Day Horizon:**
  $$\widehat{RV}_{\%, t, t+5} = \sum_{h=1}^5 \hat{\sigma}_{t+h|t}^2$$
  $$\widehat{RV}_{\text{dec}, t, t+5} = \frac{\widehat{RV}_{\%, t, t+5}}{10{,}000}, \quad \hat{\sigma}_{\text{dec}, t, t+5} = \sqrt{\widehat{RV}_{\text{dec}, t, t+5}}$$

---

## 6. Evaluation Framework & Empirical Baseline Results (Part 6)

### 6.1 Evaluation Metrics Formulas
1. **Mean Absolute Error (MAE):** $\text{MAE} = \frac{1}{N} \sum_{i=1}^N |\hat{\sigma}_i - \sigma_i|$
2. **Root Mean Squared Error (RMSE):** $\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (\hat{\sigma}_i - \sigma_i)^2}$
3. **Quasi-Likelihood Loss (QLIKE):** Evaluated strictly on realized variance ($RV$) and forecasted variance ($\widehat{RV}$):
   $$\text{QLIKE}_{\text{Normalized}} = \frac{1}{N} \sum_{i=1}^N \left( \frac{RV_i}{\widehat{RV}_i} - \ln\left(\frac{RV_i}{\widehat{RV}_i}\right) - 1 \right)$$
   *(Numerically stable with clipping at $\epsilon = 10^{-8}$; non-negative with global minimum at $0$).*

### 6.2 Baseline Results on Test Partition (430 Out-of-Sample Trading Days)

| Stock Symbol | Model | MAE | RMSE | QLIKE (Normalized) | QLIKE (Canonical) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RELIANCE.NS** | Historical Volatility (30d) | 0.01079 | 0.01546 | 0.5351 | -5.8485 |
| | Historical Volatility (5d) | 0.01294 | 0.01983 | 0.9241 | -5.4595 |
| | **GARCH(1,1)** | **0.01205** | **0.01623** | **0.4622** | **-5.9214** |
| **HDFCBANK.NS** | Historical Volatility (30d) | 0.01012 | 0.01339 | 0.4543 | -6.2183 |
| | Historical Volatility (5d) | 0.01104 | 0.01486 | 1.6019 | -5.0707 |
| | **GARCH(1,1)** | **0.01016** | **0.01267** | **0.4407** | **-6.2319** |
| **INFY.NS** | Historical Volatility (30d) | 0.01481 | 0.01860 | 0.4740 | -5.3691 |
| | Historical Volatility (5d) | 0.02001 | 0.02561 | 3.4181 | -2.4250 |
| | **GARCH(1,1)** | **0.01492** | **0.01854** | **0.4998** | **-5.3434** |
| **ICICIBANK.NS** | Historical Volatility (30d) | 0.00938 | 0.01231 | 0.4837 | -6.1902 |
| | Historical Volatility (5d) | 0.01152 | 0.01553 | 2.5776 | -4.0963 |
| | **GARCH(1,1)** | **0.01120** | **0.01364** | **0.4666** | **-6.2074** |
| **TCS.NS** | Historical Volatility (30d) | 0.01322 | 0.01772 | 0.5065 | -5.6041 |
| | Historical Volatility (5d) | 0.01723 | 0.02377 | 1.7479 | -4.3628 |
| | **GARCH(1,1)** | **0.01347** | **0.01757** | **0.5239** | **-5.5868** |

### 6.3 Key Econometric Findings
1. **HV-30 vs HV-5:** HV-30 consistently outperforms HV-5 across all five stocks. HV-5 suffers from high noise sensitivity (QLIKE reaches up to 3.41 on INFY due to erratic short-term spikes), whereas a 30-day baseline provides a much more stable empirical anchor.
2. **GARCH(1,1) Superiority on Variance Loss:** GARCH(1,1) achieves the lowest QLIKE loss on RELIANCE (0.4622 vs 0.5351), HDFCBANK (0.4407 vs 0.4543), and ICICIBANK (0.4666 vs 0.4837). By modeling volatility clustering and mean reversion toward the unconditional variance, GARCH(1,1) avoids the persistent over/under-estimation common in pure historical rolling averages.
3. **Benchmark for Deep Learning:** These GARCH(1,1) and HV-30 metrics establish the rigorous benchmark that our Colab-trained LSTM, GRU, and Transformer Encoder networks must aim to surpass.

---

## 7. Artifacts & Generated Files (Part 7)

### 7.1 Source Code Modules
* [`src/features.py`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/src/features.py): 22-dimensional feature engineering pipeline.
* [`src/splitter.py`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/src/splitter.py): Chronological partition calculation and purge/embargo validation.
* [`src/sequence_builder.py`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/src/sequence_builder.py): 3D sequence construction, training scaler fitting, and `.npz` serialization.
* [`src/evaluation.py`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/src/evaluation.py): Modular evaluation metrics (MAE, RMSE, QLIKE normalized & canonical).
* [`src/baselines/historical_volatility.py`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/src/baselines/historical_volatility.py): HV-30 and HV-5 baseline forecaster.
* [`src/baselines/garch.py`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/src/baselines/garch.py): Walk-forward expanding-window GARCH(1,1) forecaster.
* [`src/visualization/plot_baselines.py`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/src/visualization/plot_baselines.py): Generates baseline comparison plots.

### 7.2 Datasets & Colab-Ready Sequences
* **Features:** [`data/features/`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/data/features/) (`RELIANCE.NS_features.csv`, etc.)
* **3D Sequence Archives (`.npz`):** [`data/sequences/`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/data/sequences/)
  * `RELIANCE.NS_sequences.npz`, `HDFCBANK.NS_sequences.npz`, `INFY.NS_sequences.npz`, `ICICIBANK.NS_sequences.npz`, `TCS.NS_sequences.npz`.
* **Sequence Metadata:** `data/sequences/{ticker}_metadata.json` and `all_sequences_summary.json`.
* **Fitted Scalers:** [`models/scalers/`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/models/scalers/) (`{ticker}_scaler.joblib`).
* **Predictions:** [`data/predictions/`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/data/predictions/)
  * `hv_predictions_{ticker}.csv` and `garch_predictions_{ticker}.csv`.

### 7.3 Results & Figures
* **Comparison CSV:** [`reports/baseline_comparison_results.csv`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/reports/baseline_comparison_results.csv)
* **High-Resolution Figures (300 DPI):**
  1. [`reports/figures/baseline_forecasts_comparison.png`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/reports/figures/baseline_forecasts_comparison.png): Actual vs HV-30 vs GARCH(1,1) time series across all 430 test trading days.
  2. [`reports/figures/baseline_metrics_comparison.png`](file:///Users/chinmayaadiga/Documents/Chinmaya%20Adiga/Engineering/Stock-Volatility-Forecasting/reports/figures/baseline_metrics_comparison.png): Grouped bar chart comparing MAE, RMSE, and QLIKE.

---

## 8. Verification Checklist (Part 8)

* [x] **Usable engineered datasets:** All 5 stocks processed with 22 clean features, 0 NaNs, 0 Infs.
* [x] **Correct 3D sequence shapes:** Train `(2028, 30, 22)`, Val `(430, 30, 22)`, Test `(430, 30, 22)` for all stocks.
* [x] **Zero future information leakage:** Features strictly use $t \le \text{origin}$.
* [x] **Zero target-window overlap:** 5-trading-day purge/embargo verified between Train-Val and Val-Test.
* [x] **Scaler isolation:** `StandardScaler` fitted exclusively on training data ($\le \text{2023-05-03}$).
* [x] **Baselines implemented:** Historical Volatility (30d and 5d) and GARCH(1,1) successfully generated 5-day forecasts.
* [x] **Metrics calculated:** MAE, RMSE, and QLIKE loss evaluated on exact matching test sets.
* [x] **Colab readiness:** Sequences and scalers saved in portable `.npz` and `.joblib` formats.
* [x] **Constraints maintained:** No PyTorch installed locally, no DL models run locally, no Git commits or pushes made.

---

*Stage 3 implementation is complete and verified. Awaiting your review before proceeding to Stage 4 (Google Colab Deep Learning Notebooks & Architecture Design for LSTM, GRU, and Transformer).*