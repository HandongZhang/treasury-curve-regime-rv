# treasury-curve-regime-rv
# Regime-Aware U.S. Treasury Yield Curve Relative Value Strategy

A walk-forward quantitative research project studying the **2s10s U.S. Treasury spread** using FRED daily macro data (2005–2026), classical curve diagnostics (ADF, Johansen, PCA), and Hidden Markov Model (HMM) regime switching.

## Key Findings

- **No Static Long-Term Cointegration:** Over 2005–2026 (5,497 U.S. Treasury trading days after removing weekend zero-volatility artifacts), both 2Y and 10Y yields are $I(1)$, and the Johansen trace test fails to reject no cointegration ($r=0$: `7.596` < 95% CV `15.494`). Simple rolling Z-score mean reversion fails out-of-sample (Net Sharpe `-0.46`).
- **Factor Structure:** PCA on daily yield changes captures **99.45%** of total variance across the top three factors: **Level (86.48%)**, **Slope (11.14%)**, and **Curvature (1.83%)**.
- **Regime-Dependent Alpha:** Regime attribution on the static Ridge baseline shows that **>100% of total net PnL** came from HMM-identified **High-Vol macro regimes** (32.6% of days: `+310.5 bps`, Net Sharpe **`0.92`**), while **Low-Vol regimes** bled fees (67.4% of days: `-41.7 bps`, Net Sharpe **`-0.10`**).
- **Iterative Strategy Design:** Hard-splitting training samples by HMM state (V1) degraded performance due to regime whipsaw and small-sample overfitting. Switching to smoothed volatility features with soft HMM posterior scaling lowered turnover and drawdowns, and **V3 (Opportunity-Aware HMM)** achieved the highest Net Sharpe (`0.37`), lowest max drawdown (`-60.5 bps`), and lowest annualized turnover (`5.8x`).

## Data & Methodology

- **Source:** FRED API (`DGS2`, `DGS5`, `DGS10`, `DGS30`, `T10YIE`, `DFF`), filtered strictly to Treasury trading days (`2005-01-03` to `2026-12-22`, 5,497 observations).
- **Statistical Diagnostics:**
  - ADF p-values — `y2`: level `0.7805`, 1st diff `5.99e-21`; `y10`: level `0.5659`, 1st diff `~0.00`
  - Johansen Trace Stat (`r=0`, `r<=1`): `[7.596, 0.507]` vs. 95% critical values `[15.494, 3.842]`
- **Backtest Engine (Anti-Leakage):**
  - 2-year rolling walk-forward window (`train_window = 504`), rebalanced every 5 trading days (`horizon = 5`).
  - Training strictly ends at `i - horizon` so all 5-day forward labels are realized before model fitting.
  - Signals execute at `t+1` (`shift(1)`). DV01-neutral PnL measured in bps with `0.5 bps` one-way transaction cost.

## Out-of-Sample Performance (Cost = 0.5 bps One-Way)

| Strategy | Gross Ann (bps) | Net Ann (bps) | Net Vol (bps) | Gross Sharpe | Net Sharpe | Max DD (bps) | Win Rate | Ann Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline A: Z-Score MR | -18.1 | -21.1 | 45.8 | -0.39 | -0.46 | -448.1 | 47.3% | 6.0x |
| Baseline B: Static Ridge | 23.0 | 13.6 | 38.5 | 0.60 | 0.35 | -110.5 | 48.7% | 18.9x |
| V1: Hard-Split HMM + Ridge | 15.6 | 3.4 | 43.4 | 0.36 | 0.08 | -199.6 | 47.9% | 24.4x |
| V2: Defensive HMM (Damp High-Vol) | 6.3 | 2.8 | 22.3 | 0.28 | 0.13 | -67.2 | 49.0% | 7.0x |
| V3: Opportunity-Aware HMM (Damp Low-Vol)* | 11.9 | 9.0 | 24.1 | 0.49 | **0.37** | **-60.5** | **49.1%** | **5.8x** |

*\*Note: V3 is an exploratory post-hoc test motivated by the regime attribution findings; live deployment would require estimating regime weights dynamically inside the rolling training window.*

## Baseline B Attribution by HMM Regime

| Regime | Days | Share of Time | Total Net PnL (bps) | Ann Net Ret (bps) | Ann Vol (bps) | Net Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Low-Vol Regime ($P < 0.5$) | 3,363 | 67.4% | -41.7 | -3.1 | 29.8 | -0.10 |
| High-Vol Regime ($P \ge 0.5$) | 1,630 | 32.6% | +310.5 | +48.0 | 52.0 | **0.92** |
| Full OOS Sample | 4,993 | 100.0% | +268.8 | +13.6 | 38.5 | 0.35 |

## Transaction Cost Sensitivity (Net Sharpe)

| One-Way Cost (bps) | Baseline A | Baseline B | V1: Hard-Split HMM | V2: Defensive HMM |
| :---: | :---: | :---: | :---: | :---: |
| 0.00 | -0.39 | 0.60 | 0.36 | 0.28 |
| 0.25 | -0.43 | 0.47 | 0.22 | 0.20 |
| 0.50 | -0.46 | 0.35 | 0.08 | 0.13 |
| 1.00 | -0.53 | 0.11 | -0.20 | -0.03 |
| 1.50 | -0.59 | -0.14 | -0.48 | -0.19 |
| 2.00 | -0.66 | -0.38 | -0.75 | -0.34 |

## How to Run

1. Open `treasury_regime_rv.ipynb` in Google Colab.
2. Add your `FRED_API_KEY` via **Colab Secrets** (left sidebar key icon).
3. Run all cells sequentially.

## Key Packages

`numpy` · `pandas` · `matplotlib` · `scikit-learn` · `statsmodels` · `hmmlearn` · `fredapi`
