# Model Card: Consumer Cash Loan PD Scorecard & Risk Engine

Governance summary structured around **SR 11-7 (Model Risk Management)** and **IFRS 9 / CECL** conventions.

## 1. Model Overview & Intended Use
- **Model Name:** Monotonic WoE Logistic PD Scorecard (Champion)
- **Scope:** Unsecured consumer cash loan underwriting (`278,220` applications from Home Credit `application_train.csv`, `55,644` holdout test borrowers).
- **Target Definition:** Binary default flag (`TARGET = 1`, 8.35% base rate).
- **Intended Use:** Rank-order borrower default risk, produce calibrated PD estimates for Expected Loss (`EL = PD * LGD * EAD`), generate additive credit scores (`base=600, PDO=20, base_odds=20:1`), and drive cutoff and Risk-Based Pricing policy simulations.
- **Out of Scope:** Live regulatory capital reporting without out-of-time (OOT) validation and empirically estimated offer-acceptance curves.

## 2. Architecture & Champion vs. Challenger
- **Champion (`src/scorecard.py`):** Quantile monotonic Weight of Evidence (WoE) binning, Information Value filtering (`IV >= 0.02`), VIF multicollinearity pruning (`VIF <= 5.0`), iterative sign-reversal pruning (`coef < 0` on WoE), and L2 Logistic Regression. Chosen as Champion for full additivity, monotonic risk ordering, and regulatory explainability.
- **Challenger (`src/validation.py`):** `HistGradientBoostingClassifier` trained on the same train/test split using raw numeric and categorical features with native missing-value handling.
- **Policy Comparison (`compute_swap_set`):** Evaluates Champion vs. Challenger at a matched approval rate (default 80%) via a 2x2 Swap-Set matrix (`Keep-Keep`, `Swap-In`, `Swap-Out`, `Reject-Reject`) to quantify incremental default reduction and net profit before justifying a move away from an additive scorecard.

## 3. Data & Point-in-Time Leakage Audit
- **Scoring Feature Query (`sql/04_scoring_features.sql`):** Joins `raw_app_train` (`SK_ID_CURR`) with prior closed-end loan summaries (`stg_loans`) and monthly tape history (`mart_loan_tape`).
- **Leakage Controls:**
  - WoE bin edges, VIF selection, sign-reversal pruning, and risk decile cutoffs are fitted strictly on the 80% training split and applied out-of-sample to the 20% test split.
  - `DAYS_EMPLOYED = 365243` (Home Credit sentinel for pensioners/unemployed) is mapped to `NULL` and isolated in a dedicated `Missing` WoE bin.
  - `mart_loan_tape` separates pre-default vs. post-default installment cash flows (`DAYS_ENTRY_PAYMENT <= default_month_bal * 30`) so post-default recoveries do not leak into EAD.
- **Known Point-in-Time Caveat:** Home Credit `previous_application.csv` and `POS_CASH_balance.csv` represent history prior to the current application (`MONTHS_BALANCE <= -1`), so no post-origination target leakage occurs from `raw_app_train`. However, prior loans still active at `MONTHS_BALANCE = -1` have right-censored final outcomes, which is why `mart_vintage` and `mart_roll_rates` explicitly censor boundary months.

## 4. Validation, IFRS 9 Staging & Stress Testing
- **Discrimination & Calibration (`src/scorecard.py`, `src/validation.py`):** Tracks ROC-AUC, Gini, KS, Brier score, calibration intercept/slope, and bootstrapped 95% confidence intervals (`bootstrap_metric_cis`).
- **IFRS 9 / CECL Multi-Period PD (`src/stress_testing.py`):** Converts `mart_roll_rates` into an 8x8 absorbing Markov transition matrix $P$ and projects cumulative default probabilities via $P^{12}$ (Stage 1: 12-month ECL for `Current` and `DPD 1-30`) and $P^T$ (Stage 2: Lifetime ECL when `DPD >= 31` triggers SICR).
- **Macro Stress Testing (`run_macro_stress_test`):** Evaluates Base, Adverse (`1.35x PD, +500 bps LGD, +300 bps CoF`), and Severely Adverse (`1.75x PD, +1000 bps LGD, +600 bps CoF`) shocks on portfolio volume, EL rate, and expected net profit.

## 5. Limitations & Ongoing Monitoring Triggers
| Limitation | Mitigation in Engine |
| :--- | :--- |
| No origination timestamps in `application_train.csv` | Stratified 80/20 holdout used; OOT validation required before production deployment. |
| Small empirical EAD/LGD default sample (`n = 196` cash loans) | Prudentially bounded to `[50%, 90%]` EAD and `[55%, 85%]` LGD (`src/config.py`). |
| Stylized pricing elasticity & adverse selection | Exposed as explicit stress sliders; not empirically fitted to offer-acceptance logs. |

**Production Monitoring Thresholds (`src/validation.py`):**
- **Score PSI:** `< 0.10` Stable, `0.10 - 0.25` Watch, `>= 0.25` Drift (trigger recalibration).
- **Feature CSI:** `>= 0.20` on any top-5 IV feature triggers feature pipeline audit.
- **Calibration Slope:** Outside `[0.85, 1.15]` on recent mature vintages triggers intercept/slope recalibration.
