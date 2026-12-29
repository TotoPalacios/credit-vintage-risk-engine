# Credit Vintage Risk & Unit Economics Engine

An end-to-end consumer credit risk warehouse, monotonic WoE logistic scorecard, and risk-based pricing simulator built on the Home Credit dataset.

> **Interactive Overview:** [https://totopalacios.github.io/credit-vintage-risk-engine/](https://totopalacios.github.io/credit-vintage-risk-engine/)
>
> Inspect the verified Home Credit warehouse (`9.59M` monthly snapshots across `896,019` closed-end loans) directly in your browser without cloning or downloading Kaggle CSVs: explore right-censored vintage curves by APR tier, toggle between the 8-state attrition-aware Cash Loans roll-rate matrix and the 8.69M-transition full portfolio matrix, review out-of-sample scorecard calibration (`55,644` holdout borrowers), stress-test Flat vs. Risk-Based Pricing unit economics live, and audit all 10 SQL scripts and 6 pytest invariants. Data is exported reproducibly via `scripts/export_showcase_data.py`.

Most portfolio credit models stop at predicting whether a borrower defaults. In real lending, profitability depends on timing and unit economics: when a loan goes bad, how much principal is still unpaid at that moment, and whether the interest rate covers expected losses, funding costs, and operating expenses. This project connects the entire workflow, from raw installment logs in SQL to an interactive policy simulator.

## What It Does

1. **Monthly Loan Tape & Vintage Marts (`sql/`)**
   Reconstructs `9.59 million` monthly snapshots across `896,019` closed-end loans from origination up to Month on Book (MOB) 36. Tracks point-in-time delinquency buckets, right-censored vintage default and net loss curves, and attrition-aware month-over-month Markov transition matrices (including explicit `Paid Off`, `Write-Off Exit`, `Attrited Exit`, and 90+ DPD cure states).

2. **Monotonic WoE Credit Scorecard (`src/scorecard.py`)**
   Trains an explainable Logistic Regression scorecard on `278,220` cash loan applications using monotonic Weight of Evidence (WoE) binning, Information Value (IV) filtering (`IV >= 0.02`), multicollinearity pruning (`VIF <= 5.0`), and sign-reversal checks. Converts calibrated default probabilities into an additive banking points table and standard credit score scale.

3. **Expected Loss & Policy Simulator (`src/economics.py`, `src/risk_metrics.py`, `src/simulator.py`, `app.py`)**
   Estimates empirical Exposure at Default (EAD) using French amortization present value and Loss Given Default (LGD) from pre- vs. post-default installment cash flows. Computes survival-adjusted expected interest income, exact breakeven APR, credit-limit haircuts for borderline scores, and risk-based pricing with APR caps, take-up elasticity, and adverse selection.

4. **Model Validation, IFRS 9 Staging & Stress Testing (`src/validation.py`, `src/stress_testing.py`, `docs/MODEL_CARD.md`)**
   Benchmarks the monotonic WoE Champion against a `HistGradientBoostingClassifier` Challenger using matched-approval 2x2 Swap-Set analysis, PSI/CSI drift checks, and bootstrapped 95% CIs. Projects 12-month (Stage 1) and lifetime (Stage 2) IFRS 9 PDs via Markov $P^T$ matrix powers and runs Base, Adverse, and Severely Adverse macro shocks, documented in an SR 11-7 style [Model Card](docs/MODEL_CARD.md).

5. **Real-Time Underwriting API (`src/api.py`, `Dockerfile`)**
   Serializes the fitted WoE binning spec and logistic weights to plain JSON (`data/processed/scorecard_artifact.json`) and serves `POST /v1/underwrite` via FastAPI, returning PD, credit score, approval/haircut decision, offered APR, expected net profit, and top adverse-action reason codes.

## Key Findings

- **Out-of-sample scorecard calibration:** Evaluated on the 20% holdout test split (`55,644` borrowers), the scorecard achieves strong calibration (**Brier score: 0.0707**, **Calibration slope: 1.0314**, **Calibration intercept: 0.0625**). Realized default rates increase monotonically from **1.64%** in Decile 1 to **26.16%** in Decile 10, closely tracking predicted PDs (**1.51%** to **25.80%**).
- **Unit economics across risk tiers:** Under prudentially bounded **50.0% EAD** and **85.0% LGD** assumptions, average loan size shrinks from `$761.7k` in D1 to `$518.7k` in D10 while average expected loss per loan jumps more than 11x (from `$4,855` to `$56,329`), pushing breakeven APR from **11.7%** in D1 to **25.7%** in D10 (at 8% cost of funds and 3% operating expenses).
- **The 30-day collections cliff:** Early delinquency (`DPD 1-30`) exhibits high self-cure rates, whereas once a loan rolls into `DPD 31-60`, transition probability into `DPD 61-90` and `90+ DPD` default escalates sharply.

## Methodology, Assumptions & Dataset Limitations

- **Currency units:** All monetary figures (`$`) reflect Home Credit's anonymized native currency units rather than USD.
- **Historical EAD & LGD calibration sample:** Only `n = 196` defaulted cash loans exist in the historical installment calibration sample. Raw empirical estimates (`EAD: 32.16%`, `LGD: 85.23%`) are prudentially bounded to `50.0%` EAD and `85.0%` LGD and applied uniformly across risk deciles.
- **No Out-of-Time (OOT) split:** `application_train.csv` does not include origination timestamps, so scorecard validation uses a stratified 80/20 train/test split rather than an OOT holdout.
- **Stylized pricing friction parameters:** Price elasticity (`beta`) and adverse selection (`alpha`) in the risk-based pricing simulator are scenario parameters rather than empirically estimated coefficients, as Home Credit does not provide offer-acceptance logs.

## Tech Stack

- **DuckDB:** Local analytical SQL warehouse (`data/processed/credit_risk.duckdb`) processing 25M+ raw rows in seconds.
- **Python (Pandas, NumPy, Scikit-Learn, Pytest):** Monotonic WoE/IV binning, logistic scorecard calibration, empirical LGD/EAD estimation, unit-economics engine, and automated financial invariant tests.
- **Streamlit & Plotly:** Interactive dark-mode dashboard with live controls for score cutoffs, flat vs. risk-based APR strategies, cost of funds, and operating expenses.

## Dashboard Views

### 1. Vintage & Roll-Rate Dynamics
Right-censored cumulative `30+ DPD` and `90+ Default` curves by APR tier alongside an attrition-aware monthly Markov delinquency transition matrix.

![Credit Vintage and Roll-Rate Analysis](assets/01-credit-vintage-roll-rate-analysis.png)

### 2. Scorecard & Calibration
Out-of-sample predicted PD vs. realized default rate across risk deciles and score distributions separating good vs. defaulted borrowers.

![Credit Scorecard Calibration](assets/02-credit-scorecard-calibration.png)

### 3. Unit Economics & Cutoff Simulator
Real-time portfolio approval rate, expected loss, net profit, and decile-level breakeven APR under active underwriting and pricing settings.

![Credit Unit Economics and Cutoff Simulator](assets/03-credit-unit-economics-cutoff-simulator.png)

## Project Structure

```text
credit-vintage-risk-engine/
├── .github/workflows/
│   ├── ci.yml                    # GitHub Actions CI running ruff, pytest (synthetic warehouse), and snapshot checks
│   └── pages.yml                 # GitHub Actions workflow deploying docs/ to GitHub Pages
├── Dockerfile                    # Container image serving the FastAPI underwriting endpoint
├── app.py                        # Streamlit interactive risk & pricing dashboard
├── pyproject.toml                # Package configuration and editable install metadata
├── requirements.txt              # Direct Python dependencies
├── docs/                         # Static GitHub Pages showcase + SR 11-7 governance docs
│   ├── MODEL_CARD.md             # SR 11-7 model card, leakage audit, and monitoring triggers
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   ├── assets/                   # Copied dashboard captures for self-contained Pages deployment
│   └── data/showcase_snapshot.json
├── scripts/
│   ├── export_showcase_data.py   # Reproducible showcase snapshot exporter (DuckDB or repo artifacts)
│   └── validate_showcase_snapshot.py # Schema and invariant validator for showcase_snapshot.json
├── assets/
│   ├── 01-credit-vintage-roll-rate-analysis.png
│   ├── 02-credit-scorecard-calibration.png
│   └── 03-credit-unit-economics-cutoff-simulator.png
├── .streamlit/
│   └── config.toml               # Dark theme and brand accent configuration
├── sql/
│   ├── 01_staging.sql            # Clean loans, installment logs, and implied APRs
│   ├── 02_loan_tape.sql          # Monthly loan tape (9.59M borrower-MOB snapshots)
│   ├── 03_risk_marts.sql         # Right-censored vintage curves and roll-rate matrices
│   ├── 04_scoring_features.sql   # Origination + behavioral feature table for scoring
│   └── 05_..10_*.sql             # Calibration, decile economics, and dashboard serving queries
├── src/
│   ├── __init__.py
│   ├── config.py                 # Centralized financial and modeling parameters
│   ├── db.py                     # DuckDB connection, CSV ingestion, and SQL runner
│   ├── economics.py              # Single source of truth for unit economics & breakeven APR
│   ├── scorecard.py              # Monotonic WoE scorecard, JSON artifact export, and reason codes
│   ├── risk_metrics.py           # Empirical EAD/LGD, Expected Loss, and decile economics
│   ├── simulator.py              # Policy simulation, limit haircuts, RBP elasticity, and cutoff solver
│   ├── validation.py             # PSI/CSI drift, bootstrapped CIs, HGB challenger, and Swap-Set
│   ├── stress_testing.py         # IFRS 9 Markov P^T staging and CCAR-style macro stress tests
│   ├── api.py                    # FastAPI real-time /v1/underwrite endpoint
│   └── run_pipeline.py           # Single-command end-to-end pipeline entrypoint
├── tests/
│   └── test_credit_risk.py       # Financial, statistical, API, and synthetic end-to-end SQL invariants
├── notebooks/
│   └── 01_eda_validation.ipynb   # Exploratory analysis and data sanity checks
└── data/
    ├── raw/                      # Home Credit CSV files (gitignored)
    └── processed/                # Generated DuckDB warehouse & JSON scorecard artifact (gitignored)
```

## Setup & How to Run

1. **Clone the repository and activate a virtual environment:**
   ```bash
   git clone https://github.com/TotoPalacios/credit-vintage-risk-engine.git
   cd credit-vintage-risk-engine
   python -m venv .venv
   # Linux/macOS:
   source .venv/bin/activate
   # Windows:
   .venv\Scripts\activate
   ```

2. **Install dependencies and package:**
   ```bash
   pip install -r requirements.txt
   pip install -e ".[dev,api]"
   ```

3. **Download the dataset (optional for tests, required for full 9.59M-row rebuild):**
   Download the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data) files (`application_train.csv`, `previous_application.csv`, `installments_payments.csv`, and `POS_CASH_balance.csv`) and place them in `data/raw/`.

4. **Run the full pipeline:**
   ```bash
   python -m src.run_pipeline
   ```
   *(Pass `--rebuild` to force a full reload from the raw CSV files.)*

5. **Run automated tests (works without Kaggle CSVs via synthetic warehouse fixture):**
   ```bash
   pytest -v
   ```

6. **Launch the dashboard or underwriting API:**
   ```bash
   streamlit run app.py
   # or serve real-time underwriting decisions:
   uvicorn src.api:app --reload
   ```