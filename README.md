# Credit Vintage Risk & Pricing Engine

An end-to-end consumer credit risk warehouse, scorecard, and pricing simulator built on the Home Credit dataset.

Most portfolio credit models stop at predicting whether a borrower defaults. In real lending, profitability depends on timing and unit economics: when a loan goes bad, how much principal is still unpaid at that moment, and whether the interest rate covers expected losses plus funding costs. I built this project to connect the entire workflow - from raw installment logs in SQL to an interactive policy simulator.

## What It Does

1. **Monthly Loan Tape & Vintage Marts (`sql/`)**
   Reconstructs `9.59 million` monthly snapshots across `896,019` closed-end loans from origination up to Month on Book (MOB) 36. Tracks point-in-time delinquency buckets, right-censored vintage loss curves, and month-over-month Markov transition matrices.

2. **WoE Credit Scorecard (`src/scorecard.py`)**
   Trains an explainable Logistic Regression model on `278,220` cash loan applications using Weight of Evidence (WoE) binning and Information Value (IV) filtering (`IV >= 0.02`). Converts default probabilities into a standard banking score scale (600 base score, 20 points to double odds) and saves feature metadata to DuckDB.

3. **Expected Loss & Policy Simulator (`src/risk_metrics.py`, `src/simulator.py`, `app.py`)**
   Measures empirical Exposure at Default (EAD) and Loss Given Default (LGD) from historical defaulted loans, calculates `EL = PD x LGD x EAD` per borrower, solves for profit-maximizing approval cutoffs (`find_optimal_cutoff`), and powers an interactive Streamlit dashboard.

## Key Findings

- **The 30-day collections cliff:** In early delinquency (`DPD 1-30`), `46.5%` of loans self-cure back to Current the following month (`55.6%` including early payoffs) and only `4.1%` roll into `DPD 31-60`. Once a borrower misses a second payment (`DPD 31-60`), `62.0%` roll into `DPD 61-90`, and `89.9%` of those end up in `90+ DPD` default.
- **Out-of-sample scorecard performance:** Using 13 selected features (led by external bureau scores, borrower age, employment tenure, credit-to-goods ratio, and prior average APR), the model achieves **0.7395 ROC-AUC**, **0.4791 Gini**, and **0.3565 KS** on the 20% test split (`55,644` borrowers). Realized default rates scale from **1.70%** in Decile 1 (`625-680` score) to **26.04%** in Decile 10 (`495-558` score).
- **Unit economics across risk tiers:** Defaulted cash loans show an empirical **LGD of 82.66%** (around `17.3%` recovered after crossing 90+ DPD) and a bounded **EAD factor of 50.0%**. Although average loan size shrinks from `$816.3k` in D1 to `$505.1k` in D10, average expected loss per loan jumps nearly 11x (from `$4,906` to `$53,308`), pushing the breakeven APR from **11.5%** in D1 to **20.6%** in D10 (at 8% cost of funds and 3% operating expenses).
- **Cutoff sensitivity under funding stress:** At `32%` flat APR and `8%` cost of funds, a `560` score cutoff approves `88.8%` of test applications (`$11,269.48M` expected net profit). If funding costs spike to `22%`, `find_optimal_cutoff` automatically raises the threshold to `544` to protect portfolio profitability (`$3,328.24M`).

## Tech Stack

- **DuckDB:** Local analytical SQL warehouse (`data/processed/credit_risk.duckdb`) that processes millions of installment and monthly balance rows in seconds.
- **Python (Pandas, NumPy, Scikit-Learn):** WoE/IV feature binning, logistic scorecard calibration, empirical LGD/EAD estimation, amortization math, and cutoff optimization.
- **Streamlit & Plotly:** Dark-mode interactive dashboard with live sliders for score cutoffs, flat vs. risk-based APR strategies, cost of funds, and operating expenses.

## Dashboard Views

### 1. Vintage & Roll-Rate Dynamics
Right-censored cumulative `30+ DPD` and `90+ Default` curves by APR tier alongside a monthly Markov delinquency transition matrix.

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
├── app.py                        # Streamlit interactive risk & pricing dashboard
├── requirements.txt              # Direct Python dependencies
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
│   └── 04_scoring_features.sql   # Origination + behavioral feature table for scoring
├── src/
│   ├── __init__.py
│   ├── db.py                     # DuckDB connection, CSV ingestion, and SQL runner
│   ├── scorecard.py              # Train/test split, WoE/IV binning, and PD scorecard
│   ├── risk_metrics.py           # Empirical EAD/LGD, Expected Loss, and breakeven APR
│   ├── simulator.py              # Policy simulation and profit-maximizing cutoff solver
│   └── run_pipeline.py           # Single-command end-to-end pipeline entrypoint
├── notebooks/
│   └── 01_eda_validation.ipynb   # Exploratory analysis and data sanity checks
└── data/
    ├── raw/                      # Home Credit CSV files (gitignored)
    └── processed/                # Generated DuckDB warehouse (gitignored)
```

## Setup & How to Run

1. **Clone the repository and activate a virtual environment:**
   ```bash
   git clone [https://github.com/TotoPalacios/credit-vintage-risk-engine.git](https://github.com/TotoPalacios/credit-vintage-risk-engine.git)
   cd credit-vintage-risk-engine
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset:**
   Download the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data) files (`application_train.csv`, `previous_application.csv`, `installments_payments.csv`, and `POS_CASH_balance.csv`) and place them in `data/raw/`.

4. **Run the full pipeline:**
   ```bash
   python -m src.run_pipeline
   ```
   *(Pass `--rebuild` if you want to force a full reload from the raw CSV files.)*

5. **Launch the dashboard:**
   ```bash
   streamlit run app.py
   ```
