# Credit Vintage Risk & Unit Economics Engine



An end-to-end consumer credit risk warehouse, monotonic WoE logistic scorecard, and risk-based pricing simulator built on the Home Credit dataset.



Most portfolio credit models stop at predicting whether a borrower defaults. In real lending, profitability depends on timing and unit economics: when a loan goes bad, how much principal is still unpaid at that moment, and whether the interest rate covers expected losses, funding costs, and operating expenses. This project connects the entire workflow—from raw installment logs in SQL to an interactive policy simulator.



## What It Does



1. **Monthly Loan Tape & Vintage Marts (`sql/`)**

   Reconstructs `9.59 million` monthly snapshots across `896,019` closed-end loans from origination up to Month on Book (MOB) 36. Tracks point-in-time delinquency buckets, right-censored vintage default and net loss curves, and attrition-aware month-over-month Markov transition matrices (including explicit `Paid Off`, `Write-Off Exit`, `Attrited Exit`, and 90+ DPD cure states).



2. **Monotonic WoE Credit Scorecard (`src/scorecard.py`)**

   Trains an explainable Logistic Regression scorecard on `278,220` cash loan applications using monotonic Weight of Evidence (WoE) binning, Information Value (IV) filtering (`IV >= 0.02`), multicollinearity pruning (`VIF <= 5.0`), and sign-reversal checks. Converts calibrated default probabilities into an additive banking points table and standard credit score scale.



3. **Expected Loss & Policy Simulator (`src/economics.py`, `src/risk_metrics.py`, `src/simulator.py`, `app.py`)**

   Estimates empirical Exposure at Default (EAD) using French amortization present value and Loss Given Default (LGD) from pre- vs. post-default installment cash flows. Computes survival-adjusted expected interest income, exact breakeven APR, and risk-based pricing with APR caps, take-up elasticity, and adverse selection.



## Key Findings



- **Out-of-sample scorecard calibration:** Evaluated on the 20% holdout test split (`55,644` borrowers), the scorecard achieves strong calibration (**Brier score: 0.0712**, **Calibration slope: 0.9898**, **Calibration intercept: -0.0208**). Realized default rates increase monotonically from **1.55%** in Decile 1 to **25.77%** in Decile 10, closely tracking predicted PDs (**1.51%** to **25.90%**).

- **Unit economics across risk tiers:** Under prudentially bounded **50.0% EAD** and **85.0% LGD** assumptions, average loan size shrinks from `$755.8k` in D1 to `$506.8k` in D10 while average expected loss per loan jumps >11x (from `$4,786` to `$55,315`), pushing breakeven APR from **11.7%** in D1 to **25.9%** in D10 (at 8% cost of funds and 3% operating expenses).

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

├── app.py                        # Streamlit interactive risk & pricing dashboard

├── pyproject.toml                # Package configuration and editable install metadata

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

│   ├── config.py                 # Centralized financial and modeling parameters

│   ├── db.py                     # DuckDB connection, CSV ingestion, and SQL runner

│   ├── economics.py              # Single source of truth for unit economics & breakeven APR

│   ├── scorecard.py              # Train/test split, monotonic WoE/IV binning, and PD scorecard

│   ├── risk_metrics.py           # Empirical EAD/LGD, Expected Loss, and decile economics

│   ├── simulator.py              # Policy simulation, RBP elasticity, and cutoff solver

│   └── run_pipeline.py           # Single-command end-to-end pipeline entrypoint

├── tests/

│   └── test_credit_risk.py       # Automated financial, statistical, and SQL mart invariants

├── notebooks/

│   └── 01_eda_validation.ipynb   # Exploratory analysis and data sanity checks

└── data/

    ├── raw/                      # Home Credit CSV files (gitignored)

    └── processed/                # Generated DuckDB warehouse (gitignored)

```



## Setup & How to Run



1. **Clone the repository and activate a virtual environment:**

   ```bash

   git clone https://github.com/TotoPalacios/credit-vintage-risk-engine.git

   cd credit-vintage-risk-engine

   python -m venv .venv

   .venv\Scripts\activate

   ```



2. **Install dependencies and package:**

   ```bash

   pip install -r requirements.txt

   pip install -e .

   ```



3. **Download the dataset:**

   Download the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data) files (`application_train.csv`, `previous_application.csv`, `installments_payments.csv`, and `POS_CASH_balance.csv`) and place them in `data/raw/`.



4. **Run the full pipeline:**

   ```bash

   python -m src.run_pipeline

   ```

   *(Pass `--rebuild` to force a full reload from the raw CSV files.)*



5. **Run automated tests:**

   ```bash

   pytest -v

   ```



6. **Launch the dashboard:**

   ```bash

   streamlit run app.py

   ```