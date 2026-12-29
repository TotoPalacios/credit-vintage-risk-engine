from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data/processed/credit_risk.duckdb"
SCORECARD_ARTIFACT_PATH = PROJECT_ROOT / "data/processed/scorecard_artifact.json"
RAW_DIR = PROJECT_ROOT / "data/raw"

# default unit economics & pricing assumptions
DEFAULT_COST_OF_FUNDS = 0.08
DEFAULT_OPEX_RATE = 0.03
DEFAULT_MARKET_APR = 0.32
DEFAULT_TARGET_MARGIN = 0.08

# share of scheduled lifetime interest collected on defaulted loans before default
DEFAULT_INTEREST_SURVIVAL_SHARE = 0.35

# empirical risk parameter guardrails
EAD_FACTOR_BOUNDS = (0.50, 0.90)
LGD_BOUNDS = (0.55, 0.85)
FALLBACK_EAD_FACTOR = 0.70
FALLBACK_LGD = 0.75

# scorecard defaults
DEFAULT_MIN_IV = 0.02
DEFAULT_MIN_SCORE_CUTOFF = 560

# risk-based pricing & elasticity assumptions
DEFAULT_MAX_APR_CAP = 0.55
DEFAULT_PRICE_ELASTICITY = 4.0
DEFAULT_MIN_TAKE_UP = 0.15
DEFAULT_ADVERSE_SELECTION_FACTOR = 1.5