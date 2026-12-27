"""Data loading and validation layer for the Stock Volatility Forecasting dashboard.

All paths are resolved relative to the repository root derived from this module's
location so the dashboard runs portably across machines.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

DASHBOARD_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = DASHBOARD_DIR.parent
DATA_DIR = DASHBOARD_DIR / "data"
FIGURES_DIR = REPO_ROOT / "results" / "final_figures"

TICKERS: Tuple[str, ...] = (
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "TCS.NS",
)

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "GARCH": "GARCH(1,1)",
    "HV30": "HV-30",
    "HV5": "HV-5",
    "GRU": "GRU",
    "LSTM": "LSTM",
    "TRANSFORMER": "Transformer",
}

PREDICTION_REQUIRED_COLUMNS: Tuple[str, ...] = (
    "Date",
    "Ticker",
    "Target_Actual_Vol_5d",
    "Target_Actual_RV_5d",
    "Pred_LSTM_Vol_5d",
    "Pred_LSTM_RV_5d",
    "Pred_GRU_Vol_5d",
    "Pred_GRU_RV_5d",
    "Pred_TRANSFORMER_Vol_5d",
    "Pred_TRANSFORMER_RV_5d",
    "Pred_HV30_Vol_5d",
    "Pred_HV30_RV_5d",
    "Pred_HV5_Vol_5d",
    "Pred_HV5_RV_5d",
    "Pred_GARCH_Vol_5d",
    "Pred_GARCH_RV_5d",
)

EVAL_BY_STOCK_COLUMNS: Tuple[str, ...] = (
    "Ticker",
    "Model",
    "Vol_MAE",
    "Vol_RMSE",
    "RV_MAE",
    "RV_RMSE",
    "QLIKE",
    "Correlation",
    "Variability_Ratio",
    "Bias",
    "Pred_RV_Identity_Error",
    "QLIKE_Rank",
)

AGGREGATE_EVAL_COLUMNS: Tuple[str, ...] = (
    "Model",
    "Vol_MAE",
    "Vol_RMSE",
    "RV_MAE",
    "RV_RMSE",
    "QLIKE",
    "Correlation",
    "Variability_Ratio",
    "Bias",
    "QLIKE_Rank",
)

NORM_QLIKE_BY_STOCK_COLUMNS: Tuple[str, ...] = (
    "Ticker",
    "Model",
    "Normalized_QLIKE",
)

NORM_QLIKE_AGG_COLUMNS: Tuple[str, ...] = (
    "Model",
    "Normalized_QLIKE",
)

TARGET_AUDIT_COLUMNS: Tuple[str, ...] = (
    "Ticker",
    "Actual_RV_Identity_Error",
)

FINAL_FIGURE_FILES: Dict[str, str] = {
    "aggregate_qlike": "aggregate_qlike.png",
    "forecast_comparison": "forecast_comparison.png",
    "forecast_variability": "forecast_variability.png",
}


class DashboardDataError(RuntimeError):
    """Raised when required dashboard data files are missing or fail validation."""


@dataclass(frozen=True)
class DashboardDataset:
    """Validated bundle of all CSV datasets used by the dashboard."""

    predictions: Dict[str, pd.DataFrame]
    eval_by_stock: pd.DataFrame
    eval_aggregate: pd.DataFrame
    normalized_qlike_by_stock: pd.DataFrame
    normalized_qlike_aggregate: pd.DataFrame
    target_identity_audit: pd.DataFrame
    figure_paths: Dict[str, Path]


def _read_and_validate_csv(
    path: Path,
    required_columns: Tuple[str, ...],
    numeric_columns: Tuple[str, ...] = (),
    date_column: str | None = None,
) -> pd.DataFrame:
    """Read a CSV file and enforce schema, date parsing, and numeric validation."""
    if not path.exists():
        raise DashboardDataError(f"Required data file not found: {path.relative_to(REPO_ROOT)}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise DashboardDataError(f"Failed to read {path.name}: {exc}") from exc

    if df.empty:
        raise DashboardDataError(f"Data file is empty: {path.name}")

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise DashboardDataError(
            f"Missing required column(s) in {path.name}: {', '.join(missing)}"
        )

    if date_column is not None:
        parsed_dates = pd.to_datetime(df[date_column], errors="coerce")
        if parsed_dates.isna().any():
            raise DashboardDataError(
                f"Invalid date value(s) detected in column '{date_column}' of {path.name}."
            )
        df[date_column] = parsed_dates
        df = df.sort_values(date_column).reset_index(drop=True)

    for col in numeric_columns:
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.isna().any():
            raise DashboardDataError(
                f"Non-numeric or missing value(s) detected in column '{col}' of {path.name}."
            )
        df[col] = coerced

    return df


def load_dashboard_data(
    data_dir: Path = DATA_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> DashboardDataset:
    """Load and validate all 10 dashboard CSV datasets and locate final figures."""
    if not data_dir.exists():
        raise DashboardDataError(f"Dashboard data directory not found: {data_dir}")

    predictions: Dict[str, pd.DataFrame] = {}
    pred_numeric_cols = tuple(
        c for c in PREDICTION_REQUIRED_COLUMNS if c not in ("Date", "Ticker")
    )
    for ticker in TICKERS:
        path = data_dir / f"{ticker}_predictions.csv"
        df = _read_and_validate_csv(
            path=path,
            required_columns=PREDICTION_REQUIRED_COLUMNS,
            numeric_columns=pred_numeric_cols,
            date_column="Date",
        )
        predictions[ticker] = df

    eval_by_stock = _read_and_validate_csv(
        path=data_dir / "model_evaluation_by_stock.csv",
        required_columns=EVAL_BY_STOCK_COLUMNS,
        numeric_columns=tuple(
            c for c in EVAL_BY_STOCK_COLUMNS if c not in ("Ticker", "Model")
        ),
    )

    eval_aggregate = _read_and_validate_csv(
        path=data_dir / "aggregate_model_comparison.csv",
        required_columns=AGGREGATE_EVAL_COLUMNS,
        numeric_columns=tuple(c for c in AGGREGATE_EVAL_COLUMNS if c != "Model"),
    )

    normalized_qlike_by_stock = _read_and_validate_csv(
        path=data_dir / "normalized_qlike_by_stock.csv",
        required_columns=NORM_QLIKE_BY_STOCK_COLUMNS,
        numeric_columns=("Normalized_QLIKE",),
    )

    normalized_qlike_aggregate = _read_and_validate_csv(
        path=data_dir / "normalized_qlike_aggregate.csv",
        required_columns=NORM_QLIKE_AGG_COLUMNS,
        numeric_columns=("Normalized_QLIKE",),
    )

    target_identity_audit = _read_and_validate_csv(
        path=data_dir / "target_identity_audit.csv",
        required_columns=TARGET_AUDIT_COLUMNS,
        numeric_columns=("Actual_RV_Identity_Error",),
    )

    figure_paths: Dict[str, Path] = {}
    for key, filename in FINAL_FIGURE_FILES.items():
        fig_path = figures_dir / filename
        if fig_path.exists():
            figure_paths[key] = fig_path

    return DashboardDataset(
        predictions=predictions,
        eval_by_stock=eval_by_stock,
        eval_aggregate=eval_aggregate,
        normalized_qlike_by_stock=normalized_qlike_by_stock,
        normalized_qlike_aggregate=normalized_qlike_aggregate,
        target_identity_audit=target_identity_audit,
        figure_paths=figure_paths,
    )


def get_coverage_summary(dataset: DashboardDataset) -> Dict[str, object]:
    """Compute dataset coverage metadata directly from the loaded CSVs."""
    date_mins: List[pd.Timestamp] = []
    date_maxs: List[pd.Timestamp] = []
    obs_per_stock: Dict[str, int] = {}

    for ticker, df in dataset.predictions.items():
        date_mins.append(df["Date"].min())
        date_maxs.append(df["Date"].max())
        obs_per_stock[ticker] = int(len(df))

    return {
        "tickers": list(dataset.predictions.keys()),
        "num_stocks": len(dataset.predictions),
        "num_models": int(dataset.eval_aggregate["Model"].nunique()),
        "obs_per_stock": obs_per_stock,
        "total_observations": sum(obs_per_stock.values()),
        "start_date": min(date_mins).strftime("%Y-%m-%d"),
        "end_date": max(date_maxs).strftime("%Y-%m-%d"),
    }
