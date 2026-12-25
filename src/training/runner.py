"""Experiment runner for training LSTM, GRU, and Transformer models across NSE stocks."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Union
import uuid

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import TICKERS
from src.training.engine import TrainingConfig, _atomic_write_json, train_experiment

DEFAULT_MODELS: List[str] = ["lstm", "gru", "transformer"]


def run_single_experiment(
    ticker: str,
    model_name: str,
    config: Optional[TrainingConfig] = None,
    sequences_dir: Union[str, Path] = Path("data/sequences"),
    checkpoints_dir: Union[str, Path] = Path("models/checkpoints"),
    histories_dir: Union[str, Path] = Path("reports/training_histories"),
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run a single (ticker, model_name) training experiment with failure isolation."""
    run_id = uuid.uuid4().hex[:12]
    if verbose:
        print(f"\n=== Starting Experiment: {ticker} | {model_name.upper()} (run_id={run_id}) ===")
    try:
        result = train_experiment(
            ticker=ticker,
            model_name=model_name,
            config=config,
            sequences_dir=sequences_dir,
            checkpoints_dir=checkpoints_dir,
            histories_dir=histories_dir,
            verbose=verbose,
            run_id=run_id,
        )
        return result
    except Exception as exc:
        orig_error = f"{type(exc).__name__}: {exc}"
        failure_timestamp = datetime.now(timezone.utc).isoformat()
        print(f"[FAILED] {ticker} | {model_name} (run_id={run_id}): {orig_error}")
        model_key = model_name.strip().lower() if isinstance(model_name, str) else str(model_name)
        hist_dir = Path(histories_dir)
        status_path = hist_dir / f"{ticker}_{model_key}_status.json"

        latest_successful_run: Optional[Dict[str, Any]] = None
        if status_path.exists():
            try:
                prev_status = json.loads(status_path.read_text(encoding="utf-8"))
                if isinstance(prev_status, dict):
                    if isinstance(prev_status.get("latest_successful_run"), dict):
                        latest_successful_run = prev_status["latest_successful_run"]
                    elif prev_status.get("status") == "completed" and prev_status.get("run_id"):
                        latest_successful_run = {
                            "run_id": prev_status["run_id"],
                            "timestamp_utc": prev_status.get("timestamp_utc"),
                            "checkpoint_path": prev_status.get("checkpoint_path"),
                        }
            except Exception:
                latest_successful_run = None

        failure_record: Dict[str, Any] = {
            "status": "failed",
            "run_id": run_id,
            "timestamp_utc": failure_timestamp,
            "ticker": ticker,
            "model_name": model_key,
            "error": orig_error,
            "latest_attempt": {
                "status": "failed",
                "run_id": run_id,
                "timestamp_utc": failure_timestamp,
                "error": orig_error,
            },
            "latest_successful_run": latest_successful_run,
            "note": "Previous completed artifacts (if any) were preserved and do not belong to this failed run.",
        }
        try:
            _atomic_write_json(status_path, failure_record)
        except Exception as status_exc:
            status_error = f"{type(status_exc).__name__}: {status_exc}"
            failure_record["status_write_error"] = status_error
            print(
                f"[WARNING] Failed to write failure status to {status_path} "
                f"for run_id={run_id}: {status_error}"
            )
        return failure_record


def run_ticker_experiments(
    ticker: str,
    models: Optional[Sequence[str]] = None,
    config: Optional[TrainingConfig] = None,
    sequences_dir: Union[str, Path] = Path("data/sequences"),
    checkpoints_dir: Union[str, Path] = Path("models/checkpoints"),
    histories_dir: Union[str, Path] = Path("reports/training_histories"),
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Train all selected models (default: lstm, gru, transformer) for one stock."""
    target_models = list(models) if models is not None else list(DEFAULT_MODELS)
    results = []
    for model_name in target_models:
        res = run_single_experiment(
            ticker=ticker,
            model_name=model_name,
            config=config,
            sequences_dir=sequences_dir,
            checkpoints_dir=checkpoints_dir,
            histories_dir=histories_dir,
            verbose=verbose,
        )
        results.append(res)
    return results


def run_all_experiments(
    tickers: Optional[Sequence[str]] = None,
    models: Optional[Sequence[str]] = None,
    config: Optional[TrainingConfig] = None,
    sequences_dir: Union[str, Path] = Path("data/sequences"),
    checkpoints_dir: Union[str, Path] = Path("models/checkpoints"),
    histories_dir: Union[str, Path] = Path("reports/training_histories"),
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Run all selected (ticker, model) experiments (default: 5 stocks x 3 models = 15)."""
    target_tickers = list(tickers) if tickers is not None else list(TICKERS)
    target_models = list(models) if models is not None else list(DEFAULT_MODELS)
    total = len(target_tickers) * len(target_models)

    all_results: List[Dict[str, Any]] = []
    idx = 0
    for ticker in target_tickers:
        for model_name in target_models:
            idx += 1
            if verbose:
                print(f"\n[{idx}/{total}] Dispatching {ticker} | {model_name}")
            res = run_single_experiment(
                ticker=ticker,
                model_name=model_name,
                config=config,
                sequences_dir=sequences_dir,
                checkpoints_dir=checkpoints_dir,
                histories_dir=histories_dir,
                verbose=verbose,
            )
            all_results.append(res)

    hist_dir = Path(histories_dir)
    hist_dir.mkdir(parents=True, exist_ok=True)
    summary_path = hist_dir / "run_summary.json"
    _atomic_write_json(summary_path, all_results)

    completed = sum(1 for r in all_results if r.get("status") == "completed")
    failed = sum(1 for r in all_results if r.get("status") == "failed")
    if verbose:
        print(f"\n=== Batch Complete: {completed}/{total} completed, {failed} failed ===")
        print(f"Summary saved to {summary_path}")

    return all_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PyTorch volatility forecasting training experiments.")
    parser.add_argument("--tickers", nargs="+", default=None, help="Tickers to train (default: all 5 NSE stocks).")
    parser.add_argument("--models", nargs="+", default=None, help="Models to train (default: lstm gru transformer).")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.00001)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=0.00001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequences-dir", type=str, default="data/sequences")
    parser.add_argument("--checkpoints-dir", type=str, default="models/checkpoints")
    parser.add_argument("--histories-dir", type=str, default="reports/training_histories")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.patience,
        min_delta=args.min_delta,
        seed=args.seed,
    )
    run_all_experiments(
        tickers=args.tickers,
        models=args.models,
        config=cfg,
        sequences_dir=args.sequences_dir,
        checkpoints_dir=args.checkpoints_dir,
        histories_dir=args.histories_dir,
    )
