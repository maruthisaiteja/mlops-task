"""
run.py
------
MLOps-style batch job: Rolling Mean Signal Generator

Usage:
    python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log

Description:
    1. Loads and validates config from YAML (seed, window, version)
    2. Seeds numpy for reproducibility
    3. Loads and validates the input CSV dataset
    4. Computes rolling mean on 'close' column using configured window
    5. Generates binary signal: 1 if close > rolling_mean, else 0
    6. Writes structured metrics JSON to output file
    7. Logs all steps with timestamps to log file
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Argument Parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments. No hard-coded paths."""
    parser = argparse.ArgumentParser(
        description="MLOps Rolling Mean Signal Generator — Batch Job"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input OHLCV CSV file (must contain 'close' column)",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML configuration file (must contain seed, window, version)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write structured metrics JSON output",
    )
    parser.add_argument(
        "--log-file",
        required=True,
        dest="log_file",
        help="Path to write detailed run log",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure structured logging to both file and stdout."""
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)

    # Console handler (stdout)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------------------
# Metrics Writer
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, payload: dict, logger: logging.Logger) -> None:
    """Write metrics dict as JSON. Called on both success and error paths."""
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("Metrics written to: %s", output_path)
    except OSError as exc:
        # If we cannot write metrics, log and exit — this is a hard failure
        logger.critical("FATAL: Cannot write metrics to %s — %s", output_path, exc)
        sys.exit(2)


def emit_error(output_path: str, version: str, message: str, logger: logging.Logger) -> None:
    """Write error metrics JSON and exit with non-zero code."""
    logger.error("Job failed: %s", message)
    payload = {
        "version": version,
        "status": "error",
        "error_message": message,
    }
    write_metrics(output_path, payload, logger)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Config Loading & Validation
# ---------------------------------------------------------------------------

def load_config(config_path: str, logger: logging.Logger) -> dict:
    """
    Load YAML config and validate required fields.

    Required fields: seed (int), window (int > 0), version (str)
    """
    logger.info("Loading config from: %s", config_path)

    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML structure in config: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping (key: value) at root level")

    # Validate required fields
    required_fields = {"seed", "window", "version"}
    missing = required_fields - set(config.keys())
    if missing:
        raise ValueError(f"Config missing required fields: {sorted(missing)}")

    # Type & value validation
    seed = config["seed"]
    window = config["window"]
    version = config["version"]

    if not isinstance(seed, int):
        raise TypeError(f"Config 'seed' must be an integer, got: {type(seed).__name__}")
    if not isinstance(window, int) or window < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {window!r}")
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"Config 'version' must be a non-empty string, got: {version!r}")

    logger.info(
        "Config validated — seed=%d | window=%d | version=%s",
        seed, window, version,
    )
    return config


# ---------------------------------------------------------------------------
# Dataset Loading & Validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """
    Load OHLCV CSV and validate it contains a usable 'close' column.

    Validation checks:
        - File exists
        - Parseable as CSV
        - Non-empty (at least 1 data row)
        - Contains 'close' column
        - 'close' column has numeric, non-null values
    """
    logger.info("Loading dataset from: %s", input_path)

    data_file = Path(input_path)
    if not data_file.exists():
        raise FileNotFoundError(f"Input data file not found: {input_path}")

    try:
        df = pd.read_csv(data_file)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Input file is empty: {input_path}") from exc
    except Exception as exc:
        raise ValueError(f"Cannot parse CSV file '{input_path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Dataset is empty (no rows) in: {input_path}")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Coerce close to numeric; flag non-numeric values
    original_len = len(df)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    null_count = df["close"].isna().sum()

    if null_count == original_len:
        raise ValueError("Column 'close' contains no valid numeric values")

    if null_count > 0:
        logger.warning(
            "Column 'close' has %d non-numeric / NaN values — rows will be excluded "
            "from signal computation via rolling NaN propagation",
            null_count,
        )

    logger.info("Dataset loaded — rows=%d | columns=%s", len(df), list(df.columns))
    return df


# ---------------------------------------------------------------------------
# Signal Computation
# ---------------------------------------------------------------------------

def compute_signal(
    df: pd.DataFrame,
    window: int,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Compute rolling mean and binary signal on 'close' column.

    Rolling mean strategy:
        - min_periods=window: first (window-1) rows produce NaN rolling_mean.
        - Those NaN rows are excluded from signal computation (signal stays NaN).
        - Only rows with a valid rolling_mean contribute to rows_processed and signal_rate.

    Signal rule:
        signal = 1  if close > rolling_mean
        signal = 0  otherwise (close <= rolling_mean, or NaN is not possible here)
    """
    logger.info("Computing rolling mean with window=%d ...", window)
    df = df.copy()

    df["rolling_mean"] = (
        df["close"]
        .rolling(window=window, min_periods=window)
        .mean()
    )

    valid_mask = df["rolling_mean"].notna()
    excluded = (~valid_mask).sum()

    if excluded > 0:
        logger.info(
            "First %d rows excluded from signal computation (window warm-up, window=%d)",
            excluded, window,
        )

    logger.info("Generating binary signals ...")
    # Apply signal only where rolling_mean is defined
    df["signal"] = np.nan
    df.loc[valid_mask, "signal"] = np.where(
        df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"],
        1,
        0,
    )

    valid_signals = df.loc[valid_mask, "signal"]
    signal_rate = float(valid_signals.mean())
    rows_processed = int(valid_mask.sum())

    logger.info(
        "Signal generation complete — rows_processed=%d | signal_rate=%.6f",
        rows_processed, signal_rate,
    )
    return df, rows_processed, signal_rate


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Set up logging first — needed for all subsequent operations
    logger = setup_logging(args.log_file)

    # Track overall job start time
    job_start = time.time()
    logger.info("=" * 60)
    logger.info("JOB START — MLOps Rolling Mean Signal Generator")
    logger.info("=" * 60)
    logger.info("Input   : %s", args.input)
    logger.info("Config  : %s", args.config)
    logger.info("Output  : %s", args.output)
    logger.info("Log file: %s", args.log_file)

    # Use "v1" as fallback version for error payloads before config is loaded
    version = "v1"

    # ------------------------------------------------------------------
    # Step 1: Load & Validate Config
    # ------------------------------------------------------------------
    try:
        config = load_config(args.config, logger)
    except (FileNotFoundError, ValueError, TypeError) as exc:
        logger.exception("Config validation failed")
        # Write error metrics with fallback version
        emit_error(args.output, version, str(exc), logger)

    seed   = config["seed"]
    window = config["window"]
    version = config["version"]

    # Set random seed for reproducibility
    np.random.seed(seed)
    logger.info("NumPy random seed set to: %d", seed)

    # ------------------------------------------------------------------
    # Step 2: Load & Validate Dataset
    # ------------------------------------------------------------------
    try:
        df = load_dataset(args.input, logger)
    except (FileNotFoundError, ValueError) as exc:
        logger.exception("Dataset loading failed")
        emit_error(args.output, version, str(exc), logger)

    # ------------------------------------------------------------------
    # Step 3 & 4: Rolling Mean + Signal Generation
    # ------------------------------------------------------------------
    try:
        df, rows_processed, signal_rate = compute_signal(df, window, logger)
    except Exception as exc:
        logger.exception("Signal computation failed")
        emit_error(args.output, version, f"Signal computation error: {exc}", logger)

    # ------------------------------------------------------------------
    # Step 5: Compute Timing + Write Metrics
    # ------------------------------------------------------------------
    latency_ms = int((time.time() - job_start) * 1000)

    metrics = {
        "version":        version,
        "rows_processed": rows_processed,
        "metric":         "signal_rate",
        "value":          round(signal_rate, 4),
        "latency_ms":     latency_ms,
        "seed":           seed,
        "status":         "success",
    }

    write_metrics(args.output, metrics, logger)

    # Print final metrics JSON to stdout (Docker requirement)
    print("\n--- Final Metrics ---")
    print(json.dumps(metrics, indent=2))

    logger.info("=" * 60)
    logger.info(
        "JOB END — status=success | latency_ms=%d | rows_processed=%d | signal_rate=%.6f",
        latency_ms, rows_processed, signal_rate,
    )
    logger.info("=" * 60)

    sys.exit(0)


if __name__ == "__main__":
    main()
