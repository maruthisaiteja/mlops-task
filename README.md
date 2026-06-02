# MLOps Rolling Mean Signal Generator

A minimal MLOps-style batch job that demonstrates **reproducibility**, **observability**, and **deployment readiness** through a trading signal pipeline built on rolling mean computation.

---

## Overview

This pipeline:
1. Loads and validates a YAML configuration (seed, window, version)
2. Seeds NumPy for fully deterministic, reproducible runs
3. Loads and validates an OHLCV CSV dataset
4. Computes a rolling mean on the `close` column
5. Generates a binary trading signal (`1` if `close > rolling_mean`, else `0`)
6. Writes structured metrics JSON + detailed timestamped logs
7. Runs locally **and** inside Docker with a single command

---

## Project Structure

```
.
├── run.py              # Main batch job script
├── config.yaml         # Pipeline configuration (seed, window, version)
├── data.csv            # Input OHLCV dataset (10,000 rows)
├── requirements.txt    # Python dependencies
├── Dockerfile          # Docker build specification (python:3.9-slim)
├── generate_data.py    # Utility: generate synthetic data.csv
├── metrics.json        # Sample output from successful run
├── run.log             # Sample log from successful run
└── README.md           # This file
```

---

## Configuration (`config.yaml`)

```yaml
seed: 42       # NumPy random seed — ensures reproducibility
window: 5      # Rolling mean window size
version: "v1"  # Pipeline version tag (appears in metrics output)
```

---

## CLI Interface

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

| Argument      | Description                              |
|---------------|------------------------------------------|
| `--input`     | Path to OHLCV CSV file (`close` column required) |
| `--config`    | Path to YAML configuration file          |
| `--output`    | Path to write metrics JSON output         |
| `--log-file`  | Path to write detailed execution log      |

---

## Local Run Instructions

### Prerequisites

- Python 3.9+
- pip

### Setup

```bash
# Install dependencies
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

### Expected output (stdout)

```
--- Final Metrics ---
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.5377,
  "latency_ms": 17,
  "seed": 42,
  "status": "success"
}
```

### Regenerate `data.csv` (optional)

```bash
python generate_data.py
```

---

## Docker Build & Run

### Build the image

```bash
docker build -t mlops-task .
```

### Run the container

```bash
docker run --rm mlops-task
```

The container will:
- Execute the full pipeline against the bundled `data.csv` and `config.yaml`
- Write `metrics.json` and `run.log` inside `/app`
- Print the final metrics JSON to stdout
- Exit with code `0` on success, non-zero on failure

### Run with custom output (bind-mount)

```bash
docker run --rm -v $(pwd)/output:/app/output mlops-task python run.py \
    --input data.csv \
    --config config.yaml \
    --output output/metrics.json \
    --log-file output/run.log
```

---

## Example `metrics.json`

Success output:

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.5377,
  "latency_ms": 17,
  "seed": 42,
  "status": "success"
}
```

Error output:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Available columns: ['timestamp', 'open', 'high']"
}
```

> **Note:** `metrics.json` is **always** written — on both success and error paths.

---

## Signal Logic

| Condition                    | Signal |
|------------------------------|--------|
| `close > rolling_mean`       | `1`    |
| `close <= rolling_mean`      | `0`    |
| First `window-1` rows (warm-up) | excluded from `rows_processed` and `signal_rate` |

**Rolling mean window warm-up:**  
With `window=5`, the first 4 rows produce `NaN` rolling_mean values and are excluded from signal computation. This is intentional and documented in the logs. `rows_processed` reflects only rows with a valid rolling mean.

---

## Reproducibility

Running with the same `config.yaml` (same `seed`, `window`) on the same `data.csv` will always produce **identical** `metrics.json` output. This is enforced by:
- `numpy.random.seed(seed)` set at job start
- Deterministic pandas rolling computation
- No external randomness or time-dependent logic in signal calculation

---

## Validation & Error Handling

The pipeline validates:

| Check                          | Error behaviour                         |
|--------------------------------|-----------------------------------------|
| Config file exists             | Error metrics written, exit code 1      |
| Config is valid YAML           | Error metrics written, exit code 1      |
| Required fields: seed, window, version | Error metrics written, exit code 1 |
| Data file exists               | Error metrics written, exit code 1      |
| Data file parseable as CSV     | Error metrics written, exit code 1      |
| Data file non-empty            | Error metrics written, exit code 1      |
| `close` column present         | Error metrics written, exit code 1      |
| `close` column has numeric values | Warning logged, continues             |

---

## Logging

`run.log` contains structured, timestamped entries for:
- Job start (with all paths)
- Config loaded and validated (seed/window/version)
- Dataset rows loaded
- Rolling mean computation progress
- Signal generation summary
- Final job status and latency
- Any exceptions or validation errors

---

## Dependencies

```
numpy>=1.23.0
pandas>=1.5.0
PyYAML>=6.0
```

---

## Evaluation Checklist

| Criterion | Implementation |
|-----------|----------------|
| ✅ Reproducibility | `numpy.random.seed(seed)` from config |
| ✅ Correct signal logic | `signal = 1 if close > rolling_mean else 0` |
| ✅ Correct metrics keys | All 7 required keys in success JSON |
| ✅ Error metrics written | Both success and error paths write `metrics.json` |
| ✅ No hardcoded paths | All paths via CLI `--input`, `--config`, `--output`, `--log-file` |
| ✅ Dockerized | `docker build -t mlops-task . && docker run --rm mlops-task` |
| ✅ Exit codes | `0` success, `1` validation error, `2` fatal write error |
| ✅ Structured logging | Timestamped, level-tagged, covers all pipeline stages |
| ✅ Input validation | 6+ validation checks with descriptive error messages |
