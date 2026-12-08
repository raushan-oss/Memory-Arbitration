# Forecast-Guided Memory Arbitration for Multi-Tenant Shared Hosting: A Simulation Study

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/app-Streamlit%20%2B%20Plotly-FF4B4B)
![LightGBM](https://img.shields.io/badge/forecaster-LightGBM%20P90-success)
![Tests](https://img.shields.io/badge/tests-pytest-informational)

**Can short-horizon peak memory forecasting prevent costly SLA violations on oversubscribed multi-tenant servers?**

Shared hosting providers pack multiple tenants onto a single node to maximize RAM utilization, but memory contention is unforgiving: static limits strand unused capacity, while reactive or tier-blind policies react too late during traffic bursts, correlated spikes, or memory leaks—triggering throttling and out-of-memory (OOM) kills on high-priority tenants.

**`memsim`** is a discrete-time simulation study and interactive Streamlit workbench that benchmarks **forecast-guided, SLA-tier-aware memory arbitration** (`ForecastArbiterPolicy`) against `static`, `reactive`, and `percentile` baselines across `gold`, `silver`, and `bronze` tenant tiers. It evaluates both stylized synthetic failure modes and real production container traces from the **Alibaba Cluster Trace 2018** (`cluster-trace-v2018`).

### At a Glance

- **Proactive, Tier-Aware Arbitration:** Combines $P_{90}$ peak memory forecasts over horizon $H$ with tier guarantees, weighted max-min water-filling, and hysteresis smoothing to protect `gold` workloads without starving the node.
- **Cross-Workload $P_{90}$ Forecasting:** Evaluates `last_value`, `ewma`, `seasonal_naive`, and a causally normalized `LGBMQuantileForecaster` (`lgbm_p90`) that transfers across synthetic MB workloads and normalized Alibaba container traces.
- **Six Stress Scenarios & Three Contention Regimes:** Benchmarks `steady`, `flash_crowd`, `leaking_tenant`, `correlated_spikes`, `drift`, and `alibaba` at 100%, 80%, and 60% peak-sum RAM oversubscription.
- **Observed Trade-Offs:** At 80% oversubscription (see [results/RESULTS.md](results/RESULTS.md)), forecast-guided arbitration reduces `gold` SLA-violation minutes from **2,377.7–5,760.0 min** (`static`) down to **0.3–35.3 min** across all six scenarios, while explicitly exposing the contention trade-off shifted onto `silver` and `bronze` tiers.
- **Interactive Visual Workbench:** Includes a 5-page Streamlit + Plotly app (`app/Home.py`) for animated step-by-step replays, side-by-side policy races, workload inspection, and forecast error analysis.

> **Simulation Only:** This project uses a plain time-stepped Python simulation loop—no real containers, cgroups, Docker, or SimPy are used.

## Project Summary

- **Shared Hosting Node Model:** A single server ("node") with fixed RAM is shared across multiple tenants assigned to `gold`, `silver`, or `bronze` SLA tiers. At each time step, a policy sets soft memory limits per tenant, accounting for reclaim delay when limits shrink and free-memory availability when limits grow.
- **Throttling & OOM Mechanics:** When demand exceeds a tenant's soft limit, the tenant is throttled and unmet demand is recorded. Sustained exceedance beyond `soft_limit * hard_kill_factor` for `kill_after_steps` triggers a kill/restart. If aggregate usage exceeds node RAM, the simulator kills tenants starting from the lowest tier (`bronze` → `silver` → `gold`) and, within a tier, the tenant most over its soft limit.
- **Policies Compared:**
  1. `static` (`StaticPolicy`) — fixed limit per tenant.
  2. `reactive` (`ReactiveThresholdPolicy`) — raises/lowers limits after crossing upper/lower utilization thresholds.
  3. `percentile` (`PercentilePolicy`) — rolling $P_{95}$ of recent usage plus a safety margin.
  4. `forecast_arbiter` (`ForecastArbiterPolicy`) — forecast-guided, SLA-tier-aware arbiter driven by a per-tenant $P_{90}$ peak forecast over the next $H$ steps, using tier guarantees, weighted max-min water-filling, and hysteresis smoothing. Tested with `last_value`, `ewma`, `seasonal_naive`, and `lgbm_p90`.
- **Cross-Workload Normalization:** Alibaba traces use normalized relative units (`mem_util_percent * mem_size`) whose magnitudes differ from synthetic tenant memory (MB). To generalize one global LightGBM model across both unseen Alibaba containers and synthetic tenants without scale mismatch or future leakage, `LGBMQuantileForecaster` normalizes each tenant's past window and target by its causal rolling mean over `norm_window` steps (default `60`) during both training and inference, then multiplies the predicted quantile ratio back by that same causal rolling mean.
- **Evaluation Metrics:**
  - *System & SLA:* kill events (total and per tier), SLA-violation minutes per tier, throttled minutes, unmet demand (MB-minutes), mean node utilization, over-allocation waste, max tenants per node at a fixed violation threshold, and Jain's fairness index.
  - *Forecasting:* MAE, RMSE, pinball loss ($q = 0.90$), and under-prediction rate.

## Folder Structure

```text
.
├── app/
│   ├── Home.py                  # Streamlit landing page & shared sidebar
│   ├── theme.py                 # Consistent policy, tier, and state colors
│   ├── ui_helpers.py            # Cached workload/simulation/model wrappers
│   └── pages/
│       ├── 1_Live_Simulation.py # Animated step-by-step SimResult replay
│       ├── 2_Policy_Race.py     # Side-by-side policy comparison & tenant zoom
│       ├── 3_Workloads.py       # Synthetic events & Alibaba container explorer
│       ├── 4_Forecasts.py       # Peak forecast & red under-prediction view
│       └── 5_Results.py         # Precomputed Step 8 CSVs & RESULTS.md
├── configs/
│   ├── default.yaml             # Default 20-tenant, 1-week simulation config
│   └── experiments.yaml         # Full experiment grid and packing settings
├── data/                        # Local raw & processed datasets (git-ignored)
├── docs/
│   └── screenshots/             # Web app screenshots for README
├── models/                      # Saved trained models (e.g. lgbm_p90.joblib)
├── results/                     # Generated CSVs, figures/, and RESULTS.md
├── scripts/
│   ├── check_forecast_in_sim.py # In-simulation forecast accuracy verification
│   ├── download_alibaba.md      # Manual download guide for Alibaba 2018 trace
│   ├── explore_alibaba.py       # Chunked Alibaba preparation & exploration plots
│   ├── make_figures.py          # Generate 300-dpi PNG figures and RESULTS.md
│   ├── plot_workload.py         # Preview synthetic workload scenarios
│   ├── run_all.py               # One-command pipeline from processed data
│   ├── run_baselines.py         # Quick baseline comparison table
│   ├── run_experiments.py       # Parallel multi-seed experiment runner
│   └── train_forecaster.py      # Train & evaluate LightGBM P90 vs baselines
├── src/
│   └── memsim/
│       ├── __init__.py
│       ├── config.py
│       ├── data/
│       │   ├── __init__.py
│       │   └── alibaba.py
│       ├── experiments.py
│       ├── forecasting/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── baselines.py
│       │   ├── lgbm_quantile.py
│       │   └── provider.py
│       ├── metrics.py
│       ├── node.py
│       ├── plotting.py
│       ├── policies/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── forecast_arbiter.py
│       │   ├── percentile.py
│       │   ├── reactive.py
│       │   └── static.py
│       └── workloads.py
├── tests/
│   ├── fixtures/                # Tiny headerless CSV fixtures for offline tests
│   └── test_*.py                # Pytest suite
├── .gitignore
├── pyproject.toml
└── README.md
```

## Setup

Create a Python 3.11+ virtual environment and install the package in editable mode with test dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Run the unit and integration test suite:

```powershell
pytest
```

## Getting & Preparing the Alibaba Cluster Trace 2018

The raw CSVs are multi-gigabyte archives and are not auto-downloaded in code. Follow [scripts/download_alibaba.md](scripts/download_alibaba.md) to download `container_meta.tar.gz` and `container_usage.tar.gz` from `alibaba/clusterdata` (`cluster-trace-v2018`) and extract `container_meta.csv` and `container_usage.csv` into `data/raw/`.

Then run chunked preprocessing (creates `data/processed/alibaba_mem.parquet` and `data/processed/alibaba_sample.parquet`):

```powershell
python scripts/explore_alibaba.py --prepare
```

## Training the LightGBM Quantile Forecaster

Split `data/processed/alibaba_mem.parquet` by both time (70% train / 15% validation / 15% test) and container ID (70% seen / 30% held-out unseen), train the global LightGBM $P_{90}$ model, and evaluate against baselines (`last_value`, `ewma`, `seasonal_naive`):

```powershell
python scripts/train_forecaster.py
```

This writes `models/lgbm_p90.joblib`, `results/forecast_metrics.csv`, and `results/forecast_actual_vs_pred.png`.

## Running Experiments & Making Figures

Run the entire pipeline from processed data with one command:

```powershell
# Quick smoke pipeline (3 seeds, 1 simulated day)
python scripts/run_all.py --quick

# Full experiment pipeline (20 seeds, 1 simulated week)
python scripts/run_all.py
```

Or run individual stages directly:

```powershell
# 1. Experiment grid + packing capacity benchmark
python scripts/run_experiments.py --quick   # or omit --quick for full 20 seeds x 1 week

# 2. Generate all 300-dpi PNGs in results/figures/ and results/RESULTS.md
python scripts/make_figures.py
```

## Running the Web App

Start the interactive Streamlit + Plotly web interface from the project root:

```powershell
streamlit run app/Home.py
```

The app runs short interactive simulations (6–48 hours, 5–30 tenants) using `src/memsim` registries and reads precomputed Step 8 benchmarks from `results/*.csv`.

### Screenshots

**Home & Pipeline Overview**

![Home Page](docs/screenshots/app_home.png)

**Live Simulation Replay**

![Live Simulation Page](docs/screenshots/app_live_simulation.png)

**Policy Race (Side-by-Side Comparison)**

![Policy Race Page](docs/screenshots/app_policy_race.png)

**Precomputed Results Explorer**

![Results Page](docs/screenshots/app_results.png)

## Forecasters & Workload Scenarios Reference

### Forecasters Compared

| Forecaster | Type | Description |
|---|---|---|
| `last_value` | Statistical baseline | Persistence forecast equal to the most recent observed memory usage. |
| `ewma` | Statistical baseline | Exponentially weighted moving average ($\alpha = 0.30$) smoothing short-term jitter. |
| `seasonal_naive` | Statistical baseline | Peak usage from the same $H$-minute window one day earlier ($P = 1440$ steps). |
| `lgbm_p90` | Trained ML model | Global LightGBM quantile regression ($\tau = 0.90$, $H = 5$) with causal rolling-mean normalization. |

### Workload Scenarios

- `steady` — Diurnal baseline with smooth daily cycles and noise.
- `flash_crowd` — Sudden half-sine traffic bursts above steady baseline.
- `leaking_tenant` — Monotonic linear sawtooth memory growth until restart.
- `correlated_spikes` — Simultaneous synchronized spikes across multiple tenants.
- `drift` — Gradual long-term upward working-set shift.
- `alibaba` — Real held-out container traces from `cluster-trace-v2018`.

## Known Limitations

- **Synthetic Workloads:** The five synthetic scenarios (`steady`, `flash_crowd`, `leaking_tenant`, `correlated_spikes`, `drift`) are stylized mathematical models (sinusoids, fixed-period cron bursts, half-sine flash crowds, sawtooth leaks, linear drift, and Gaussian noise) and do not capture all real application allocation behaviors.
- **Alibaba Containers Are Not Shared-Hosting Websites:** `cluster-trace-v2018` captures large-scale production microservices/LRA containers in Alibaba data centers rather than multi-tenant PHP/Node/Python web-hosting accounts; traffic patterns, container lifetimes, and burst shapes differ.
- **Normalized Memory Units:** Alibaba `mem_util_percent` and `mem_size` are anonymized/normalized to `[0, 100]` rather than real megabytes; multiplying them yields relative units mapped to simulated MB via a configurable `mem_scale_mb` factor.
- **Simplified Latency, Throttling, & Reclaim Model:** The simulator runs at discrete 1-minute steps with exogenous memory demand, a simple soft-limit throttling penalty (recording unmet MB-minutes without feedback into request latency or demand), a fixed `reclaim_delay_steps` lag rather than pressure-dependent kernel page-cache reclamation, and no CPU/disk/swap coupling.
- **Fallback Model When Raw Data Is Absent:** If `data/processed/alibaba_mem.parquet` and `models/lgbm_p90.joblib` are not present locally, `run_all.py` / `run_experiments.py` skips the `alibaba` workload and trains a disjoint synthetic fallback LightGBM model so the pipeline stays reproducible offline; real Alibaba evaluation requires downloading and preparing the trace first.
