# Code for "Near-Perfect on Paper, Unreliable in Flight" (UAV GPS-attack detection audit)

Every number, table and figure in the manuscript in `Reports/ML_CS_REVISED_v2/` comes from these scripts.
Nothing here is simulated or tuned on test flights.

## Data (public only)
- **UAV Attack Dataset** (Whelan et al., IEEE DataPort, doi:10.21227/00dg-0d12, CC BY 4.0).
  `../public_dataset_results_UAVAttackDataset_CC-BY-4.0/scripts/build_whelan_dataset.py` rebuilds the 10 per-flight CSVs.
- **PX4 Flight Review** (https://logs.px4.io). `flight_review_log_ids.csv` lists every log used and its sample
  (hardware / sitl / vehicle). Only identifiers are released; `fr_fetch.py` / `fr_fetch2.py` download and convert them.

## Pipeline
| Script | Purpose |
|---|---|
| `feats.py` | RAW20, DISP20 and the location-free PCR features (+ ablations PCR_KIN, RESID) |
| `load.py`, `common.py` | loading, 100 Hz alignment, windows (L=50), scaling, metrics |
| `detectors.py` | RF, XGBoost, LSTM classifier, LSTM autoencoder (from `training_pipeline/models.py`), IsolationForest, PhysCheck |
| `run_leaky.py` | random row / window splits (reproduces published near-perfect scores) |
| `run_lofo.py` | leave-one-flight-out |
| `run_shortcut.py` | sim-vs-real separability and RAW20 feature importance |
| `run_transfer.py` | `s2r` sim-to-real, `all` train on UAV Attack + test on Flight Review, `fr` benign Flight Review training |
| `run_vsweep.py` | crowd vs same-vehicle calibration with a sweep of the calibration percentile |
| `run_winlen.py`, `persist_sens.py` | window-length and alarm-rule sensitivity |
| `fa_cases.py` | what triggers false alarms on public flights |
| `analyze.py`, `sweep.py` | aggregate results into `results/summary.json`, `results/sweep.json` |
| `figs.py`, `fill.py` | figures and the numbers/tables in the manuscript |

Order used: run_* scripts (see `*.sh` queues) -> `sweep.py` -> `analyze.py` -> `persist_sens.py` -> `fa_cases.py` -> `figs.py` -> `fill.py`.

Hardware used: 4-core cloud CPU, no GPU. Supervised models: 5 seeds; IsolationForest and LSTM classifier: 3 seeds;
LSTM autoencoder: 1 seed per feature set (cost).

## Paths
The scripts were run from `/tmp/w/exp` with data in `/tmp/w/exp/whelan` (UAV Attack CSVs) and `/tmp/w/fr` (Flight Review
`selection.json` and converted `npz/`). Change `WD` in `load.py` and the `/tmp/w/...` paths in `fill.py`/`figs.py` to rerun elsewhere.
`run_vehicle.py`, `grid.sh`, `queue*.sh` are kept for the record; the paper uses `run_vsweep.py` for calibration.
