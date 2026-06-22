# LP-Residual DQN for Inventory Replenishment

This repository contains a research prototype for sample-efficient inventory replenishment under non-stationary demand and positive lead time.

The main idea is to combine a lead-time-aware linear programming policy with a Deep Q-Network that learns only a bounded residual correction. The LP handles the deterministic inventory structure, while the residual DQN adapts to forecast errors caused by seasonality, trend, and demand shocks.

## Project Structure

- `envs/`: inventory environment and demand generators.
- `agents/`: DQN, replay buffer, LP oracle, and LP-Residual DQN training code.
- `baselines/`: classical base-stock and LP-only baselines.
- `experiments/`: experiment runners, analysis scripts, plotting, ablations, and generalization evaluation.
- `requirements.txt`: Python dependencies.

Generated outputs such as result tables, figures, logs, and local planning documents are intentionally excluded from git.

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running Experiments

Run the full experiment grid:

```bash
python -m experiments.run_grid
```

Generate plots and summary tables after experiments finish:

```bash
python -m experiments.plot
python -m experiments.analyze
```

Run ablations:

```bash
python -m experiments.ablation
```

## Notes

The environment is a single-product lost-sales inventory simulator with fixed lead time, discrete order quantities, and six demand regimes: stable, seasonal, increasing, shock, seasonal-plus-trend, and seasonal-plus-trend-plus-shock.
