# Transformer-Based PINN for Option Pricing

Option pricing project built around a Transformer-based PINN, Black-Scholes constraints, and a local-volatility MLP extension. The experiments use BTC call option data from 2025 and are organized as a small staged research-to-engineering workflow.

## What This Project Does

- learns option prices from synthetic and market data
- compares model behavior against analytical Black-Scholes pricing
- adds a small MLP branch to capture local volatility
- keeps training, evaluation, and visualization in a modular pipeline

## Experiment Stages

### 1. Analytical Validation

Train on synthetic Black-Scholes data and compare the learned surface against the analytical solution.

### 2. Market Validation

Train on BTC call option data and evaluate the pricing model on held-out samples.

### 3. Local Volatility Modeling

Extend the baseline with a small MLP that models a local volatility field and use it as an additional regularization branch.

## Configs

- `configs/pinn_xtrans.yaml`: synthetic Transformer PINN experiment
- `configs/pinn_mlp.yaml`: synthetic MLP PINN baseline
- `configs/market_transformer.yaml`: market Transformer baseline
- `configs/market_local_vol.yaml`: market local-volatility extension

## Run

Synthetic training:

```bash
python scripts/train.py --cfg configs/pinn_xtrans.yaml
python scripts/inference.py --cfg configs/pinn_xtrans.yaml --task synthetic
```

Market Transformer baseline:

```bash
python scripts/train.py --cfg configs/market_transformer.yaml
python scripts/inference.py --cfg configs/market_transformer.yaml --task market
```

Market local-volatility model:

```bash
python scripts/train.py --cfg configs/market_local_vol.yaml
python scripts/inference.py --cfg configs/market_local_vol.yaml --task market
```

## Project Structure

```text
configs/     experiment configs
scripts/     training and inference entrypoints
src/data/    dataset loading, scaling, sampling
src/model/   pricing models, local-vol model, losses
src/pde/     analytical pricing and PDE residuals
src/viz/     plots for synthetic and market experiments
```

## Focus

This repository is mainly intended as an engineering portfolio project showing:

- modular experiment management
- model comparison across synthetic and market settings
- integration of deep learning with physics-informed constraints
