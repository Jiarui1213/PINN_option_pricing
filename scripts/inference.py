# scripts/inference.py
import argparse
import os
from pathlib import Path
import sys
import json
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import load_yaml
from src.utils.device import get_device

from src.data.domain import Domain
from src.data.mkt_data import RealMarketDataset, load_market_dataframe, split_market_dataframe
from src.utils.metrics import regression_metrics

from src.model.local_vol import LocalVolMLP
from src.model.transformer_price import XTransformerPricer
from src.viz.plots import (
    plot_surface_compare_synthetic,
    plot_market_scatter,
    plot_smile_slice
)


def ensure_parent_dir(path_str: str):
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def load_model_from_ckpt(ckpt_path, cfg, device):
    mcfg = cfg["model"]
    model = XTransformerPricer(
        in_dim=int(mcfg.get("in_dim", 3)),
        d_model=int(mcfg["d_model"]),
        depth=int(mcfg["depth"]),
        heads=int(mcfg["heads"]),
        ff_mult=int(mcfg["ff_mult"]),
        dropout=float(mcfg.get("dropout", 0.0)),
        backbone=str(mcfg.get("backbone", "mlp")),
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    sigma_model = None
    lv_cfg = cfg.get("local_vol", {})
    if bool(lv_cfg.get("enabled", False)) and "sigma_model" in ckpt:
        sigma_model = LocalVolMLP(
            in_dim=int(lv_cfg.get("in_dim", 2)),
            width=int(lv_cfg.get("width", 64)),
            depth=int(lv_cfg.get("depth", 3)),
            dropout=float(lv_cfg.get("dropout", 0.0)),
            sigma_min=float(lv_cfg.get("sigma_min", 1e-3)),
            sigma_max=lv_cfg.get("sigma_max"),
        ).to(device)
        sigma_model.load_state_dict(ckpt["sigma_model"])
        sigma_model.eval()
    return model, sigma_model


def run_synthetic_plots(model, cfg, device):
    # synthetic domain from BS config
    domain = Domain.from_synthetic_cfg(cfg)

    bs = cfg["bs"]
    r = float(bs["r"])
    sigma = float(bs["sigma"])
    K = float(bs["K"])
    tau_max = float(bs["T"])
    S_min = float(bs["S_min"])
    S_max = float(bs["S_max"])

    out_path = cfg.get("output", {}).get("fig_path_synth", "surface_compare_synthetic.png")
    plot_surface_compare_synthetic(
        model=model,
        domain=domain,
        device=device,
        r=r, sigma=sigma,
        K_value=K,
        tau_max=tau_max,
        S_min=S_min, S_max=S_max,
        save_path=out_path,
    )
    print("saved synthetic compare:", out_path)


def run_market_plots(model, cfg, device):
    csv_path = cfg["sampling"]["csv_path"]
    seed = int(cfg.get("seed", 42))
    train_ratio = float(cfg["sampling"].get("train_ratio", 0.8))
    market_df = load_market_dataframe(csv_path)
    train_df, test_df = split_market_dataframe(market_df, train_ratio=train_ratio, seed=seed)
    domain = Domain.from_market_df(train_df)
    dataset = RealMarketDataset(csv_path, split="test", df=test_df)
    scatter_path = cfg.get("output", {}).get("fig_path_market_scatter", "market_scatter.png")
    smile_path = cfg.get("output", {}).get("fig_path_market_smile", "smile_slice.png")
    metrics_path = cfg.get("output", {}).get("eval_metrics_path", "eval_metrics.json")

    plot_market_scatter(model, dataset, domain, device, scatter_path, n=2000)
    plot_smile_slice(model, dataset, domain, device, smile_path, tau_target=None, n=5000)

    x = dataset.x.to(device)
    y = dataset.y.to(device)
    pred_scaled = model(domain.scaler.scale_x(x))
    pred = domain.scaler.descale_y(pred_scaled)
    metrics = regression_metrics(y, pred)
    ensure_parent_dir(metrics_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("saved market scatter:", scatter_path)
    print("saved market smile:", smile_path)
    print("saved market metrics:", metrics_path)
    print(metrics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default=str(ROOT / "configs/pinn_xtrans.yaml"))
    parser.add_argument(
        "--task", type=str, default="all",
        choices=["all", "synthetic", "market"],
        help="Run synthetic compare, market plots, or both."
    )
    args = parser.parse_args()

    cfg = load_yaml(args.cfg)
    device = get_device(cfg.get("device", "auto"))

    ckpt_path = cfg["output"]["ckpt_path"]
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"ckpt not found: {ckpt_path}")

    model, sigma_model = load_model_from_ckpt(ckpt_path, cfg, device)

    if args.task in ("all", "synthetic"):
        run_synthetic_plots(model, cfg, device)

    if args.task in ("all", "market"):
        run_market_plots(model, cfg, device)
        if sigma_model is not None:
            sample = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device)
            print("sample local vol (scaled tau,S=0.5,0.5):", sigma_model(sample).item())


if __name__ == "__main__":
    main()
