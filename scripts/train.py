from pathlib import Path
import sys
import argparse
import json

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import load_yaml
from src.utils.seed import set_seed
from src.utils.device import get_device

from src.model.local_vol import LocalVolMLP
from src.model.transformer_price import XTransformerPricer
from src.model.pinn_loss import compute_losses

from src.data.domain import Domain
from src.data.mkt_data import RealMarketDataset, load_market_dataframe, split_market_dataframe
from src.utils.metrics import regression_metrics


def ensure_parent_dir(path_str: str):
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def evaluate_market_model(model, loader, domain, device):
    model.eval()
    ys = []
    preds = []
    for batch in loader:
        x, y = batch
        x = x.to(device)
        y = y.to(device)
        pred_scaled = model(domain.scaler.scale_x(x))
        pred = domain.scaler.descale_y(pred_scaled)
        ys.append(y)
        preds.append(pred)
    y_true = torch.cat(ys, dim=0)
    y_pred = torch.cat(preds, dim=0)
    metrics = regression_metrics(y_true, y_pred)
    model.train()
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default=str(ROOT / "configs/pinn_xtrans.yaml"))
    args = parser.parse_args()

    cfg = load_yaml(args.cfg)
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(cfg.get("device", "auto"))

    mode = cfg.get("mode", "synthetic")
    if mode == "market":
        csv_path = cfg["sampling"]["csv_path"]
        seed = int(cfg.get("seed", 42))
        train_ratio = float(cfg["sampling"].get("train_ratio", 0.8))
        market_df = load_market_dataframe(csv_path)
        train_df, test_df = split_market_dataframe(market_df, train_ratio=train_ratio, seed=seed)
        domain = Domain.from_market_df(train_df)
        train_dataset = RealMarketDataset(csv_path, split="train", df=train_df)
        test_dataset = RealMarketDataset(csv_path, split="test", df=test_df)
        batch_size = int(cfg["sampling"].get("batch_size", 256))
        loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        loader_iter = iter(loader)
    else:
        domain = Domain.from_synthetic_cfg(cfg)
        loader_iter = None
        test_loader = None

    # model
    model_cfg = cfg["model"]
    model = XTransformerPricer(
        in_dim=int(model_cfg.get("in_dim", 3)),
        d_model=int(model_cfg["d_model"]),
        depth=int(model_cfg["depth"]),
        heads=int(model_cfg["heads"]),
        ff_mult=int(model_cfg["ff_mult"]),
        dropout=float(model_cfg.get("dropout", 0.0)),
        backbone=str(model_cfg.get("backbone", "mlp")),
    ).to(device)

    sigma_model = None
    lv_cfg = cfg.get("local_vol", {})
    if bool(lv_cfg.get("enabled", False)):
        sigma_model = LocalVolMLP(
            in_dim=int(lv_cfg.get("in_dim", 2)),
            width=int(lv_cfg.get("width", 64)),
            depth=int(lv_cfg.get("depth", 3)),
            dropout=float(lv_cfg.get("dropout", 0.0)),
            sigma_min=float(lv_cfg.get("sigma_min", 1e-3)),
            sigma_max=lv_cfg.get("sigma_max"),
        ).to(device)

    total_hist = []
    step_hist = []
    val_hist = []
    # optimizer
    train_cfg = cfg["train"]
    params = list(model.parameters())
    if sigma_model is not None:
        params.extend(sigma_model.parameters())
    opt = torch.optim.AdamW(params, lr=float(train_cfg["lr"]))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    for group in opt.param_groups:
        group["weight_decay"] = weight_decay

    scheduler = None
    if str(train_cfg.get("scheduler", "none")).lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(train_cfg["epochs"]))

    epochs = int(train_cfg["epochs"])
    print_every = int(train_cfg.get("print_every", 50))
    eval_every = int(train_cfg.get("eval_every", print_every))
    best_metric = float("inf")
    best_metrics = None
    best_ckpt_path = cfg["output"].get("best_ckpt_path", cfg["output"]["ckpt_path"])

    model.train()
    for step in range(epochs):
        opt.zero_grad(set_to_none=True)

        market_batch = None
        if mode == "market":
            try:
                market_batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                market_batch = next(loader_iter)

        losses = compute_losses(
            model,
            cfg,
            device=device,
            step=step,
            domain=domain,
            market_batch=market_batch,
            sigma_model=sigma_model,
        )
        loss = losses["total"]
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if scheduler is not None:
            scheduler.step()

        if (step + 1) % print_every == 0:
            total_val = losses["total"].item()
            total_hist.append(total_val)
            step_hist.append(step + 1)
            msg = f"step {step+1}/{epochs} | total {losses['total'].item():.4e}"
            if "data" in losses:
                msg += f" | data {losses['data'].item():.2e}"
            if "bs_anchor" in losses:
                msg += f" | bs_anchor {losses['bs_anchor'].item():.2e}"
            if "sigma_prior" in losses:
                msg += f" | sigma_prior {losses['sigma_prior'].item():.2e}"
            if "sigma_smooth" in losses:
                msg += f" | sigma_smooth {losses['sigma_smooth'].item():.2e}"
            if "terminal" in losses:
                msg += f" | terminal {losses['terminal'].item():.2e}"
            if "boundary" in losses:
                msg += f" | boundary {losses['boundary'].item():.2e}"
            msg += f" | pde {losses['pde'].item():.2e} | w_pde {losses['w_pde'].item():.2f}"
            if sigma_model is not None and mode == "market":
                with torch.no_grad():
                    ref_x = torch.tensor(
                        [[0.5, domain.bounds.S_max * 0.5, domain.bounds.K_max]],
                        dtype=torch.float32,
                        device=device,
                    )
                    sigma_ref = sigma_model(domain.scaler.scale_x(ref_x)[:, :2]).item()
                msg += f" | sigma_ref {sigma_ref:.4f}"
            print(msg)

        if mode == "market" and (step + 1) % eval_every == 0:
            metrics = evaluate_market_model(model, test_loader, domain, device)
            val_hist.append((step + 1, metrics["rmse"]))
            print(
                f"eval step {step+1}/{epochs} | rmse {metrics['rmse']:.2f} | "
                f"mae {metrics['mae']:.2f} | r2 {metrics['r2']:.4f}"
            )
            if metrics["rmse"] < best_metric:
                best_metric = metrics["rmse"]
                best_metrics = metrics
                payload = {"model": model.state_dict(), "cfg": cfg, "metrics": metrics}
                if sigma_model is not None:
                    payload["sigma_model"] = sigma_model.state_dict()
                ensure_parent_dir(best_ckpt_path)
                torch.save(payload, best_ckpt_path)
                print("saved best:", best_ckpt_path)

    # save ckpt
    out = cfg["output"]["ckpt_path"]
    payload = {"model": model.state_dict(), "cfg": cfg}
    if sigma_model is not None:
        payload["sigma_model"] = sigma_model.state_dict()
    ensure_parent_dir(out)
    torch.save(payload, out)
    print("saved:", out)

    if mode == "market":
        metrics_path = cfg["output"].get("metrics_path", "market_metrics.json")
        payload = {
            "best_rmse": best_metric if best_metric < float("inf") else None,
            "best_metrics": best_metrics,
            "final_metrics": evaluate_market_model(model, test_loader, domain, device),
        }
        ensure_parent_dir(metrics_path)
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print("saved metrics:", metrics_path)

    plt.figure()
    plt.plot(step_hist, total_hist)
    plt.yscale("log")
    plt.xlabel("step")
    plt.ylabel("total loss")
    plt.title("Training total loss")
    plt.grid(True)
    plt.tight_layout()
    total_loss_path = cfg["output"].get("loss_fig_path", "total_loss.png")
    ensure_parent_dir(total_loss_path)
    plt.savefig(total_loss_path, dpi=200)
    plt.close()

    if val_hist:
        plt.figure()
        plt.plot([x for x, _ in val_hist], [y for _, y in val_hist])
        plt.xlabel("step")
        plt.ylabel("test RMSE")
        plt.title("Market baseline RMSE")
        plt.grid(True)
        plt.tight_layout()
        rmse_path = cfg["output"].get("rmse_fig_path", "market_rmse.png")
        ensure_parent_dir(rmse_path)
        plt.savefig(rmse_path, dpi=200)
        plt.close()

if __name__ == "__main__":
    main()
