# src/model/pinn_loss.py
import torch
import torch.nn as nn

from src.pde.bs import bs_call_price_tau, bs_residual_tau, local_vol_residual_tau
from src.data.samplers import sample_terminal, sample_boundary, sample_collocation

mse = nn.MSELoss()

def ramp(step: int, warmup_steps: int, target: float) -> float:
    if warmup_steps <= 0:
        return target
    return min(1.0, (step + 1) / warmup_steps) * target

def _local_vol_inputs(x_phys: torch.Tensor, scaler):
    x_scaled = scaler.scale_x(x_phys)
    return x_scaled[:, :2]


def compute_losses(model, cfg: dict, device, step: int, domain, market_batch=None, sigma_model=None):
    """
    domain: Domain (bounds + scaler)
    market_batch: dict {"x":[B,3], "y":[B,1]} if mode == "market"
    """
    mode = cfg.get("mode", "synthetic")
    bs = cfg["bs"]
    sp = cfg["sampling"]
    lw = cfg["loss"]

    r = float(bs["r"])
    sigma = float(bs["sigma"])
    lv_cfg = cfg.get("local_vol", {})
    use_local_vol = bool(lv_cfg.get("enabled", False)) and sigma_model is not None

    b = domain.bounds
    scaler = domain.scaler

    use_pde = bool(lw.get("use_pde", mode == "synthetic"))
    w_pde_target = float(lw.get("w_pde", 1.0)) if use_pde else 0.0
    w_pde = ramp(step, int(lw.get("pde_warmup_steps", 0)), w_pde_target)

    if use_pde:
        xF = sample_collocation(
            int(sp["n_collocation"]),
            b.tau_min, b.tau_max,
            b.S_min, b.S_max,
            b.K_min, b.K_max,
            device
        )
        if use_local_vol:
            res = local_vol_residual_tau(model, sigma_model, xF, r=r, scaler=scaler)
        else:
            res = bs_residual_tau(model, xF, r=r, sigma=sigma, scaler=scaler)
        loss_pde = mse(res, torch.zeros_like(res))
    else:
        loss_pde = torch.zeros((), device=device)

    losses = {"pde": loss_pde}

    if mode == "synthetic":
        # terminal
        xT, yT = sample_terminal(
            int(sp["n_terminal"]),
            b.S_min, b.S_max,
            b.K_min, b.K_max,
            device
        )
        yT_scaled = scaler.scale_y(yT)
        predT_scaled = model(scaler.scale_x(xT))
        loss_terminal = mse(predT_scaled, yT_scaled)

        # boundary
        (xB1, yB1), (xB2, yB2) = sample_boundary(
            int(sp["n_boundary"]),
            b.tau_min, b.tau_max,
            b.S_min, b.S_max,
            b.K_min, b.K_max,
            r=r,
            device=device
        )
        yB1s = scaler.scale_y(yB1)
        yB2s = scaler.scale_y(yB2)
        predB1s = model(scaler.scale_x(xB1))
        predB2s = model(scaler.scale_x(xB2))
        loss_boundary = mse(predB1s, yB1s) + mse(predB2s, yB2s)

        losses["terminal"] = loss_terminal
        losses["boundary"] = loss_boundary

        total = float(lw.get("w_terminal", 1.0)) * loss_terminal \
              + float(lw.get("w_boundary", 1.0)) * loss_boundary \
              + w_pde * loss_pde

    elif mode == "market":
        if market_batch is None:
            raise ValueError("mode=market requires market_batch")

        if isinstance(market_batch, (tuple, list)):
            xD, yD = market_batch
        else:
            xD = market_batch["x"]
            yD = market_batch["y"]
        xD = xD.to(device);
        yD = yD.to(device)

        yDs = scaler.scale_y(yD)
        predDs = model(scaler.scale_x(xD))
        loss_data = mse(predDs, yDs)
        losses["data"] = loss_data

        total = float(lw.get("w_data", 10.0)) * loss_data

        w_bs_anchor = float(lw.get("w_bs_anchor", 0.0))
        if w_bs_anchor > 0 and not use_local_vol:
            bs_price = bs_call_price_tau(
                tau=xD[:, 0:1],
                S=xD[:, 1:2],
                K=xD[:, 2:3],
                r=r,
                sigma=sigma,
            )
            loss_bs_anchor = mse(predDs, scaler.scale_y(bs_price))
            losses["bs_anchor"] = loss_bs_anchor
            total = total + w_bs_anchor * loss_bs_anchor

        if use_local_vol:
            sigma_inputs = _local_vol_inputs(xD, scaler)

            sigma_prior = float(lv_cfg.get("sigma_prior", sigma))
            w_sigma_prior = float(lv_cfg.get("w_sigma_prior", 0.0))
            if w_sigma_prior > 0:
                sigma_pred = sigma_model(sigma_inputs)
                sigma_target = torch.full_like(sigma_pred, sigma_prior)
                loss_sigma_prior = mse(sigma_pred, sigma_target)
                losses["sigma_prior"] = loss_sigma_prior
                total = total + w_sigma_prior * loss_sigma_prior

            w_sigma_smooth = float(lv_cfg.get("w_sigma_smooth", 0.0))
            if w_sigma_smooth > 0:
                sigma_inputs_smooth = sigma_inputs.detach().requires_grad_(True)
                sigma_pred_smooth = sigma_model(sigma_inputs_smooth)
                sigma_grads = torch.autograd.grad(
                    outputs=sigma_pred_smooth,
                    inputs=sigma_inputs_smooth,
                    grad_outputs=torch.ones_like(sigma_pred_smooth),
                    create_graph=True,
                    retain_graph=True,
                )[0]
                loss_sigma_smooth = sigma_grads.pow(2).mean()
                losses["sigma_smooth"] = loss_sigma_smooth
                total = total + w_sigma_smooth * loss_sigma_smooth

        total = total + w_pde * loss_pde
    else:
        raise ValueError(f"Unknown mode: {mode}")

    losses["total"] = total
    losses["w_pde"] = torch.tensor(w_pde, device=device)
    return losses
