# src/viz/plots.py
import os
import numpy as np
import torch
import matplotlib.pyplot as plt


# ---------------------------
# Utils: BS analytic call price (tau version)
# ---------------------------
def _norm_cdf(x: torch.Tensor) -> torch.Tensor:
    # standard normal CDF via erf
    return 0.5 * (1.0 + torch.erf(x / np.sqrt(2.0)))


@torch.no_grad()
def bs_call_price_tau(
    tau: torch.Tensor, S: torch.Tensor, K: torch.Tensor, r: float, sigma: float
) -> torch.Tensor:
    """
    Black-Scholes European call price with time-to-maturity tau.
    Shapes: tau,S,K broadcastable
    """
    eps = 1e-12
    tau = torch.clamp(tau, min=eps)
    S = torch.clamp(S, min=eps)
    K = torch.clamp(K, min=eps)

    vol_sqrt = sigma * torch.sqrt(tau)
    d1 = (torch.log(S / K) + (r + 0.5 * sigma * sigma) * tau) / (vol_sqrt + eps)
    d2 = d1 - vol_sqrt
    Nd1 = _norm_cdf(d1)
    Nd2 = _norm_cdf(d2)
    return S * Nd1 - K * torch.exp(-r * tau) * Nd2


# ---------------------------
# Synthetic: surface compare (Analytic BS vs Model)
# ---------------------------
@torch.no_grad()
def plot_surface_compare_synthetic(
    model, domain, device,
    r: float, sigma: float, K_value: float, tau_max: float, S_min: float, S_max: float,
    save_path: str,
    n_tau: int = 40, n_S: int = 60
):
    """
    Create 2-panel 3D surface:
      left: analytic BS
      right: model prediction
    using tau (time-to-maturity) and S grid, K fixed.
    """
    model.eval()
    scaler = domain.scaler

    tau = torch.linspace(0.0, tau_max, n_tau, device=device)
    S = torch.linspace(S_min, S_max, n_S, device=device)
    TT, SS = torch.meshgrid(tau, S, indexing="ij")   # [n_tau, n_S]
    KK = torch.full_like(SS, float(K_value))

    # analytic
    V_bs = bs_call_price_tau(TT, SS, KK, r=r, sigma=sigma)

    # model
    x = torch.stack([TT.reshape(-1), SS.reshape(-1), KK.reshape(-1)], dim=1)  # [N,3]
    pred_scaled = model(scaler.scale_x(x))
    V_pred = scaler.descale_y(pred_scaled).reshape(n_tau, n_S)

    # plot
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig = plt.figure(figsize=(14, 5))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot_surface(SS.cpu().numpy(), TT.cpu().numpy(), V_bs.cpu().numpy())
    ax1.set_title("Analytical BS")
    ax1.set_xlabel("S")
    ax1.set_ylabel("tau")
    ax1.set_zlabel("V")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.plot_surface(SS.cpu().numpy(), TT.cpu().numpy(), V_pred.cpu().numpy())
    ax2.set_title("PINN + X-Transformer")
    ax2.set_xlabel("S")
    ax2.set_ylabel("tau")
    ax2.set_zlabel("V")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# ---------------------------
# Market: scatter + smile slice
@torch.no_grad()
def plot_market_scatter(model, dataset, domain, device, save_path, n=2000):
    """
    Scatter: y_true vs y_pred (original price scale)
    """
    model.eval()
    scaler = domain.scaler

    idx = torch.randperm(len(dataset))[: min(n, len(dataset))]

    # dataset[i] returns (x, y)
    x = torch.stack([dataset[int(i)][0] for i in idx]).to(device)  # [N,3]
    y = torch.stack([dataset[int(i)][1] for i in idx]).to(device)  # [N,1]

    pred_scaled = model(scaler.scale_x(x))
    pred = scaler.descale_y(pred_scaled)

    y_np = y.squeeze(-1).cpu().numpy()
    p_np = pred.squeeze(-1).cpu().numpy()

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.figure()
    plt.scatter(y_np, p_np, s=8)
    lo = float(min(y_np.min(), p_np.min()))
    hi = float(max(y_np.max(), p_np.max()))
    plt.plot([lo, hi], [lo, hi])
    plt.xlabel("y_true (price)")
    plt.ylabel("y_pred (price)")
    plt.title("Market fit: y_true vs y_pred")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

@torch.no_grad()
def plot_smile_slice(model, dataset, domain, device, save_path, tau_target=None, n=5000):
    """
    Fix tau ~ tau_target (choose by nearest), plot price vs strike K
    """
    model.eval()
    scaler = domain.scaler

    idx = torch.randperm(len(dataset))[: min(n, len(dataset))]
    x = torch.stack([dataset[i][0] for i in idx]).to(device)  # x
    y = torch.stack([dataset[i][1] for i in idx]).to(device)  # y

    tau = x[:, 0]
    if tau_target is None:
        tau_target = float(torch.median(tau).item())

    dist = torch.abs(tau - tau_target)
    k = min(600, x.shape[0])
    pick = torch.topk(-dist, k=k).indices  # closest to tau_target
    x2 = x[pick]
    y2 = y[pick]

    pred_scaled = model(scaler.scale_x(x2))
    pred = scaler.descale_y(pred_scaled)

    K = x2[:, 2].cpu().numpy()
    y_np = y2.squeeze(-1).cpu().numpy()
    p_np = pred.squeeze(-1).cpu().numpy()

    order = np.argsort(K)
    K = K[order]
    y_np = y_np[order]
    p_np = p_np[order]

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.figure()
    plt.plot(K, y_np, marker="o", linestyle="None", markersize=3, label="true")
    plt.plot(K, p_np, marker="o", linestyle="None", markersize=3, label="pred")
    plt.xlabel("strike K")
    plt.ylabel("price")
    plt.title(f"Smile slice near tau={tau_target:.4f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
