import torch


def _norm_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / torch.sqrt(torch.tensor(2.0, device=x.device, dtype=x.dtype))))


def bs_call_price_tau(
    tau: torch.Tensor,
    S: torch.Tensor,
    K: torch.Tensor,
    r: float,
    sigma: float,
) -> torch.Tensor:
    """Analytical Black-Scholes European call price with time-to-maturity tau."""
    eps = 1e-12
    tau = torch.clamp(tau, min=eps)
    S = torch.clamp(S, min=eps)
    K = torch.clamp(K, min=eps)

    vol_sqrt = sigma * torch.sqrt(tau)
    d1 = (torch.log(S / K) + (r + 0.5 * sigma * sigma) * tau) / (vol_sqrt + eps)
    d2 = d1 - vol_sqrt
    return S * _norm_cdf(d1) - K * torch.exp(-r * tau) * _norm_cdf(d2)


def bs_residual_tau(model, x_phys: torch.Tensor, r: float, sigma: float, scaler=None):
    """
    x_phys: [N, 3] = [tau, S, K] in physical units
    returns residual: [N, 1]
    """
    x_phys = x_phys.clone().detach().requires_grad_(True)
    S = x_phys[:, 1:2]

    if scaler is None:
        V = model(x_phys)
    else:
        x_scaled = scaler.scale_x(x_phys)
        V_scaled = model(x_scaled)
        V = scaler.descale_y(V_scaled)

    grads = torch.autograd.grad(
        outputs=V,
        inputs=x_phys,
        grad_outputs=torch.ones_like(V),
        create_graph=True,
        retain_graph=True,
    )[0]
    V_tau = grads[:, 0:1]
    V_S = grads[:, 1:2]

    V_SS = torch.autograd.grad(
        outputs=V_S,
        inputs=x_phys,
        grad_outputs=torch.ones_like(V_S),
        create_graph=True,
        retain_graph=True,
    )[0][:, 1:2]

    residual = V_tau - (0.5 * sigma**2 * S**2 * V_SS + r * S * V_S - r * V)
    if scaler is not None:
        # Keep PDE loss on a scale comparable to supervised terms.
        residual_scale = max(scaler.V_ref / max(scaler.tau_ref, 1e-8), 1e-8)
        residual = residual / residual_scale
    return residual


def local_vol_residual_tau(model, sigma_model, x_phys: torch.Tensor, r: float, scaler=None):
    """
    x_phys: [N, 3] = [tau, S, K] in physical units
    sigma_model input: [tau, S] or [tau, S, K] depending on its configured in_dim
    returns residual: [N, 1]
    """
    x_phys = x_phys.clone().detach().requires_grad_(True)
    tau_S = x_phys[:, :2]
    S = x_phys[:, 1:2]

    if scaler is None:
        V = model(x_phys)
        sigma_in = tau_S
    else:
        x_scaled = scaler.scale_x(x_phys)
        V_scaled = model(x_scaled)
        V = scaler.descale_y(V_scaled)
        sigma_in = x_scaled[:, :2]

    sigma = sigma_model(sigma_in)

    grads = torch.autograd.grad(
        outputs=V,
        inputs=x_phys,
        grad_outputs=torch.ones_like(V),
        create_graph=True,
        retain_graph=True,
    )[0]
    V_tau = grads[:, 0:1]
    V_S = grads[:, 1:2]

    V_SS = torch.autograd.grad(
        outputs=V_S,
        inputs=x_phys,
        grad_outputs=torch.ones_like(V_S),
        create_graph=True,
        retain_graph=True,
    )[0][:, 1:2]

    residual = V_tau - (0.5 * sigma**2 * S**2 * V_SS + r * S * V_S - r * V)
    if scaler is not None:
        residual_scale = max(scaler.V_ref / max(scaler.tau_ref, 1e-8), 1e-8)
        residual = residual / residual_scale
    return residual
