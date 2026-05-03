# src/data/samplers.py
import torch

def payoff_call(S: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    return torch.clamp(S - K, min=0.0)

def sample_collocation(n: int, tau_min: float, tau_max: float,
                       S_min: float, S_max: float,
                       K_min: float, K_max: float,
                       device):
    tau = torch.rand(n, 1, device=device) * (tau_max - tau_min) + tau_min
    S   = torch.rand(n, 1, device=device) * (S_max - S_min) + S_min
    K   = torch.rand(n, 1, device=device) * (K_max - K_min) + K_min
    return torch.cat([tau, S, K], dim=1)

def sample_terminal(n: int, S_min: float, S_max: float,
                    K_min: float, K_max: float,
                    device):
    # tau = 0 at maturity
    tau = torch.zeros(n, 1, device=device)
    S   = torch.rand(n, 1, device=device) * (S_max - S_min) + S_min
    K   = torch.rand(n, 1, device=device) * (K_max - K_min) + K_min
    y   = payoff_call(S, K)
    x   = torch.cat([tau, S, K], dim=1)
    return x, y

def sample_boundary(n: int, tau_min: float, tau_max: float,
                    S_min: float, S_max: float,
                    K_min: float, K_max: float,
                    r: float,
                    device):

    #Boundary conditions for call :
    tau1 = torch.rand(n, 1, device=device) * (tau_max - tau_min) + tau_min
    K1   = torch.rand(n, 1, device=device) * (K_max - K_min) + K_min
    S1   = torch.full((n, 1), float(S_min), device=device)
    y1   = torch.zeros_like(S1)
    x1   = torch.cat([tau1, S1, K1], dim=1)

    tau2 = torch.rand(n, 1, device=device) * (tau_max - tau_min) + tau_min
    K2   = torch.rand(n, 1, device=device) * (K_max - K_min) + K_min
    S2   = torch.full((n, 1), float(S_max), device=device)
    y2 = torch.clamp(S2 - K2 * torch.exp(-r * tau2), min=0.0)
    x2   = torch.cat([tau2, S2, K2], dim=1)

    return (x1, y1), (x2, y2)

