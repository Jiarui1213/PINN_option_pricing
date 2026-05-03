import torch


@torch.no_grad()
def regression_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict:
    y_true = y_true.reshape(-1).float()
    y_pred = y_pred.reshape(-1).float()
    err = y_pred - y_true
    abs_err = err.abs()
    denom = torch.clamp(y_true.abs(), min=1e-6)
    ss_res = torch.sum(err ** 2)
    ss_tot = torch.sum((y_true - y_true.mean()) ** 2)
    r2 = 1.0 - ss_res / torch.clamp(ss_tot, min=1e-12)
    return {
        "rmse": float(torch.sqrt(torch.mean(err ** 2)).item()),
        "mae": float(torch.mean(abs_err).item()),
        "mape": float(torch.mean(abs_err / denom).item()),
        "r2": float(r2.item()),
    }
