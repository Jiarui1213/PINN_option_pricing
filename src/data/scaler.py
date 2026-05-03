import torch

class FeatureScaler:
    """
    Unified scaler for (tau, S, K) -> scaled inputs
    and price V -> scaled output
    """

    def __init__(self, tau_ref, S_ref, K_ref, V_ref):
        self.tau_ref = float(tau_ref)
        self.S_ref = float(S_ref)
        self.K_ref = float(K_ref)
        self.V_ref = float(V_ref)

    def scale_x(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., 3) = [tau, S, K]
        """
        x_scaled = x.clone()
        x_scaled[..., 0] = x_scaled[..., 0] / self.tau_ref
        x_scaled[..., 1] = x_scaled[..., 1] / self.S_ref
        x_scaled[..., 2] = x_scaled[..., 2] / self.K_ref
        return x_scaled  # ✅ 修复：返回 x_scaled

    def descale_x(self, x_scaled: torch.Tensor) -> torch.Tensor:
        x = x_scaled.clone()
        x[..., 0] = x[..., 0] * self.tau_ref
        x[..., 1] = x[..., 1] * self.S_ref
        x[..., 2] = x[..., 2] * self.K_ref
        return x  # ✅ 修复：返回 x

    def scale_y(self, y: torch.Tensor) -> torch.Tensor:
        """
        price scaling
        """
        return y / self.V_ref  # ✅ 修复：实际缩放

    def descale_y(self, y_scaled: torch.Tensor) -> torch.Tensor:
        return y_scaled * self.V_ref  # ✅ 修复：实际缩放