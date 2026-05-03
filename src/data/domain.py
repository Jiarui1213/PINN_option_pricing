from dataclasses import dataclass
import pandas as pd
from .scaler import FeatureScaler

@dataclass
class DomainBounds:
    tau_min: float
    tau_max: float
    S_min: float
    S_max: float
    K_min: float
    K_max: float

class Domain:
    def __init__(self, bounds: DomainBounds, scaler: FeatureScaler):
        self.bounds = bounds
        self.scaler = scaler

    @classmethod
    def from_market_csv(cls, csv_path: str):
        df = pd.read_csv(csv_path)
        return cls.from_market_df(df)

    @classmethod
    def from_market_df(cls, df: pd.DataFrame):
        tau = df["tau"].astype(float).values
        S   = df["btc_spot"].astype(float).values
        K   = df["strike"].astype(float).values

        bounds = DomainBounds(
            tau_min=float(tau.min()),
            tau_max=float(tau.max()),
            S_min=float(S.min()),
            S_max=float(S.max()),
            K_min=float(K.min()),
            K_max=float(K.max()),
        )

        tau_ref = bounds.tau_max
        S_ref   = bounds.S_max
        K_ref   = bounds.K_max
        V_ref   = S_ref

        scaler = FeatureScaler(tau_ref=tau_ref, S_ref=S_ref, K_ref=K_ref, V_ref=V_ref)
        return cls(bounds, scaler)

    @classmethod
    def from_synthetic_cfg(cls, cfg: dict):
        bs = cfg["bs"]
        bounds = DomainBounds(
            tau_min=0.0,
            tau_max=float(bs["T"]),
            S_min=float(bs["S_min"]),
            S_max=float(bs["S_max"]),
            K_min=float(bs["K"]),
            K_max=float(bs["K"]),
        )
        tau_ref = bounds.tau_max
        S_ref   = bounds.S_max
        K_ref   = bounds.K_max
        V_ref = float(bs["S_max"]) - float(bs["K"])
        scaler = FeatureScaler(tau_ref=tau_ref, S_ref=S_ref, K_ref=K_ref, V_ref=V_ref)
        return cls(bounds, scaler)
