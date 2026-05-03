import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np


def load_market_dataframe(csv_path):
    df = pd.read_csv(csv_path).copy()
    df = df[["tau", "btc_spot", "strike", "price"]].astype(float)
    return df.reset_index(drop=True)


def split_market_dataframe(df, train_ratio=0.8, seed=42):
    n = len(df)
    n_train = int(train_ratio * n)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    return train_df, test_df


class RealMarketDataset(Dataset):
    def __init__(self, csv_path, split="train", train_ratio=0.8, seed=42, df=None):
        if df is None:
            df = load_market_dataframe(csv_path)
            train_df, test_df = split_market_dataframe(df, train_ratio=train_ratio, seed=seed)
            if split == "train":
                df = train_df
            elif split == "test":
                df = test_df
            else:
                raise ValueError("split must be 'train' or 'test'")
        elif split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'")

        tau = df["tau"].to_numpy(dtype=float)
        spot = df["btc_spot"].to_numpy(dtype=float)
        strike = df["strike"].to_numpy(dtype=float)
        price = df["price"].to_numpy(dtype=float)

        x = np.stack([tau, spot, strike], axis=1)
        y = price[:, None]

        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]
