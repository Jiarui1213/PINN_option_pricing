import torch

def get_device(device_cfg="auto"):
    if device_cfg != "auto":
        return torch.device(device_cfg)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
