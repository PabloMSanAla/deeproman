import torch


def get_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def free_gb(dev):
    """Rough GPU memory budget in GB used to size chunks."""
    if dev.type == "cuda":
        return torch.cuda.mem_get_info(dev)[0] / 2**30
    if dev.type == "mps":
        return 8.0
    return 8.0
