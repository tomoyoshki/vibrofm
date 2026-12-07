import random

import numpy as np
import torch


def set_seed(seed, deterministic=True):
    """Seed Python, NumPy, and PyTorch (CPU and CUDA) random number generators.

    With `deterministic=True`, cuDNN picks deterministic kernels, so two runs with the
    same seed, data, and `workers=0` produce identical weights.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
