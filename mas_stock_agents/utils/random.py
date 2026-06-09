from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int, *, seed_torch: bool = False) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    if not seed_torch:
        return
    try:
        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    except (ImportError, RuntimeError):
        return
