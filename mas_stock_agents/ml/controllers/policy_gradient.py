from __future__ import annotations

import numpy as np


def softmax_policy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=float) / max(float(temperature), 1e-6)
    z = z - np.max(z)
    raw = np.exp(z)
    return raw / max(float(raw.sum()), 1e-12)
