from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def plot_nav(nav: np.ndarray, out_path: str) -> None:
    plt.figure()
    plt.plot(nav)
    plt.title("Portfolio NAV")
    plt.xlabel("Step")
    plt.ylabel("NAV")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def plot_drawdown(nav: np.ndarray, out_path: str) -> None:
    peak = np.maximum.accumulate(nav)
    dd = 1.0 - nav / (peak + 1e-12)
    plt.figure()
    plt.plot(dd)
    plt.title("Drawdown")
    plt.xlabel("Step")
    plt.ylabel("Drawdown")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
