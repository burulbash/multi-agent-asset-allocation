from __future__ import annotations

import os

_THREADPOOL_LIMITER: object | None = None


def configure_runtime(num_threads: int = 1, *, configure_torch: bool = False) -> None:
    global _THREADPOOL_LIMITER
    value = str(max(1, int(num_threads)))
    for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"]:
        os.environ.setdefault(name, value)
    try:
        from threadpoolctl import threadpool_limits

        _THREADPOOL_LIMITER = threadpool_limits(limits=int(value))
    except (ImportError, RuntimeError, ValueError):
        pass
    if configure_torch:
        try:
            import torch

            torch.set_num_threads(int(value))
            torch.set_num_interop_threads(int(value))
        except (ImportError, RuntimeError):
            return
