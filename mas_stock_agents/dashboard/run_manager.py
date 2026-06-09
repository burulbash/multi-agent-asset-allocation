from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ManagedRun:
    process: subprocess.Popen[str]
    log_lines: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    command: list[str] = field(default_factory=list)

    @property
    def running(self) -> bool:
        return self.process.poll() is None

    @property
    def returncode(self) -> int | None:
        return self.process.poll()


def start_experiment(config: Path, data_path: Path | None, output_dir: Path | None) -> ManagedRun:
    args = [sys.executable, "-m", "mas_stock_agents.cli", "run", "--config", str(config)]
    if data_path is not None:
        args.extend(["--data", str(data_path)])
    if output_dir is not None:
        args.extend(["--output", str(output_dir)])
    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "LOKY_MAX_CPU_COUNT": "1",
        }
    )
    proc = subprocess.Popen(args, shell=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    managed = ManagedRun(process=proc, command=args)

    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            managed.log_lines.append(line.rstrip())

    threading.Thread(target=reader, daemon=True).start()
    return managed


def stop_run(run: ManagedRun) -> None:
    if run.running:
        run.process.terminate()
