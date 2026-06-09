from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run(port: int = 8501) -> None:
    app = Path(__file__).with_name("app.py")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(port)], check=True)
