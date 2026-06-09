from __future__ import annotations

from pathlib import Path


def write_protocol_notes(run_dir: Path) -> None:
    notes = [
        "# Clean Evaluation Protocol",
        "",
        "Main results are selected on train/validation or past-only walk-forward data.",
        "Diagnostic upper bounds are stored separately and marked with uses_test_for_selection=true.",
        "Forward-return labels are filtered so target_end_date does not cross split boundaries.",
    ]
    (run_dir / "CLEAN_EVALUATION_PROTOCOL.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
