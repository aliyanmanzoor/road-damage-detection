"""Training logger — CSV-based metric logging."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


class CSVLogger:
    """Append-only CSV logger for training metrics."""

    def __init__(self, log_dir: str | Path, filename: str = "metrics.csv"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.filepath = self.log_dir / filename
        self._headers_written = self.filepath.exists()

    def log(self, metrics: dict[str, Any]) -> None:
        """Append one row of metrics."""
        write_header = not self._headers_written
        with open(self.filepath, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
            if write_header:
                writer.writeheader()
                self._headers_written = True
            writer.writerow(metrics)

    def __repr__(self) -> str:
        return f"CSVLogger(path={self.filepath})"


def get_logger(log_dir: str | Path, model_name: str) -> CSVLogger:
    """Create a CSVLogger under log_dir/model_name/."""
    return CSVLogger(Path(log_dir) / model_name)
