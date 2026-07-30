"""Filesystem anchors for the repository.

Scripts and notebooks reference run directories and output directories with
paths relative to the repository root (``runs/main``, ``draft_tables/…``).
Those only resolve if the process runs from the root, which is not true for a
notebook living in ``notebooks/``. Notebooks therefore ``os.chdir(PROJECT_ROOT)``
in their first cell, after which every relative path behaves the same way
regardless of where Jupyter was launched.

``PROJECT_ROOT`` is derived from this file's location and so assumes an editable
install (``pip install -e .``), which is how the README prescribes setting up.
Installed non-editably, the package lives in site-packages and there is no
repository root to point at.
"""

from pathlib import Path

# src/carbon_farming/paths.py -> src/carbon_farming -> src -> repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUNS_DIR = PROJECT_ROOT / "runs"
TABLES_DIR = PROJECT_ROOT / "draft_tables"
FIGURES_DIR = PROJECT_ROOT / "draft_images"

__all__ = ["PROJECT_ROOT", "RUNS_DIR", "TABLES_DIR", "FIGURES_DIR"]
