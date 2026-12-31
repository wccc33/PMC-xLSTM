# -*- coding: utf-8 -*-
"""PMC-xLSTM: a time-structure coupled framework for remaining-time prediction."""

from .config import PaperConfig, PAPER_DATASETS, DEFAULT_ATTRIBUTES
from .pipeline import run_experiment

__version__ = "1.0.0"
__all__ = ["PaperConfig", "PAPER_DATASETS", "DEFAULT_ATTRIBUTES", "run_experiment"]
