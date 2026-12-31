#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""No feature selection: keep all candidate features (Purify-layer ablation).

Defaults for this entry point: {'feature_selection': 'none'}
All other options follow the paper configuration; extra CLI arguments override the defaults.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pmc.cli import main

DEFAULTS = {'feature_selection': 'none', 'epochs': 100}

if __name__ == "__main__":
    raise SystemExit(main(defaults=DEFAULTS, description="No feature selection: keep all candidate features (Purify-layer ablation)."))
