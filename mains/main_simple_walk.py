#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simple weighted random walk instead of the entropy-adaptive wse_arw sampling.

Defaults for this entry point: {'walk_method': 'simple'}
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

DEFAULTS = {'walk_method': 'simple', 'epochs': 100}

if __name__ == "__main__":
    raise SystemExit(main(defaults=DEFAULTS, description="Simple weighted random walk instead of the entropy-adaptive wse_arw sampling."))
