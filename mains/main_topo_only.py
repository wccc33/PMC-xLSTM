#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Structural side only: Topo-mLSTM enabled, ODE-sLSTM disabled (Coupling-layer ablation).

Defaults for this entry point: {'use_ode_gate': False, 'use_topology_memory': True}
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

DEFAULTS = {'use_ode_gate': False, 'use_topology_memory': True, 'epochs': 100}

if __name__ == "__main__":
    raise SystemExit(main(defaults=DEFAULTS, description="Structural side only: Topo-mLSTM enabled, ODE-sLSTM disabled (Coupling-layer ablation)."))
