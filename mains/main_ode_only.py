#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Temporal side only: ODE-sLSTM enabled, Topo-mLSTM disabled (Coupling-layer ablation).

Defaults for this entry point: {'use_topology_memory': False, 'use_ode_gate': True}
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

DEFAULTS = {'use_topology_memory': False, 'use_ode_gate': True, 'epochs': 100}

if __name__ == "__main__":
    raise SystemExit(main(defaults=DEFAULTS, description="Temporal side only: ODE-sLSTM enabled, Topo-mLSTM disabled (Coupling-layer ablation)."))
