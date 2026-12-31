#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""No continuous-time or topology coupling: plain Transformer + xLSTM (Coupling-layer ablation).

Defaults for this entry point: {'use_ode_gate': False, 'use_topology_memory': False}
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

DEFAULTS = {'use_ode_gate': False, 'use_topology_memory': False, 'epochs': 100}

if __name__ == "__main__":
    raise SystemExit(main(defaults=DEFAULTS, description="No continuous-time or topology coupling: plain Transformer + xLSTM (Coupling-layer ablation)."))
