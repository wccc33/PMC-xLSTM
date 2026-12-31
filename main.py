#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PMC-xLSTM main entry point (full paper model).

Examples
--------
    python main.py --dataset Production_Data --seed 42
    python main.py --dataset Production_Data --seed 42 7 2024 11 2025
    python main.py --dataset Production_Data BPIC2012 SC --seed 42
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pmc.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
