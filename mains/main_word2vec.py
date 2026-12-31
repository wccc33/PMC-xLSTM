#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Word2Vec (CBOW) activity encoding instead of the structure-aware graph embedding (Map-layer ablation).

Defaults for this entry point: {'encoding': 'word2vec'}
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

DEFAULTS = {'encoding': 'word2vec', 'epochs': 100}

if __name__ == "__main__":
    raise SystemExit(main(defaults=DEFAULTS, description="Word2Vec (CBOW) activity encoding instead of the structure-aware graph embedding (Map-layer ablation)."))
